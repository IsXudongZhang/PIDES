# -*- coding: utf-8 -*-
"""
BO inverse design on ALL targets in test.csv + order-invariant evaluation + average metrics
+ Method 2 (fixed): BO + learned discrete Proposal (ONLY proposes has4 + idx1..idx4),
  while weights (w1..w4) remain optimized by Optuna/TPE.

Key fix vs your previous Method2:
- Proposal does NOT sample weights anymore (this was the main reason weight errors got worse).
- Proposal only biases the discrete structure search (component selection).
- (Optional) Add a conditional weight penalty ONLY when composition matches target (off by default).

Example:
python inverse_bo_testcsv_eval_hybrid_discrete_proposal.py \
  --test_csv dataset/test.csv \
  --ckpt_E ckpt/label_1/unimol/best_model.pt --arch_E unimol --dataset_E label_1 \
  --ckpt_S ckpt/label_2/smitrans/best_model.pt --arch_S smitrans --dataset_S label_2 \
  --bank_split train \
  --n_trials 10000 --batch_eval 32 \
  --proposal_enable --proposal_p 0.4 --proposal_warmup 400 --proposal_update_every 200 \
  --k_list "1,5,10,20,50,100,500,1000,5000,10000" \
  --export_topk 10000 \
  --out_dir results/bo_testset_hybrid \
  --device cuda:0
"""

import os
import math
import argparse
import random
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional
import json

import numpy as np
import pandas as pd
import torch
import optuna

try:
    from optuna.samplers import MOTPESampler
except Exception:
    MOTPESampler = None

from optuna.samplers import TPESampler

from pides.utils.load_utils import load_data, load_model
from pides.utils.dataloader import get_data_loader
from pides.utils.train import set_seed


# ----------------------------
# Type vocabularies
# ----------------------------
TYPE_1 = ['AA', 'AAm', 'DMAA', 'PEGMA', 'HEMA']
TYPE_2 = ['PEGDA', 'Bis', 'DPE']
TYPE_3 = ['DEAP']
TYPE_4 = ['EMIMBF4', 'EMIMPF6', 'EMIMEtOSO3', 'EMIMBr', 'EMIMCl', 'EMIMNTf2', 'LiCl']
TYPE_MAP = {1: TYPE_1, 2: TYPE_2, 3: TYPE_3, 4: TYPE_4}


def decode_type_from_onehot(type_vec: np.ndarray, slot: int) -> str:
    if type_vec is None:
        return ""
    v = np.asarray(type_vec, dtype=float).reshape(-1)
    vocab = TYPE_MAP.get(slot, None)
    if vocab is None or len(vocab) == 0:
        return ""
    if v.size != len(vocab):
        if np.allclose(v, 0.0):
            return ""
        return "UNK"
    idx = int(np.argmax(v))
    if 0 <= idx < len(vocab):
        return vocab[idx]
    return "UNK"


def _safe_str(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    s = str(x).strip()
    return "" if s.lower() == "nan" else s


def format_target_row_for_log(tgt: pd.Series) -> str:
    obj = {}
    for i in range(1, 5):
        obj[f"smiles{i}"] = _safe_str(tgt.get(f"smiles{i}", ""))
        obj[f"type{i}"] = _safe_str(tgt.get(f"type{i}", ""))
        w = tgt.get(f"weight{i}", "")
        if w is None or (isinstance(w, float) and np.isnan(w)):
            obj[f"weight{i}"] = ""
        else:
            obj[f"weight{i}"] = float(w)

    obj["label1"] = float(tgt["label1"]) if not (isinstance(tgt["label1"], float) and np.isnan(tgt["label1"])) else ""
    obj["label2"] = float(tgt["label2"]) if not (isinstance(tgt["label2"], float) and np.isnan(tgt["label2"])) else ""

    one_line = (
        f"label1={obj['label1']} label2={obj['label2']} | "
        + " ; ".join([f"{obj[f'smiles{i}']}({obj[f'type{i}']}):{obj[f'weight{i}']}" for i in range(1, 5)])
    )
    pretty_json = json.dumps(obj, ensure_ascii=False, indent=2)
    return one_line + "\n" + pretty_json


# ----------------------------
# Utilities
# ----------------------------
def _quantile_bounds(values: List[float], q_low=0.01, q_high=0.99) -> Tuple[float, float]:
    if len(values) == 0:
        return 0.0, 1.0
    arr = np.asarray(values, dtype=float)
    lo = float(np.quantile(arr, q_low))
    hi = float(np.quantile(arr, q_high))
    if not np.isfinite(lo):
        lo = float(np.min(arr))
    if not np.isfinite(hi):
        hi = float(np.max(arr))
    if hi < lo:
        lo, hi = hi, lo
    if abs(hi - lo) < 1e-12:
        hi = lo + 1e-6
    return lo, hi


def _select_loader(dl, split: str):
    if not isinstance(dl, tuple):
        return dl
    if len(dl) == 2:
        return dl[0] if split == "train" else dl[1]
    if len(dl) == 3:
        if split == "train":
            return dl[0]
        if split == "valid":
            return dl[1]
        return dl[2]
    return dl[-1]


# ----------------------------
# Model loading (forward predictors)
# ----------------------------
def load_trained(args_namespace: argparse.Namespace) -> argparse.Namespace:
    args = load_data(args_namespace)
    args.pretrained_unimol_ckpt = None
    args.dropout = 0.0
    args = load_model(args)

    state_dict = torch.load(args.load_ckpt_path, map_location=args.device)
    args.model.load_state_dict(state_dict)
    args.model.to(args.device)
    args.model.eval()
    return args


# ----------------------------
# Arch -> required per-slot keys
# ----------------------------
def slot_tensor_stems(arch_type: str) -> List[str]:
    if arch_type == "unimol":
        return ["src_tokens", "src_coord", "src_edge_type", "src_distance"]
    if arch_type in ["schnet", "egnn"]:
        return ["z", "pos", "batch"]
    if arch_type == "smitrans":
        return ["smi_emb"]
    raise NotImplementedError(f"Unsupported arch_type={arch_type}. Extend slot_tensor_stems().")


# ----------------------------
# Component bank (reuse dataloader-prepared tensors)
# ----------------------------
@dataclass
class SlotItem:
    smiles: str
    type_vec: np.ndarray
    tensors: Dict[str, torch.Tensor]  # stem -> per-sample tensor on CPU


@dataclass
class Bank:
    items: Dict[int, List[SlotItem]]           # slot -> list
    index: Dict[int, Dict[str, int]]           # slot -> smiles -> idx in items[slot]
    bounds: Dict[int, Tuple[float, float]]     # slot -> (lo, hi) for RAW weights


def build_bank_from_split(
    args,
    split: str,
    q_low: float,
    q_high: float,
    max_batches: Optional[int] = None
) -> Bank:
    dl = get_data_loader(args, split)
    dl = _select_loader(dl, split)

    stems = slot_tensor_stems(args.arch_type)

    items_by_smiles: Dict[int, Dict[str, SlotItem]] = {s: {} for s in [1, 2, 3, 4]}
    weight_values: Dict[int, List[float]] = {s: [] for s in [1, 2, 3, 4]}

    for bidx, batch in enumerate(dl):
        if max_batches is not None and bidx >= max_batches:
            break

        for slot in [1, 2, 3, 4]:
            wk = f"weight_{slot}"
            if wk in batch:
                w = batch[wk]
                if torch.is_tensor(w):
                    weight_values[slot].extend(w.detach().cpu().numpy().tolist())
                else:
                    try:
                        weight_values[slot].extend(list(w))
                    except Exception:
                        pass

        for slot in [1, 2, 3, 4]:
            sk = f"smiles_{slot}"
            tk = f"type_{slot}"
            if sk not in batch or tk not in batch:
                continue

            smiles_list = batch[sk]
            if isinstance(smiles_list, str):
                smiles_list = [smiles_list]

            t = batch[tk]
            B = len(smiles_list)

            per_slot = {}
            for stem in stems:
                k = f"{stem}_{slot}"
                if k not in batch:
                    raise KeyError(f"Missing key '{k}' for arch={args.arch_type}, split={split}.")
                per_slot[stem] = batch[k]

            for i in range(B):
                smi = smiles_list[i]
                if smi is None or smi in items_by_smiles[slot]:
                    continue

                if torch.is_tensor(t):
                    type_vec = t[i].detach().cpu().numpy().astype(np.float32)
                else:
                    type_vec = np.asarray(t[i], dtype=np.float32)

                tensors_i: Dict[str, torch.Tensor] = {}
                for stem in stems:
                    x = per_slot[stem][i]
                    if not torch.is_tensor(x):
                        x = torch.tensor(x)
                    tensors_i[stem] = x.detach().cpu()

                items_by_smiles[slot][smi] = SlotItem(smiles=smi, type_vec=type_vec, tensors=tensors_i)

    bounds: Dict[int, Tuple[float, float]] = {}
    for slot in [1, 2, 3, 4]:
        bounds[slot] = _quantile_bounds(weight_values[slot], q_low=q_low, q_high=q_high)

    items: Dict[int, List[SlotItem]] = {}
    index: Dict[int, Dict[str, int]] = {}

    for slot in [1, 2, 3, 4]:
        lst = list(items_by_smiles[slot].values())
        items[slot] = lst
        index[slot] = {it.smiles: j for j, it in enumerate(lst)}
        lo, hi = bounds[slot]
        print(f"[Bank] arch={args.arch_type} slot={slot} items={len(lst)} raw_w~[{lo:.6g}, {hi:.6g}]")

    return Bank(items=items, index=index, bounds=bounds)


def intersect_valid_indices(bankE: Bank, bankS: Bank) -> Dict[int, List[int]]:
    valid: Dict[int, List[int]] = {}
    for slot in [1, 2, 3, 4]:
        sS = set(bankS.index[slot].keys())
        v = [i for i, it in enumerate(bankE.items[slot]) if it.smiles in sS]
        valid[slot] = v
        print(f"[Intersect] slot={slot}: valid={len(v)}/{len(bankE.items[slot])}")
    return valid


def assemble_batch(
    bank: Bank,
    chosen_idx: List[Tuple[int, int, int, int, int]],  # (i1, i2, i3, i4, has4)
    weights: List[Tuple[float, float, float, float]],
    device: str,
    arch_type: str,
) -> Dict[str, Any]:
    stems = slot_tensor_stems(arch_type)
    B = len(chosen_idx)
    batch: Dict[str, Any] = {}

    placeholder4 = bank.items[4][0] if len(bank.items[4]) > 0 else bank.items[3][0]

    for slot in [1, 2, 3, 4]:
        for stem in stems:
            key = f"{stem}_{slot}"
            xs = []
            for j in range(B):
                i1, i2, i3, i4, has4 = chosen_idx[j]
                idx = [i1, i2, i3, i4][slot - 1]
                if slot == 4 and has4 == 0:
                    it = placeholder4
                else:
                    it = bank.items[slot][idx]
                xs.append(it.tensors[stem])
            batch[key] = torch.stack(xs, dim=0).to(device)

    for slot in [1, 2, 3, 4]:
        t_list = []
        w_list = []
        for j in range(B):
            i1, i2, i3, i4, has4 = chosen_idx[j]
            idx = [i1, i2, i3, i4][slot - 1]
            if slot == 4 and has4 == 0:
                dim = int(bank.items[4][0].type_vec.shape[0]) if len(bank.items[4]) > 0 else len(TYPE_4)
                tvec = np.zeros((dim,), dtype=np.float32)
                w = 0.0
            else:
                tvec = bank.items[slot][idx].type_vec
                w = weights[j][slot - 1]
            t_list.append(torch.tensor(tvec, dtype=torch.float32))
            w_list.append(float(w))
        batch[f"type_{slot}"] = torch.stack(t_list, dim=0).to(device)
        batch[f"weight_{slot}"] = torch.tensor(w_list, dtype=torch.float32).to(device)

    batch["has_4"] = torch.tensor([h for *_, h in chosen_idx], dtype=torch.float32).to(device)
    return batch


def map_chosenE_to_chosenS(
    bankE: Bank,
    bankS: Bank,
    chosen_E: List[Tuple[int, int, int, int, int]]
) -> List[Tuple[int, int, int, int, int]]:
    chosen_S: List[Tuple[int, int, int, int, int]] = []
    for (i1, i2, i3, i4, has4) in chosen_E:
        sm1 = bankE.items[1][i1].smiles
        sm2 = bankE.items[2][i2].smiles
        sm3 = bankE.items[3][i3].smiles
        sm4 = bankE.items[4][i4].smiles if has4 == 1 else None

        j1 = bankS.index[1][sm1]
        j2 = bankS.index[2][sm2]
        j3 = bankS.index[3][sm3]
        if has4 == 1 and sm4 is not None and sm4 in bankS.index[4]:
            j4 = bankS.index[4][sm4]
        else:
            j4 = 0 if len(bankS.items[4]) > 0 else j3
            has4 = 0
        chosen_S.append((j1, j2, j3, j4, has4))
    return chosen_S


@torch.no_grad()
def predict_batch_chunked(
    argsE, argsS,
    bankE: Bank, bankS: Bank,
    chosen_E: List[Tuple[int, int, int, int, int]],
    weights: List[Tuple[float, float, float, float]],
    bs: int = 32,
    use_amp: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    outE: List[torch.Tensor] = []
    outS: List[torch.Tensor] = []
    is_cuda = str(argsE.device).startswith("cuda") and torch.cuda.is_available()

    for st in range(0, len(chosen_E), bs):
        ed = min(st + bs, len(chosen_E))
        ch = chosen_E[st:ed]
        wt = weights[st:ed]
        chS = map_chosenE_to_chosenS(bankE, bankS, ch)

        inpE = assemble_batch(bankE, ch, wt, argsE.device, argsE.arch_type)
        inpS = assemble_batch(bankS, chS, wt, argsS.device, argsS.arch_type)

        if use_amp and is_cuda:
            with torch.cuda.amp.autocast(dtype=torch.float16):
                yE_z, _ = argsE.model(inpE)
                yS_z, _ = argsS.model(inpS)
        else:
            yE_z, _ = argsE.model(inpE)
            yS_z, _ = argsS.model(inpS)

        outE.append(yE_z[:, 0].detach().cpu())
        outS.append(yS_z[:, 0].detach().cpu())

    predE = torch.cat(outE, dim=0).numpy()
    predS = torch.cat(outS, dim=0).numpy()
    return predE, predS


# ----------------------------
# Evaluation helpers
# ----------------------------
SMILES_COLS = ["smiles1", "smiles2", "smiles3", "smiles4"]
WEIGHT_COLS = ["weight1", "weight2", "weight3", "weight4"]
TYPE_COLS = ["type1", "type2", "type3", "type4"]


def norm_str(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    s = str(x).strip()
    if s.lower() == "nan":
        return ""
    return s


def has_all_type_cols_df(df: pd.DataFrame) -> bool:
    return all(c in df.columns for c in TYPE_COLS)


def extract_components_from_series(row: pd.Series, use_type: bool):
    comps = []
    for i in range(4):
        sm = norm_str(row.get(SMILES_COLS[i], ""))
        if sm == "":
            continue
        w = float(row.get(WEIGHT_COLS[i], 0.0))
        ty = ""
        if use_type:
            ty = norm_str(row.get(TYPE_COLS[i], ""))
        comps.append((sm, w, ty))
    return comps


def extract_components_from_record(rec: Dict[str, Any], use_type: bool):
    comps = []
    for i in range(1, 5):
        sm = norm_str(rec.get(f"smiles{i}", ""))
        if sm == "":
            continue
        w = float(rec.get(f"weight{i}", 0.0))
        ty = ""
        if use_type:
            ty = norm_str(rec.get(f"type{i}", ""))
        comps.append((sm, w, ty))
    return comps


def composition_key(comps):
    return tuple(sorted([sm for sm, _, _ in comps]))


def pad_and_align_weights(comps, D: int, use_type: bool):
    comps2 = list(comps)
    while len(comps2) < D:
        comps2.append(("", 0.0, ""))
    if use_type:
        comps2.sort(key=lambda x: (x[0], x[2]))
    else:
        comps2.sort(key=lambda x: x[0])
    aligned_smiles = [sm for sm, _, _ in comps2[:D]]
    aligned_weights = [w for _, w, _ in comps2[:D]]
    return aligned_smiles, np.array(aligned_weights, dtype=float)


def compute_weight_l2(cand_w: np.ndarray, tgt_w: np.ndarray):
    diff = cand_w - tgt_w
    return float(np.sqrt(np.sum(diff * diff)))


def composition_match_and_weight_l2(
    rec: Dict[str, Any],
    tgt_row: pd.Series,
    include_w4_when_missing: bool,
    eps: float = 1e-12,
) -> Tuple[bool, float]:
    use_type = all(c in tgt_row.index for c in TYPE_COLS) and all(f"type{i}" in rec for i in range(1, 5))

    tgt_comps = extract_components_from_series(tgt_row, use_type=use_type)
    cand_comps = extract_components_from_record(rec, use_type=use_type)

    tgt_key = composition_key(tgt_comps)
    cand_key = composition_key(cand_comps)

    tgt_num = len(tgt_comps)
    cand_num = len(cand_comps)

    is_match = (tgt_key == cand_key) and (tgt_num == cand_num)
    if not is_match:
        return False, 0.0

    if (tgt_num < 4) and (not include_w4_when_missing):
        D = tgt_num
    else:
        D = 4

    _, tgt_w = pad_and_align_weights(tgt_comps, D=D, use_type=use_type)
    _, cand_w = pad_and_align_weights(cand_comps, D=D, use_type=use_type)

    tgt_w = np.nan_to_num(tgt_w, nan=0.0, posinf=0.0, neginf=0.0)
    cand_w = np.nan_to_num(cand_w, nan=0.0, posinf=0.0, neginf=0.0)

    if float(np.sum(np.abs(tgt_w))) < eps:
        return True, 0.0

    return True, compute_weight_l2(cand_w, tgt_w)


# ----------------------------
# Method 2: Learned discrete proposal
# ----------------------------
class ProposalCEMDiscrete:
    def __init__(
        self,
        n1: int, n2: int, n3: int, n4: int,
        has4_allowed: bool,
        eps: float = 1e-6,
        ema: float = 1.0,
        mix_uniform: float = 0.05,
        temperature: float = 1.0,
    ):
        self.n = {1: int(n1), 2: int(n2), 3: int(n3), 4: int(n4)}
        self.has4_allowed = bool(has4_allowed)
        self.eps = float(eps)
        self.ema = float(ema)
        self.mix_uniform = float(mix_uniform)
        self.temperature = float(temperature)

        # initialize with uniform pseudo-counts
        self.counts = {
            1: np.ones((self.n[1],), dtype=np.float64),
            2: np.ones((self.n[2],), dtype=np.float64),
            3: np.ones((self.n[3],), dtype=np.float64),
            4: np.ones((self.n[4],), dtype=np.float64) if self.n[4] > 0 else np.ones((1,), dtype=np.float64),
        }
        # has4 counts: [count0, count1]
        self.has4_counts = np.array([1.0, 1.0], dtype=np.float64)

    def _probs_from_counts(self, c: np.ndarray) -> np.ndarray:
        c = np.asarray(c, dtype=np.float64)
        logits = np.log(c + self.eps) / max(self.temperature, 1e-6)
        logits = logits - float(np.max(logits))
        p = np.exp(logits)
        p = p / max(float(np.sum(p)), self.eps)
        if self.mix_uniform > 0:
            p = (1.0 - self.mix_uniform) * p + self.mix_uniform * (1.0 / len(p))
        p = p / max(float(np.sum(p)), self.eps)
        return p

    def update_from_elites(self, elites: List[Dict[str, Any]]):
        if len(elites) == 0:
            return

        new_counts = {
            1: np.ones_like(self.counts[1]),
            2: np.ones_like(self.counts[2]),
            3: np.ones_like(self.counts[3]),
            4: np.ones_like(self.counts[4]),
        }
        new_has4 = np.array([1.0, 1.0], dtype=np.float64)

        for p in elites:
            h4 = int(p.get("has4", 0))
            new_has4[h4] += 1.0

            for slot in [1, 2, 3]:
                idx = int(p.get(f"idx{slot}", 0))
                if 0 <= idx < len(new_counts[slot]):
                    new_counts[slot][idx] += 1.0

            # slot4 only meaningful when allowed and has4==1
            if self.n[4] > 0 and self.has4_allowed and h4 == 1:
                idx4 = int(p.get("idx4", 0))
                if 0 <= idx4 < len(new_counts[4]):
                    new_counts[4][idx4] += 1.0

        # EMA update (ema=1.0 means overwrite)
        a = float(np.clip(self.ema, 0.0, 1.0))
        for slot in [1, 2, 3, 4]:
            self.counts[slot] = (1.0 - a) * self.counts[slot] + a * new_counts[slot]
        self.has4_counts = (1.0 - a) * self.has4_counts + a * new_has4

    def sample(self, rng: np.random.Generator) -> Dict[str, Any]:
        if not self.has4_allowed or self.n[4] <= 0:
            has4 = 0
        else:
            p_has4 = self._probs_from_counts(self.has4_counts)
            has4 = int(rng.choice(2, p=p_has4))

        out = {"has4": has4}
        for slot in [1, 2, 3]:
            p = self._probs_from_counts(self.counts[slot])
            out[f"idx{slot}"] = int(rng.choice(self.n[slot], p=p))

        if has4 == 1 and self.n[4] > 0 and self.has4_allowed:
            p4 = self._probs_from_counts(self.counts[4])
            out["idx4"] = int(rng.choice(self.n[4], p=p4))
        else:
            out["idx4"] = 0

        return out


# ----------------------------
# Warm-start params
# ----------------------------
def build_warmstart_params_from_split(
    argsE, bankE: Bank, bankS: Bank, validE: Dict[int, List[int]],
    split: str,
    max_collect: int = 0,
) -> List[Dict[str, Any]]:
    dl = get_data_loader(argsE, split)
    dl = _select_loader(dl, split)

    ws_params = []
    for batch in dl:
        if "weight_1" in batch and torch.is_tensor(batch["weight_1"]):
            B = int(batch["weight_1"].size(0))
        else:
            B = len(batch["smiles_1"])

        has4_arr = batch.get("has_4", None)

        for i in range(B):
            sm1 = str(batch["smiles_1"][i]).strip()
            sm2 = str(batch["smiles_2"][i]).strip()
            sm3 = str(batch["smiles_3"][i]).strip()

            has4 = 1
            if has4_arr is not None:
                has4 = int(has4_arr[i].item()) if torch.is_tensor(has4_arr) else int(has4_arr[i])

            sm4 = str(batch["smiles_4"][i]).strip() if ("smiles_4" in batch and has4 == 1) else ""

            if sm1 not in bankE.index[1] or sm1 not in bankS.index[1]:
                continue
            if sm2 not in bankE.index[2] or sm2 not in bankS.index[2]:
                continue
            if sm3 not in bankE.index[3] or sm3 not in bankS.index[3]:
                continue
            if has4 == 1:
                if sm4 == "" or sm4 not in bankE.index[4] or sm4 not in bankS.index[4]:
                    continue

            i1 = bankE.index[1][sm1]
            i2 = bankE.index[2][sm2]
            i3 = bankE.index[3][sm3]
            i4 = bankE.index[4][sm4] if has4 == 1 else (validE[4][0] if len(validE[4]) > 0 else i3)

            if i1 not in validE[1] or i2 not in validE[2] or i3 not in validE[3]:
                continue

            idx1 = validE[1].index(i1)
            idx2 = validE[2].index(i2)
            idx3 = validE[3].index(i3)
            idx4 = validE[4].index(i4) if (has4 == 1 and i4 in validE[4]) else 0

            def _get_w(key):
                v = batch[key][i]
                return float(v.item()) if torch.is_tensor(v) else float(v)

            ws_params.append({
                "has4": int(has4),
                "idx1": int(idx1), "idx2": int(idx2), "idx3": int(idx3), "idx4": int(idx4),
                "w1": _get_w("weight_1"),
                "w2": _get_w("weight_2"),
                "w3": _get_w("weight_3"),
                "w4": _get_w("weight_4") if (has4 == 1 and "weight_4" in batch) else 0.0
            })

            if max_collect > 0 and len(ws_params) >= max_collect:
                return ws_params

    return ws_params


# ----------------------------
# BO for one target (with discrete-only proposal)
# ----------------------------
def bo_search_one_target(
    targetE_org: float,
    targetS_org: float,
    tgt_row: pd.Series,
    argsE, argsS,
    bankE: Bank, bankS: Bank,
    validE: Dict[int, List[int]],
    bounds: Dict[int, Tuple[float, float]],
    cfg,
    warmstart_params: Optional[List[Dict[str, Any]]] = None,
    seed_for_this_target: int = 1,
) -> pd.DataFrame:
    targetE_z = (targetE_org - float(argsE.mean)) / float(argsE.std)
    targetS_z = (targetS_org - float(argsS.mean)) / float(argsS.std)

    if cfg.multi_objective and MOTPESampler is not None:
        sampler = MOTPESampler(seed=seed_for_this_target)
        study = optuna.create_study(directions=["minimize", "minimize"], sampler=sampler)
    else:
        sampler = TPESampler(seed=seed_for_this_target, multivariate=True)
        study = optuna.create_study(direction="minimize", sampler=sampler)

    # Warm-start
    if cfg.warmstart_k > 0 and warmstart_params is not None and len(warmstart_params) > 0:
        ws = warmstart_params[: min(cfg.warmstart_k, len(warmstart_params))]
        if cfg.warmstart_shuffle:
            ws = ws[:]
            random.Random(seed_for_this_target).shuffle(ws)
            ws = ws[: min(cfg.warmstart_k, len(ws))]
        for p in ws:
            pp = dict(p)
            if len(validE[4]) == 0:
                pp["has4"] = 0
                pp["idx4"] = 0
                pp["w4"] = 0.0
            study.enqueue_trial(pp)

    # Discrete-only proposal (CEM)
    rng = np.random.default_rng(seed_for_this_target + 13579)
    proposal = None
    if cfg.proposal_enable:
        proposal = ProposalCEMDiscrete(
            n1=len(validE[1]), n2=len(validE[2]), n3=len(validE[3]), n4=len(validE[4]),
            has4_allowed=(len(validE[4]) > 0),
            eps=float(cfg.proposal_eps),
            ema=float(cfg.proposal_ema),
            mix_uniform=float(cfg.proposal_mix_uniform),
            temperature=float(cfg.proposal_temperature),
        )

    def propose_optuna(trial: optuna.Trial) -> Dict[str, Any]:
        has4 = 0 if len(validE[4]) == 0 else trial.suggest_int("has4", 0, 1)

        idx1 = trial.suggest_int("idx1", 0, len(validE[1]) - 1)
        idx2 = trial.suggest_int("idx2", 0, len(validE[2]) - 1)
        idx3 = trial.suggest_int("idx3", 0, len(validE[3]) - 1)
        idx4 = trial.suggest_int("idx4", 0, len(validE[4]) - 1) if has4 == 1 and len(validE[4]) > 0 else 0

        def suggest_w(name: str, lo: float, hi: float) -> float:
            if cfg.log_weight_sampling:
                lo2 = max(lo, cfg.min_positive)
                hi2 = max(hi, lo2 * (1.0 + 1e-6))
                return trial.suggest_float(name, lo2, hi2, log=True)
            return trial.suggest_float(name, lo, hi)

        w1 = suggest_w("w1", bounds[1][0], bounds[1][1])
        w2 = suggest_w("w2", bounds[2][0], bounds[2][1])
        w3 = suggest_w("w3", bounds[3][0], bounds[3][1])
        w4 = suggest_w("w4", bounds[4][0], bounds[4][1]) if has4 == 1 else 0.0

        return {"has4": has4, "idx1": idx1, "idx2": idx2, "idx3": idx3, "idx4": idx4,
                "w1": w1, "w2": w2, "w3": w3, "w4": w4}

    # history for proposal update: (dist_z, params_dict_in_optuna_space)
    history: List[Tuple[float, Dict[str, Any]]] = []

    records_scored: List[Tuple[float, Dict[str, Any]]] = []
    n_done = 0

    while n_done < cfg.n_trials:
        bsz = min(cfg.batch_eval, cfg.n_trials - n_done)

        trials: List[optuna.Trial] = []
        params_list: List[Dict[str, Any]] = []
        chosenE: List[Tuple[int, int, int, int, int]] = []
        weights: List[Tuple[float, float, float, float]] = []

        for _ in range(bsz):
            # If proposal is enabled and sufficiently warmed up, we enqueue a discrete-only trial.
            use_prop = (
                proposal is not None
                and (n_done >= int(cfg.proposal_warmup))
                and (len(history) >= int(cfg.proposal_warmup))
                and (rng.random() < float(cfg.proposal_p))
            )
            if use_prop:
                p_disc = proposal.sample(rng)
                # Make sure has4 is valid when slot4 intersection is empty
                if len(validE[4]) == 0:
                    p_disc["has4"] = 0
                    p_disc["idx4"] = 0
                study.enqueue_trial(p_disc)

            tr = study.ask()
            p = propose_optuna(tr)

            has4 = int(p["has4"])
            i1 = validE[1][int(p["idx1"])]
            i2 = validE[2][int(p["idx2"])]
            i3 = validE[3][int(p["idx3"])]
            i4 = validE[4][int(p["idx4"])] if (has4 == 1 and len(validE[4]) > 0) else (
                validE[4][0] if len(validE[4]) > 0 else i3
            )

            trials.append(tr)
            params_list.append(p)
            chosenE.append((i1, i2, i3, i4, has4))
            weights.append((float(p["w1"]), float(p["w2"]), float(p["w3"]), float(p["w4"]) if has4 == 1 else 0.0))

        predE_z, predS_z = predict_batch_chunked(
            argsE, argsS, bankE, bankS,
            chosenE, weights,
            bs=max(1, min(cfg.pred_bs, len(chosenE))),
            use_amp=bool(cfg.pred_amp),
        )

        for j, tr in enumerate(trials):
            p = params_list[j]
            i1, i2, i3, i4, has4 = chosenE[j]

            e_z = float(predE_z[j])
            s_z = float(predS_z[j])

            errE = abs(e_z - targetE_z)
            errS = abs(s_z - targetS_z)
            dist_z = math.sqrt(errE * errE + errS * errS)

            # Optional conditional weight penalty (default off)
            weight_pen = 0.0
            if float(cfg.beta_weight) > 0:
                # Build a lightweight record for matching/penalty
                it1 = bankE.items[1][i1]
                it2 = bankE.items[2][i2]
                it3 = bankE.items[3][i3]
                rec_tmp = {
                    "smiles1": it1.smiles, "type1": decode_type_from_onehot(it1.type_vec, slot=1), "weight1": float(p["w1"]),
                    "smiles2": it2.smiles, "type2": decode_type_from_onehot(it2.type_vec, slot=2), "weight2": float(p["w2"]),
                    "smiles3": it3.smiles, "type3": decode_type_from_onehot(it3.type_vec, slot=3), "weight3": float(p["w3"]),
                    "smiles4": "", "type4": "", "weight4": 0.0,
                }
                if has4 == 1:
                    it4 = bankE.items[4][i4]
                    rec_tmp["smiles4"] = it4.smiles
                    rec_tmp["type4"] = decode_type_from_onehot(it4.type_vec, slot=4)
                    rec_tmp["weight4"] = float(p["w4"])

                is_match, w_l2 = composition_match_and_weight_l2(
                    rec=rec_tmp,
                    tgt_row=tgt_row,
                    include_w4_when_missing=bool(cfg.include_w4_when_missing),
                    eps=float(cfg.eps),
                )
                if bool(cfg.weight_penalty_on_match_only):
                    weight_pen = float(w_l2) if is_match else 0.0
                else:
                    weight_pen = float(w_l2)

            # Optuna objective (keeps your original BO objective, optionally plus penalty)
            if cfg.multi_objective and MOTPESampler is not None:
                if float(cfg.beta_weight) > 0:
                    study.tell(tr, (errE + float(cfg.beta_weight) * weight_pen,
                                    errS + float(cfg.beta_weight) * weight_pen))
                else:
                    study.tell(tr, (errE, errS))
            else:
                alpha = float(cfg.alpha)
                base_obj = alpha * errE + (1.0 - alpha) * errS
                obj = base_obj + float(cfg.beta_weight) * weight_pen
                study.tell(tr, obj)

            if proposal is not None:
                history.append((dist_z, {
                    "has4": int(p["has4"]),
                    "idx1": int(p["idx1"]), "idx2": int(p["idx2"]), "idx3": int(p["idx3"]), "idx4": int(p["idx4"]),
                }))

            # predictions in original units
            predE_org = e_z * float(argsE.std) + float(argsE.mean)
            predS_org = s_z * float(argsS.std) + float(argsS.mean)

            it1 = bankE.items[1][i1]
            it2 = bankE.items[2][i2]
            it3 = bankE.items[3][i3]

            if has4 == 1:
                it4 = bankE.items[4][i4]
                smi4 = it4.smiles
                type4_str = decode_type_from_onehot(it4.type_vec, slot=4)
                w4 = float(p["w4"])
            else:
                smi4 = ""
                type4_str = ""
                w4 = 0.0

            record = {
                "smiles1": it1.smiles,
                "type1": decode_type_from_onehot(it1.type_vec, slot=1),
                "weight1": float(p["w1"]),

                "smiles2": it2.smiles,
                "type2": decode_type_from_onehot(it2.type_vec, slot=2),
                "weight2": float(p["w2"]),

                "smiles3": it3.smiles,
                "type3": decode_type_from_onehot(it3.type_vec, slot=3),
                "weight3": float(p["w3"]),

                "smiles4": smi4,
                "type4": type4_str,
                "weight4": w4,

                "label1": float(predE_org),
                "label2": float(predS_org),
            }

            records_scored.append((dist_z, record))

        n_done += bsz

        # Update proposal periodically using elites in history
        if proposal is not None and (n_done % max(int(cfg.proposal_update_every), 1) == 0) and len(history) > 0:
            history_sorted = sorted(history, key=lambda x: x[0])
            if int(cfg.proposal_elite_k) > 0:
                elite_k = min(int(cfg.proposal_elite_k), len(history_sorted))
            else:
                elite_k = max(1, int(len(history_sorted) * float(cfg.proposal_elite_frac)))
            elites = [p for _, p in history_sorted[:elite_k]]
            proposal.update_from_elites(elites)

    records_scored.sort(key=lambda x: x[0])

    export_n = int(cfg.export_topk) if cfg.export_topk > 0 else len(records_scored)
    export_n = min(export_n, len(records_scored))
    records_top = [r for _, r in records_scored[:export_n]]

    cand_df = pd.DataFrame(
        records_top,
        columns=[
            "smiles1", "type1", "weight1",
            "smiles2", "type2", "weight2",
            "smiles3", "type3", "weight3",
            "smiles4", "type4", "weight4",
            "label1", "label2",
        ],
    )
    return cand_df


# ----------------------------
# Evaluation (order-invariant composition match)
# ----------------------------
LABEL_COLS = ["label1", "label2"]


def has_all_type_cols(df: pd.DataFrame) -> bool:
    return all(c in df.columns for c in TYPE_COLS)


def extract_components(row: pd.Series, use_type: bool):
    comps = []
    for i in range(4):
        sm = norm_str(row.get(SMILES_COLS[i], ""))
        if sm == "":
            continue
        w = float(row.get(WEIGHT_COLS[i], 0.0))
        ty = ""
        if use_type:
            ty = norm_str(row.get(TYPE_COLS[i], ""))
        comps.append((sm, w, ty))
    return comps


def compute_weight_errors(cand_w: np.ndarray, tgt_w: np.ndarray, eps: float = 1e-12):
    abs_err = np.abs(cand_w - tgt_w.reshape(1, -1))
    l1 = abs_err.sum(axis=1)
    l2 = np.sqrt((abs_err ** 2).sum(axis=1))
    mae = abs_err.mean(axis=1)
    denom = np.maximum(np.abs(tgt_w.reshape(1, -1)), eps)
    rel_mae = (abs_err / denom).mean(axis=1)
    return abs_err, l1, l2, mae, rel_mae


def parse_k_list(s: str):
    return [int(x.strip()) for x in s.split(",") if x.strip() != ""]


def evaluate_candidates_vs_target(
    cand_df: pd.DataFrame,
    tgt_row: pd.Series,
    k_list: List[int],
    include_w4_when_missing: bool,
    eps: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cand_df = cand_df.copy()

    use_type = has_all_type_cols(cand_df) and all(c in tgt_row.index for c in TYPE_COLS)

    tgt_comps = extract_components(tgt_row, use_type=use_type)
    tgt_key = composition_key(tgt_comps)
    tgt_num = len(tgt_comps)

    if (tgt_num < 4) and (not include_w4_when_missing):
        D = tgt_num
    else:
        D = 4

    tgt_aligned_smiles, tgt_w = pad_and_align_weights(tgt_comps, D=D, use_type=use_type)

    keys = []
    nums = []
    for _, r in cand_df.iterrows():
        comps = extract_components(r, use_type=use_type)
        keys.append(composition_key(comps))
        nums.append(len(comps))

    match_mask = np.array([(k == tgt_key) and (n == tgt_num) for k, n in zip(keys, nums)], dtype=bool)

    rows = []
    N = len(cand_df)

    for K in k_list:
        K_eff = min(int(K), N)
        sub_mask = match_mask[:K_eff]

        comp_hit = bool(np.any(sub_mask))
        first_rank = int(np.argmax(sub_mask) + 1) if comp_hit else -1

        row = {
            "K": K_eff,
            "CompositionMatch@K": int(comp_hit),
            "FirstCompositionMatchRank@K": first_rank,
            "NumMatches@K": int(np.sum(sub_mask)),
        }
        for i in range(1, 5):
            row[f"AlignedSmiles_pos{i}"] = tgt_aligned_smiles[i - 1] if i <= D else ""

        if comp_hit:
            idxs = np.where(sub_mask)[0]
            cand_w_list = []
            for idx in idxs:
                comps = extract_components(cand_df.iloc[idx], use_type=use_type)
                _, cw = pad_and_align_weights(comps, D=D, use_type=use_type)
                cand_w_list.append(cw)
            cand_w_mat = np.stack(cand_w_list, axis=0)

            abs_err, l1, l2, mae, rel_mae = compute_weight_errors(cand_w_mat, tgt_w, eps=eps)
            best_j = int(np.argmin(l2))
            best_idx_global = int(idxs[best_j])

            row.update({
                "BestWeightL2@K": float(l2[best_j]),
                "BestWeightL1@K": float(l1[best_j]),
                "BestWeightMAE@K": float(mae[best_j]),
                "BestWeightRelMAE@K": float(rel_mae[best_j]),
                "BestMatchRank@K": int(best_idx_global + 1),
            })

            best_abs = abs_err[best_j]
            for i in range(1, 5):
                row[f"BestAbsErr_weight{i}"] = float(best_abs[i - 1]) if i <= D else np.nan
        else:
            row.update({
                "BestWeightL2@K": np.nan,
                "BestWeightL1@K": np.nan,
                "BestWeightMAE@K": np.nan,
                "BestWeightRelMAE@K": np.nan,
                "BestMatchRank@K": -1,
            })
            for i in range(1, 5):
                row[f"BestAbsErr_weight{i}"] = np.nan

        rows.append(row)

    summary_df = pd.DataFrame(rows)

    idx_pool = np.where(match_mask)[0]
    if len(idx_pool) == 0:
        best_df = pd.DataFrame()
    else:
        cand_w_list = []
        for idx in idx_pool:
            comps = extract_components(cand_df.iloc[idx], use_type=use_type)
            _, cw = pad_and_align_weights(comps, D=D, use_type=use_type)
            cand_w_list.append(cw)
        cand_w_mat = np.stack(cand_w_list, axis=0)
        abs_err, l1, l2, mae, rel_mae = compute_weight_errors(cand_w_mat, tgt_w, eps=eps)
        best_j = int(np.argmin(l2))
        best_idx = int(idx_pool[best_j])

        best_row = cand_df.iloc[best_idx].copy()
        best_row["WeightL2"] = float(l2[best_j])
        best_row["WeightL1"] = float(l1[best_j])
        best_row["WeightMAE"] = float(mae[best_j])
        best_row["WeightRelMAE"] = float(rel_mae[best_j])

        for i in range(1, 5):
            best_row[f"AlignedSmiles_pos{i}"] = tgt_aligned_smiles[i - 1] if i <= D else ""
        best_abs = abs_err[best_j]
        for i in range(1, 5):
            best_row[f"AbsErrAligned_pos{i}"] = float(best_abs[i - 1]) if i <= D else np.nan

        best_df = best_row.to_frame().T

    return summary_df, best_df


# ----------------------------
# Main
# ----------------------------
def build_argparse():
    p = argparse.ArgumentParser()

    p.add_argument("--test_csv", required=True, type=str, help="test.csv with target rows (has label1,label2).")
    p.add_argument("--out_dir", default="bo_testset_results", type=str)

    # Forward models
    p.add_argument("--arch_E", required=True, type=str)
    p.add_argument("--dataset_E", required=True, type=str)
    p.add_argument("--ckpt_E", required=True, type=str)
    p.add_argument("--dict_path_E", default="./pides/weights/mol_dict.txt", type=str)

    p.add_argument("--arch_S", required=True, type=str)
    p.add_argument("--dataset_S", required=True, type=str)
    p.add_argument("--ckpt_S", required=True, type=str)
    p.add_argument("--dict_path_S", default="./pides/weights/mol_dict.txt", type=str)

    # Device / seed
    p.add_argument("--device", default="cuda:0", type=str)
    p.add_argument("--seed", default=1, type=int)
    p.add_argument("--seed_offset_per_target", action="store_true",
                   help="If set, each target uses seed+target_id for BO randomness.")

    # Bank
    p.add_argument("--bank_split", default="train", choices=["train", "valid", "test"])
    p.add_argument("--bank_max_batches", default=0, type=int)
    p.add_argument("--q_low", default=0.01, type=float)
    p.add_argument("--q_high", default=0.99, type=float)

    # BO settings
    p.add_argument("--n_trials", default=1000, type=int)
    p.add_argument("--batch_eval", default=32, type=int)
    p.add_argument("--export_topk", default=10000, type=int)
    p.add_argument("--multi_objective", action="store_true")
    p.add_argument("--alpha", default=0.5, type=float)

    # warmstart
    p.add_argument("--warmstart_k", default=300, type=int)
    p.add_argument("--warmstart_shuffle", action="store_true")
    p.add_argument("--warmstart_max_collect", default=0, type=int)

    # weight sampling
    p.add_argument("--log_weight_sampling", action="store_true")
    p.add_argument("--min_positive", default=1e-12, type=float)

    # OOM knobs
    p.add_argument("--pred_bs", default=32, type=int)
    p.add_argument("--pred_amp", action="store_true")

    # Evaluation
    p.add_argument("--k_list", default="1,5,10,20,50,100,500,1000,5000,10000", type=str)
    p.add_argument("--include_w4_when_missing", action="store_true")
    p.add_argument("--eps", default=1e-12, type=float)

    # Target subset control
    p.add_argument("--start_idx", default=0, type=int)
    p.add_argument("--max_targets", default=0, type=int)
    p.add_argument("--skip_done", action="store_true")

    # ----------------------------
    # Method 2: discrete-only proposal knobs
    # ----------------------------
    p.add_argument("--proposal_enable", action="store_true",
                   help="Enable discrete-only learned proposal (has4 + idx1..idx4).")
    p.add_argument("--proposal_p", default=0.35, type=float,
                   help="Probability to enqueue a proposal-based discrete trial (after warmup).")
    p.add_argument("--proposal_warmup", default=300, type=int,
                   help="Minimum evaluated trials before using proposal.")
    p.add_argument("--proposal_update_every", default=200, type=int,
                   help="Update proposal distribution every N evaluated trials.")
    p.add_argument("--proposal_elite_k", default=200, type=int,
                   help="Elite size for proposal update. If <=0, use proposal_elite_frac.")
    p.add_argument("--proposal_elite_frac", default=0.1, type=float,
                   help="Elite fraction if proposal_elite_k<=0.")
    p.add_argument("--proposal_eps", default=1e-6, type=float)
    p.add_argument("--proposal_ema", default=1.0, type=float,
                   help="EMA for proposal counts update; 1.0 means overwrite with current elites.")
    p.add_argument("--proposal_mix_uniform", default=0.05, type=float,
                   help="Mix proposal categorical with uniform to avoid collapse.")
    p.add_argument("--proposal_temperature", default=1.0, type=float,
                   help="Softmax temperature for proposal sampling; >1 flatter, <1 sharper.")

    # Conditional weight penalty
    p.add_argument("--beta_weight", default=0.0, type=float,
                   help="Add beta_weight * WeightL2 penalty to BO objective (see weight_penalty_on_match_only).")
    p.add_argument("--weight_penalty_on_match_only", action="store_true",
                   help="If set, weight penalty is applied only when composition matches the target row.")

    return p.parse_args()


def read_test_csv_auto_sep(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
        if df.shape[1] <= 1:
            df = pd.read_csv(path, sep="\t")
    except Exception:
        df = pd.read_csv(path, sep="\t")
    return df


def main():
    cfg = build_argparse()
    os.makedirs(cfg.out_dir, exist_ok=True)

    set_seed(cfg.seed)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    test_df = read_test_csv_auto_sep(cfg.test_csv)
    need_cols = [
        "smiles1", "type1", "weight1",
        "smiles2", "type2", "weight2",
        "smiles3", "type3", "weight3",
        "smiles4", "type4", "weight4",
        "label1", "label2"
    ]
    miss = [c for c in need_cols if c not in test_df.columns]
    if miss:
        raise ValueError(f"test_csv missing columns: {miss}. Found: {list(test_df.columns)}")

    start = max(0, int(cfg.start_idx))
    if cfg.max_targets and cfg.max_targets > 0:
        end = min(len(test_df), start + int(cfg.max_targets))
    else:
        end = len(test_df)
    targets_df = test_df.iloc[start:end].reset_index(drop=True)
    print(f"[Targets] loaded {len(test_df)} rows, running subset [{start}:{end}) => {len(targets_df)} targets")

    # Load forward models
    argsE = argparse.Namespace(
        arch_type=cfg.arch_E, dataset=cfg.dataset_E, dict_path=cfg.dict_path_E,
        load_ckpt_path=cfg.ckpt_E, device=cfg.device, batch_size=32, num_workers=4
    )
    argsS = argparse.Namespace(
        arch_type=cfg.arch_S, dataset=cfg.dataset_S, dict_path=cfg.dict_path_S,
        load_ckpt_path=cfg.ckpt_S, device=cfg.device, batch_size=32, num_workers=4
    )
    argsE = load_trained(argsE)
    argsS = load_trained(argsS)

    # Build banks
    max_batches = None if cfg.bank_max_batches <= 0 else int(cfg.bank_max_batches)
    bankE = build_bank_from_split(argsE, split=cfg.bank_split, q_low=cfg.q_low, q_high=cfg.q_high, max_batches=max_batches)
    bankS = build_bank_from_split(argsS, split=cfg.bank_split, q_low=cfg.q_low, q_high=cfg.q_high, max_batches=max_batches)

    validE = intersect_valid_indices(bankE, bankS)
    for slot in [1, 2, 3]:
        if len(validE[slot]) == 0:
            raise RuntimeError(f"No intersection molecules in slot {slot} between E and S banks.")
    if len(validE[4]) == 0:
        print("[Warn] slot4 intersection empty -> BO will effectively use has4=0 always.")

    bounds = {}
    for slot in [1, 2, 3, 4]:
        lo = max(bankE.bounds[slot][0], bankS.bounds[slot][0])
        hi = min(bankE.bounds[slot][1], bankS.bounds[slot][1])
        if hi <= lo:
            lo = min(bankE.bounds[slot][0], bankS.bounds[slot][0])
            hi = max(bankE.bounds[slot][1], bankS.bounds[slot][1])
        bounds[slot] = (float(lo), float(hi))
        print(f"[Bounds] slot={slot}: raw_w~[{bounds[slot][0]:.6g}, {bounds[slot][1]:.6g}]")

    # Warm-start pool (build once)
    warmstart_pool = None
    if cfg.warmstart_k > 0:
        warmstart_pool = build_warmstart_params_from_split(
            argsE=argsE, bankE=bankE, bankS=bankS, validE=validE,
            split=cfg.bank_split,
            max_collect=int(cfg.warmstart_max_collect) if cfg.warmstart_max_collect > 0 else 0,
        )
        print(f"[WarmStart] pool size={len(warmstart_pool)} from split={cfg.bank_split}")

    k_list = parse_k_list(cfg.k_list)

    all_summaries = []
    best_rows = []

    for local_i, tgt in targets_df.iterrows():
        global_id = start + local_i
        tdir = os.path.join(cfg.out_dir, f"target_{global_id:06d}")
        if cfg.skip_done and os.path.exists(os.path.join(tdir, "aggregate.done")):
            print(f"[Skip] target {global_id} done")
            continue
        os.makedirs(tdir, exist_ok=True)

        targetE = float(tgt["label1"])
        targetS = float(tgt["label2"])
        seed_this = cfg.seed + global_id if cfg.seed_offset_per_target else cfg.seed

        tgt_log = format_target_row_for_log(tgt)
        print("\n" + "=" * 80)
        print(f"[Target {global_id:06d}] seed={seed_this}")
        print("[TargetRow from test.csv]")
        print(tgt_log)
        print("=" * 80 + "\n")

        with open(os.path.join(tdir, "target_row.txt"), "w", encoding="utf-8") as f:
            f.write(tgt_log + "\n")

        # 1) BO generate candidates (with discrete-only proposal)
        cand_df = bo_search_one_target(
            targetE_org=targetE,
            targetS_org=targetS,
            tgt_row=tgt,
            argsE=argsE, argsS=argsS,
            bankE=bankE, bankS=bankS,
            validE=validE,
            bounds=bounds,
            cfg=cfg,
            warmstart_params=warmstart_pool,
            seed_for_this_target=seed_this,
        )

        cand_csv = os.path.join(tdir, "bo_candidates.csv")
        cand_df.to_csv(cand_csv, index=False)

        # 2) Evaluate (order-invariant)
        summary_df, best_df = evaluate_candidates_vs_target(
            cand_df=cand_df,
            tgt_row=tgt,
            k_list=k_list,
            include_w4_when_missing=bool(cfg.include_w4_when_missing),
            eps=float(cfg.eps),
        )
        summary_csv = os.path.join(tdir, "composition_weight_summary.csv")
        summary_df.to_csv(summary_csv, index=False)

        best_csv = os.path.join(tdir, "best_match_candidate.csv")
        if best_df is None or len(best_df) == 0:
            pd.DataFrame().to_csv(best_csv, index=False)
        else:
            best_df.to_csv(best_csv, index=False)

        sd = summary_df.copy()
        sd.insert(0, "target_id", global_id)
        all_summaries.append(sd)

        if best_df is not None and len(best_df) > 0:
            br = best_df.copy()
            br.insert(0, "target_id", global_id)
            best_rows.append(br)

        with open(os.path.join(tdir, "aggregate.done"), "w", encoding="utf-8") as f:
            f.write("ok\n")

        print(f"[Saved] {cand_csv}")
        print(f"[Saved] {summary_csv}")
        print(f"[Saved] {best_csv}")

    if len(all_summaries) == 0:
        print("[Warn] No targets processed (maybe all skipped).")
        return

    all_sum_df = pd.concat(all_summaries, axis=0, ignore_index=True)

    # Aggregate by K
    agg_rows = []
    for K in sorted(all_sum_df["K"].unique().tolist()):
        sub = all_sum_df[all_sum_df["K"] == K].copy()
        hit_rate = float(sub["CompositionMatch@K"].mean())

        hit_sub = sub[sub["CompositionMatch@K"] == 1]

        def _nanmean(col):
            if col not in hit_sub.columns or len(hit_sub) == 0:
                return np.nan
            return float(np.nanmean(hit_sub[col].values))

        row = {
            "K": int(K),
            "NumTargets": int(len(sub)),
            "HitRate(CompositionMatch@K)": hit_rate,
            "MeanFirstMatchRank(hit_only)": _nanmean("FirstCompositionMatchRank@K"),
            "MeanBestWeightL2(hit_only)": _nanmean("BestWeightL2@K"),
            "MeanBestWeightL1(hit_only)": _nanmean("BestWeightL1@K"),
            "MeanBestWeightMAE(hit_only)": _nanmean("BestWeightMAE@K"),
            "MeanBestWeightRelMAE(hit_only)": _nanmean("BestWeightRelMAE@K"),
        }
        for i in range(1, 5):
            col = f"BestAbsErr_weight{i}"
            row[f"Mean{col}(hit_only)"] = _nanmean(col)
        agg_rows.append(row)

    agg_df = pd.DataFrame(agg_rows).sort_values("K").reset_index(drop=True)
    out_agg = os.path.join(cfg.out_dir, "aggregate_summary_byK.csv")
    agg_df.to_csv(out_agg, index=False)

    if len(best_rows) > 0:
        best_all = pd.concat(best_rows, axis=0, ignore_index=True)
        out_best_all = os.path.join(cfg.out_dir, "best_match_candidates_all.csv")
        best_all.to_csv(out_best_all, index=False)
        print(f"[Saved] {out_best_all}")

    print(f"\n[Saved] {out_agg}")
    print(agg_df.to_string(index=False))


if __name__ == "__main__":
    main()
