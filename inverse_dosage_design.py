# -*- coding: utf-8 -*-
"""
Weight-only BO based on the latest common_pro_train_eval_0106 pipeline.

Design goal:
- Keep latest model/data/eval pipeline from inverse_bo_optuna_common_pro_train_eval_0106.py
- Change search space to weight-only:
    * composition is fixed by target row (default in test_csv mode), or CLI fixed_type/fixed_smiles
    * Optuna only optimizes w1..w4
"""

import os
import math
import argparse
import random
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import optuna

try:
    from optuna.samplers import MOTPESampler
except Exception:
    MOTPESampler = None
from optuna.samplers import TPESampler

from pides.utils.train import set_seed

from inverse_joint_design import (
    decode_type_from_onehot,
    _safe_str,
    format_target_row_for_log,
    load_trained,
    build_bank_from_split,
    intersect_valid_indices,
    predict_batch_chunked,
    evaluate_candidates_vs_target,
    parse_k_list,
    read_test_csv_auto_sep,
    Bank,
)


def _strip(x: str) -> str:
    return (x or "").strip()


def build_type_to_smiles_map(bankE: Bank, validE: Dict[int, List[int]]) -> Dict[int, Dict[str, str]]:
    type_to_smiles: Dict[int, Dict[str, str]] = {s: {} for s in [1, 2, 3, 4]}
    for slot in [1, 2, 3, 4]:
        for iE in validE[slot]:
            it = bankE.items[slot][iE]
            tstr = decode_type_from_onehot(it.type_vec, slot)
            if tstr != "" and tstr not in type_to_smiles[slot]:
                type_to_smiles[slot][tstr] = it.smiles
    return type_to_smiles


def resolve_constraints_for_target(
    cfg,
    tgt_row: Optional[pd.Series],
    bankE: Bank,
    bankS: Bank,
    validE: Dict[int, List[int]],
    type_to_smiles: Dict[int, Dict[str, str]],
    use_target_composition: bool,
) -> Tuple[Dict[int, bool], Dict[int, Optional[int]], int]:
    fixed_smiles_cli = {s: _strip(getattr(cfg, f"fixed_smiles{s}")) for s in [1, 2, 3, 4]}
    fixed_type_cli = {s: _strip(getattr(cfg, f"fixed_type{s}")) for s in [1, 2, 3, 4]}

    fixed_smiles_row = {s: "" for s in [1, 2, 3, 4]}
    fixed_type_row = {s: "" for s in [1, 2, 3, 4]}
    if tgt_row is not None and use_target_composition:
        for s in [1, 2, 3, 4]:
            fixed_smiles_row[s] = _strip(_safe_str(tgt_row.get(f"smiles{s}", "")))
            fixed_type_row[s] = _strip(_safe_str(tgt_row.get(f"type{s}", "")))

    resolved_smiles = {s: "" for s in [1, 2, 3, 4]}
    use_slot = {s: False for s in [1, 2, 3, 4]}

    for slot in [1, 2, 3, 4]:
        sm = fixed_smiles_cli[slot] or fixed_smiles_row[slot]
        tp = fixed_type_cli[slot] or fixed_type_row[slot]

        if sm != "":
            resolved_smiles[slot] = sm
            use_slot[slot] = True
        elif tp != "":
            if tp not in type_to_smiles[slot]:
                raise ValueError(
                    f"fixed_type{slot}='{tp}' not found in slot{slot} intersection. "
                    f"Available: {list(type_to_smiles[slot].keys())[:10]}"
                )
            resolved_smiles[slot] = type_to_smiles[slot][tp]
            use_slot[slot] = True
        else:
            resolved_smiles[slot] = ""
            use_slot[slot] = False

    if (not use_slot[4]) or len(validE[4]) == 0:
        force_has4 = 0
        use_slot[4] = False
    else:
        force_has4 = 1

    fixed_bankE_idx: Dict[int, Optional[int]] = {s: None for s in [1, 2, 3, 4]}
    for slot in [1, 2, 3, 4]:
        if not use_slot[slot]:
            continue
        sm = resolved_smiles[slot]
        if sm == "":
            raise ValueError(f"slot{slot} used but smiles empty.")
        if sm not in bankE.index[slot] or sm not in bankS.index[slot]:
            raise ValueError(f"slot{slot} smiles='{sm}' not found in both banks.")
        iE = bankE.index[slot][sm]
        if iE not in validE[slot]:
            raise ValueError(f"slot{slot} smiles='{sm}' not in E/S intersection.")
        fixed_bankE_idx[slot] = iE

    return use_slot, fixed_bankE_idx, force_has4


def bo_search_one_target_weight_only(
    targetE_org: float,
    targetS_org: float,
    tgt_row: pd.Series,
    argsE,
    argsS,
    bankE: Bank,
    bankS: Bank,
    validE: Dict[int, List[int]],
    bounds: Dict[int, Tuple[float, float]],
    type_to_smiles: Dict[int, Dict[str, str]],
    cfg,
    seed_for_this_target: int,
    use_target_composition: bool,
) -> pd.DataFrame:
    targetE_z = (targetE_org - float(argsE.mean)) / float(argsE.std)
    targetS_z = (targetS_org - float(argsS.mean)) / float(argsS.std)

    use_slot, fixed_bankE_idx, force_has4 = resolve_constraints_for_target(
        cfg=cfg,
        tgt_row=tgt_row,
        bankE=bankE,
        bankS=bankS,
        validE=validE,
        type_to_smiles=type_to_smiles,
        use_target_composition=use_target_composition,
    )

    placeholder_iE = {slot: validE[slot][0] for slot in [1, 2, 3, 4] if len(validE[slot]) > 0}
    i_fixed_or_ph = {}
    for slot in [1, 2, 3, 4]:
        if use_slot.get(slot, False):
            if fixed_bankE_idx[slot] is None:
                raise ValueError(f"slot{slot} used but no fixed index.")
            i_fixed_or_ph[slot] = fixed_bankE_idx[slot]
        else:
            if slot not in placeholder_iE:
                raise RuntimeError(f"No placeholder index for slot{slot}.")
            i_fixed_or_ph[slot] = placeholder_iE[slot]

    if cfg.multi_objective and MOTPESampler is not None:
        sampler = MOTPESampler(seed=seed_for_this_target)
        study = optuna.create_study(directions=["minimize", "minimize"], sampler=sampler)
    else:
        sampler = TPESampler(seed=seed_for_this_target, multivariate=True)
        study = optuna.create_study(direction="minimize", sampler=sampler)

    def propose(trial: optuna.Trial) -> Dict[str, Any]:
        has4 = int(force_has4)

        def suggest_w(name: str, lo: float, hi: float) -> float:
            if cfg.log_weight_sampling:
                lo2 = max(lo, cfg.min_positive)
                hi2 = max(hi, lo2 * (1.0 + 1e-6))
                return trial.suggest_float(name, lo2, hi2, log=True)
            return trial.suggest_float(name, lo, hi)

        w1 = suggest_w("w1", bounds[1][0], bounds[1][1]) if use_slot.get(1, False) else 0.0
        w2 = suggest_w("w2", bounds[2][0], bounds[2][1]) if use_slot.get(2, False) else 0.0
        w3 = suggest_w("w3", bounds[3][0], bounds[3][1]) if use_slot.get(3, False) else 0.0
        w4 = suggest_w("w4", bounds[4][0], bounds[4][1]) if has4 == 1 else 0.0
        return {"has4": has4, "w1": w1, "w2": w2, "w3": w3, "w4": w4}

    records_scored: List[Tuple[float, Dict[str, Any]]] = []
    n_done = 0
    while n_done < cfg.n_trials:
        bsz = min(cfg.batch_eval, cfg.n_trials - n_done)
        trials = []
        params_list = []
        chosenE = []
        weights = []

        for _ in range(bsz):
            tr = study.ask()
            p = propose(tr)
            has4 = int(p["has4"])
            i1 = int(i_fixed_or_ph[1])
            i2 = int(i_fixed_or_ph[2])
            i3 = int(i_fixed_or_ph[3])
            i4 = int(i_fixed_or_ph[4]) if has4 == 1 else placeholder_iE.get(4, i3)
            trials.append(tr)
            params_list.append(p)
            chosenE.append((i1, i2, i3, i4, has4))
            weights.append((float(p["w1"]), float(p["w2"]), float(p["w3"]), float(p["w4"]) if has4 == 1 else 0.0))

        predE_z, predS_z = predict_batch_chunked(
            argsE,
            argsS,
            bankE,
            bankS,
            chosenE,
            weights,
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

            if cfg.multi_objective and MOTPESampler is not None:
                study.tell(tr, (errE, errS))
            else:
                alpha = float(cfg.alpha)
                study.tell(tr, alpha * errE + (1.0 - alpha) * errS)

            predE_org = e_z * float(argsE.std) + float(argsE.mean)
            predS_org = s_z * float(argsS.std) + float(argsS.mean)

            it1 = bankE.items[1][i1]
            it2 = bankE.items[2][i2]
            it3 = bankE.items[3][i3]
            it4 = bankE.items[4][i4] if (has4 == 1 and len(bankE.items[4]) > 0) else None

            def pack_slot(slot: int, it, w: float, used: bool) -> Tuple[str, str, float]:
                if not used:
                    return "", "", 0.0
                if slot == 4 and has4 == 0:
                    return "", "", 0.0
                return it.smiles, decode_type_from_onehot(it.type_vec, slot), float(w)

            s1, t1, w1 = pack_slot(1, it1, float(p["w1"]), use_slot.get(1, False))
            s2, t2, w2 = pack_slot(2, it2, float(p["w2"]), use_slot.get(2, False))
            s3, t3, w3 = pack_slot(3, it3, float(p["w3"]), use_slot.get(3, False))
            if it4 is not None:
                s4, t4, w4 = pack_slot(4, it4, float(p["w4"]), use_slot.get(4, False))
            else:
                s4, t4, w4 = "", "", 0.0

            record = {
                "smiles1": s1, "type1": t1, "weight1": w1,
                "smiles2": s2, "type2": t2, "weight2": w2,
                "smiles3": s3, "type3": t3, "weight3": w3,
                "smiles4": s4, "type4": t4, "weight4": w4,
                "label1": float(predE_org), "label2": float(predS_org),
            }
            records_scored.append((dist_z, record))

        n_done += bsz
        if n_done % max(cfg.batch_eval * 5, 1) == 0:
            print(f"[Progress] {n_done}/{cfg.n_trials} trials finished")

    records_scored.sort(key=lambda x: x[0])
    export_n = int(cfg.export_topk) if cfg.export_topk > 0 else len(records_scored)
    export_n = min(export_n, len(records_scored))
    records_top = [r for _, r in records_scored[:export_n]]
    return pd.DataFrame(
        records_top,
        columns=[
            "smiles1", "type1", "weight1",
            "smiles2", "type2", "weight2",
            "smiles3", "type3", "weight3",
            "smiles4", "type4", "weight4",
            "label1", "label2",
        ],
    )


def build_argparse():
    p = argparse.ArgumentParser()
    p.add_argument("--test_csv", required=True, type=str, help="test.csv with target rows (has label1,label2).")
    p.add_argument("--out_dir", default="bo_testset_results_weight_only", type=str)

    p.add_argument("--arch_E", required=True, type=str)
    p.add_argument("--dataset_E", required=True, type=str)
    p.add_argument("--ckpt_E", required=True, type=str)
    p.add_argument("--dict_path_E", default="./pides/weights/mol_dict.txt", type=str)

    p.add_argument("--arch_S", required=True, type=str)
    p.add_argument("--dataset_S", required=True, type=str)
    p.add_argument("--ckpt_S", required=True, type=str)
    p.add_argument("--dict_path_S", default="./pides/weights/mol_dict.txt", type=str)

    p.add_argument("--device", default="cuda:0", type=str)
    p.add_argument("--seed", default=1, type=int)
    p.add_argument("--seed_offset_per_target", action="store_true")

    p.add_argument("--bank_split", default="train", choices=["train", "valid", "test"])
    p.add_argument("--bank_max_batches", default=0, type=int)
    p.add_argument("--q_low", default=0.01, type=float)
    p.add_argument("--q_high", default=0.99, type=float)

    p.add_argument("--n_trials", default=1000, type=int)
    p.add_argument("--batch_eval", default=32, type=int)
    p.add_argument("--export_topk", default=10000, type=int)
    p.add_argument("--multi_objective", action="store_true")
    p.add_argument("--alpha", default=0.5, type=float)

    p.add_argument("--log_weight_sampling", action="store_true")
    p.add_argument("--min_positive", default=1e-12, type=float)

    p.add_argument("--pred_bs", default=32, type=int)
    p.add_argument("--pred_amp", action="store_true")

    p.add_argument("--k_list", default="1,5,10,20,50,100,500,1000,5000,10000", type=str)
    p.add_argument("--include_w4_when_missing", action="store_true")
    p.add_argument("--eps", default=1e-12, type=float)

    p.add_argument("--start_idx", default=0, type=int)
    p.add_argument("--max_targets", default=0, type=int)
    p.add_argument("--skip_done", action="store_true")

    p.add_argument("--use_target_composition", action="store_true",
                   help="Use each target row's smiles/type as fixed constraints.")
    p.add_argument("--fixed_smiles1", default="", type=str)
    p.add_argument("--fixed_smiles2", default="", type=str)
    p.add_argument("--fixed_smiles3", default="", type=str)
    p.add_argument("--fixed_smiles4", default="", type=str)
    p.add_argument("--fixed_type1", default="", type=str)
    p.add_argument("--fixed_type2", default="", type=str)
    p.add_argument("--fixed_type3", default="", type=str)
    p.add_argument("--fixed_type4", default="", type=str)

    return p.parse_args()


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
        "label1", "label2",
    ]
    miss = [c for c in need_cols if c not in test_df.columns]
    if miss:
        raise ValueError(f"test_csv missing columns: {miss}. Found: {list(test_df.columns)}")

    start = max(0, int(cfg.start_idx))
    end = min(len(test_df), start + int(cfg.max_targets)) if (cfg.max_targets and cfg.max_targets > 0) else len(test_df)
    targets_df = test_df.iloc[start:end].reset_index(drop=True)
    print(f"[Targets] loaded {len(test_df)} rows, running subset [{start}:{end}) => {len(targets_df)} targets")

    argsE = argparse.Namespace(
        arch_type=cfg.arch_E, dataset=cfg.dataset_E, dict_path=cfg.dict_path_E,
        load_ckpt_path=cfg.ckpt_E, device=cfg.device, batch_size=32, num_workers=4,
    )
    argsS = argparse.Namespace(
        arch_type=cfg.arch_S, dataset=cfg.dataset_S, dict_path=cfg.dict_path_S,
        load_ckpt_path=cfg.ckpt_S, device=cfg.device, batch_size=32, num_workers=4,
    )
    argsE = load_trained(argsE)
    argsS = load_trained(argsS)

    max_batches = None if cfg.bank_max_batches <= 0 else int(cfg.bank_max_batches)
    bankE = build_bank_from_split(argsE, split=cfg.bank_split, q_low=cfg.q_low, q_high=cfg.q_high, max_batches=max_batches)
    bankS = build_bank_from_split(argsS, split=cfg.bank_split, q_low=cfg.q_low, q_high=cfg.q_high, max_batches=max_batches)

    validE = intersect_valid_indices(bankE, bankS)
    for slot in [1, 2, 3]:
        if len(validE[slot]) == 0:
            raise RuntimeError(f"No intersection molecules in slot {slot} between E and S banks.")
    if len(validE[4]) == 0:
        print("[Warn] slot4 intersection empty -> slot4 will be forced unused.")

    bounds = {}
    for slot in [1, 2, 3, 4]:
        lo = max(bankE.bounds[slot][0], bankS.bounds[slot][0])
        hi = min(bankE.bounds[slot][1], bankS.bounds[slot][1])
        if hi <= lo:
            lo = min(bankE.bounds[slot][0], bankS.bounds[slot][0])
            hi = max(bankE.bounds[slot][1], bankS.bounds[slot][1])
        bounds[slot] = (float(lo), float(hi))
        print(f"[Bounds] slot={slot}: raw_w~[{bounds[slot][0]:.6g}, {bounds[slot][1]:.6g}]")

    type_to_smiles = build_type_to_smiles_map(bankE, validE)
    k_list = parse_k_list(cfg.k_list)

    any_fixed = any(_strip(getattr(cfg, f"fixed_smiles{s}")) or _strip(getattr(cfg, f"fixed_type{s}")) for s in [1, 2, 3, 4])
    use_target_comp = bool(cfg.use_target_composition) or (not any_fixed)
    if use_target_comp:
        print("[Mode] Using target-row composition as constraints (CLI fixed_* overrides).")
    else:
        print("[Mode] Using only CLI fixed constraints.")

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

        cand_df = bo_search_one_target_weight_only(
            targetE_org=targetE,
            targetS_org=targetS,
            tgt_row=tgt,
            argsE=argsE,
            argsS=argsS,
            bankE=bankE,
            bankS=bankS,
            validE=validE,
            bounds=bounds,
            type_to_smiles=type_to_smiles,
            cfg=cfg,
            seed_for_this_target=seed_this,
            use_target_composition=use_target_comp,
        )

        cand_csv = os.path.join(tdir, "bo_candidates.csv")
        cand_df.to_csv(cand_csv, index=False)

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
