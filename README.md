# PIDES

Hydrogel-based electronic skin is transforming human–machine interaction, health monitoring, and soft robotics, yet its practical deployment remains constrained by the intrinsic coupling between mechanical compliance and ionic conductivity. Here, we propose PIDES, a Property-guided Inverse Design framework for Electronic Skins. We first construct a hydrogel formulation dataset containing Young’s modulus and ionic conductivity through wet laboratory experiments. We integrate pretrained three-dimensional molecular representations with dosage to learn the joint effects of component structures, spatial conformations, and dosage ratios on these two properties. Subsequently, we uses the trained property prediction models as surrogates and design property‑matched candidate formulations in the mixed discrete–continuous formulation space through hierarchical Bayesian optimization. Finally, we use PIDES to design an electronic skin and demonstrate its multifunctional applications in motion sensing.

<p align="center">
  <img src="assets/pides.png" alt="PIDES framework" width="900"/>
</p>

## News 🚩

🌐 May 2026: The PIDES platform ([www.tj-gel.com](https://www.tj-gel.com)) officially went live, enabling no-code online access to our hydrogel design tools.

🚀 April 2025: We released PIDES, a tool for for property-aware hydrogel inverse design.


## 1. Environment Setup

Conda with Python 3.9 is recommended:

```bash
conda create -n pides python=3.9 -y
conda activate pides
```

Install PyTorch (example for CUDA 12.8):

```bash
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
```

Install the remaining dependencies:

```bash
pip install numpy pandas scipy scikit-learn tqdm optuna subword_nmt flask
conda install -c conda-forge rdkit -y
```

## 2. Project Structure

```text
PIDES/
├── dataset/processed_split/         # train/valid/test pkl files
├── pides/weights/                   # pretrained dictionary and UniMol weight
├── ckpt/                            # training outputs and existing checkpoints
├── train_property.py                # forward property predictor training
├── eval_property.py                 # forward property predictor evaluation
├── inverse_joint_design.py          # joint structure + dosage inverse design
├── inverse_dosage_design.py         # fixed composition, dosage-only optimization
└── run_inverse.sh                   # inverse-design run example (legacy script)
```

## 3. Data

### 3.1 Forward Training/Evaluation Data

By default, the code reads data from `dataset/processed_split/`:

- `train.pkl`
- `valid.pkl`
- `test.pkl`

Target fields:

- `label_1`
- `label_2`

### 3.2 Inverse Design Target File (`--test_csv`)

Both `inverse_joint_design.py` and `inverse_dosage_design.py` require an input CSV (or TSV) containing at least the following columns:

`smiles1,type1,weight1,smiles2,type2,weight2,smiles3,type3,weight3,smiles4,type4,weight4,label1,label2`

## 4. Forward Property Prediction

### 4.1 Training

Example for `label_1`:

```bash
python train_property.py \
  --dataset label_1 \
  --arch_type unimol \
  --device cuda:0 \
  --seed 0 \
  --save_dir ./ckpt
```

Example for `label_2`:

```bash
python train_property.py \
  --dataset label_2 \
  --arch_type unimol \
  --device cuda:0 \
  --seed 0 \
  --save_dir ./ckpt
```

Training outputs are saved to:

`ckpt/<dataset>/<arch_type>/<seed>/`

This folder includes `best_model.pt`, `last_model.pt`, and logs.

### 4.2 Evaluation

```bash
python eval_property.py \
  --dataset label_1 \
  --arch_type unimol \
  --device cuda:0 \
  --seed 0 \
  --load_ckpt_dir ./ckpt
```

Evaluation prints R2 / MAE / RMSE and saves prediction results as `test.csv` in the corresponding checkpoint directory.

## 5. Inverse Design

Inverse design depends on two forward models:

- E model (`--dataset_E` / `--ckpt_E`)
- S model (`--dataset_S` / `--ckpt_S`)

### 5.1 Joint Inverse Design (Structure + Dosage)

```bash
python inverse_joint_design.py \
  --test_csv dataset/processed_split/inverse_test.csv \
  --arch_E unimol --dataset_E label_1 --ckpt_E ckpt/label_1/label1_ckpt.pt \
  --arch_S unimol --dataset_S label_2 --ckpt_S ckpt/label_2/label2_ckpt.pt \
  --n_trials 1000 \
  --export_topk 1000 \
  --seed 1 \
  --device cuda:0 \
  --out_dir results/bo_joint
```

### 5.2 Fixed Composition, Dosage-Only Optimization

By default, the script uses each target row's composition first (can be overridden by `fixed_*` arguments):

```bash
python inverse_dosage_design.py \
  --test_csv dataset/processed_split/inverse_test.csv \
  --arch_E unimol --dataset_E label_1 --ckpt_E ckpt/label_1/label1_ckpt.pt \
  --arch_S unimol --dataset_S label_2 --ckpt_S ckpt/label_2/label2_ckpt.pt \
  --n_trials 1000 \
  --export_topk 1000 \
  --seed 1 \
  --device cuda:0 \
  --out_dir results/bo_weight_only
```

### 5.3 Inverse Design Outputs

For each target, the following files are generated under `out_dir/target_xxxxxx/`:

- `bo_candidates.csv`
- `composition_weight_summary.csv`
- `best_match_candidate.csv`
- `target_row.txt`

Summary files under `out_dir/`:

- `aggregate_summary_byK.csv`
- `best_match_candidates_all.csv` (if matches exist)

## 6. Frequently Used Arguments

- `--n_trials`: number of BO trials per target
- `--batch_eval`: batch size for candidate evaluation (decrease if GPU memory is limited)
- `--pred_bs`: inference batch size for forward models (decrease if GPU memory is limited)
- `--start_idx` / `--max_targets`: run only a subset of targets
- `--skip_done`: skip finished targets
- `--seed_offset_per_target`: use different random seeds across targets

---