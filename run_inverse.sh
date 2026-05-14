
python inverse_joint_design.py \
   --test_csv dataset/processed_split/inverse_test.csv \
  --arch_E unimol --dataset_E label_1 --ckpt_E ckpt/label1_ckpt.pt \
  --arch_S unimol --dataset_S label_2 --ckpt_S ckpt/label2_ckpt.pt \
  --n_trials 1000 \
  --export_topk 1000 \
  --seed 1 \
  --device cuda:0 \
  --out_dir results/bo_common_pro_train_eval/


# python inverse_bo_optuna_weight_only.py \
#   --test_csv dataset/case_study/target_1.csv \
#   --arch_E unimol --dataset_E label_1 --ckpt_E ckpt/label_1/label1_ckpt.pt \
#   --arch_S unimol --dataset_S label_2 --ckpt_S ckpt/label_2/label2_ckpt.pt \
#   --n_trials 1000 \
#   --topk 1000 \
#   --seed 1 \
#   --device cuda:0 \
#   --out_dir results/bo_weight_only_casestudy/
