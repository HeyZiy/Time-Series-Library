export CUDA_VISIBLE_DEVICES=0

# Aurora 零样本预测：seq_len/pred_len/inference_token_len 可独立调；
# inference_token_len 推荐设为数据的主周期长度（默认 48）。
# 单变量（features S）：选 --target 中的一列；多变量（features M）：自动 channel-independent 推理。

# --- 单变量示例 ---
# python -u run.py \
#   --task_name aurora \
#   --is_training 0 \
#   --model_id BC_aurora_uni \
#   --model Aurora \
#   --data custom \
#   --root_path ./dataset/BC/ \
#   --data_path vol_diff_gap8_wide_clean.csv \
#   --features S \
#   --target '010F008->351F001' \
#   --seq_len 96 \
#   --label_len 48 \
#   --pred_len 24 \
#   --num_samples 100 \
#   --inference_token_len 48 \
#   --inverse \
#   --itr 1

# --- 多变量示例（channel-independent，全部 70 列一起评估） ---
python -u run.py \
  --task_name aurora \
  --is_training 0 \
  --model_id BC_aurora_multi \
  --model Aurora \
  --data custom \
  --root_path ./dataset/BC/ \
  --data_path vol_diff_gap8_wide_clean.csv \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 16 \
  --num_samples 16 \
  --inference_token_len 48 \
  --inverse \
  --itr 1
