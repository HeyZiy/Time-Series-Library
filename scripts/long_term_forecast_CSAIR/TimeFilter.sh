MODEL_NAME=$(basename "$0" .sh)
# 数据集名称
DATASET="select_depart.csv,select_arrival.csv"
# 预测长度列表（可按需修改）
PRED_LENS=(24)

for PRED_LEN in "${PRED_LENS[@]}"
do
  python -u run_TimeFilter.py \
    --is_training 0 \
    --root_path "./dataset/CSAIR/" \
    --data_path "${DATASET}" \
    --model_id "csair_48_${PRED_LEN}" \
    --model "${MODEL_NAME}" \
    --data CSAIR \
    --features M \
    --seq_len 48 \
    --enc_in 116 \
    --c_out 116 \
    --pred_len "${PRED_LEN}" \
    --e_layers 2 \
    --d_model 512 \
    --d_ff 512 \
    --patch_len 12 \
    --stride 4 \
    --des "Exp" \
    --batch_size 64 \
    --itr 1 --learning_rate 0.001
done