# 模型名称
MODEL_NAME="STPGNN"
# 数据集名称
DATASET="select_depart.csv,select_arrival.csv"
# 预测长度列表（可按需修改）
PRED_LENS=(24)

for PRED_LEN in "${PRED_LENS[@]}"
do
    python -u run.py \
        --task_name "st" \
        --is_training 1 \
        --root_path "./dataset/CSAIR/" \
        --data_path "${DATASET}" \
        --model_id "csair_48_${PRED_LEN}" \
        --model "${MODEL_NAME}" \
        --data CSAIR \
        --features M \
        --seq_len 48 \
        --label_len 0 \
        --enc_in 2 \
        --c_out 2 \
        --pred_len "${PRED_LEN}" \
        --e_layers 2 \
        --d_layers 1 \
        --d_model 512 \
        --d_ff 512 \
        --patch_len 12 \
        --stride 4 \
        --des "Exp" \
        --batch_size 64 \
        --itr 1 --learning_rate 0.001
done
