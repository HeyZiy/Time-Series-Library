MODEL_NAME=$(basename "$0" .sh)
# 数据集名称
DATASET="casir.csv" ### 实际上在CSAIR中这个参数是无效的
# 预测长度列表（可按需修改）
PRED_LENS=(24)
SEQ_LEN=24

for PRED_LEN in "${PRED_LENS[@]}"
do
  python -u run_ml.py \
    --is_training 1 \
    --root_path "./dataset/CSAIR/" \
    --data_path "${DATASET}" \
    --model_id "csair_${SEQ_LEN}_${PRED_LEN}" \
    --model "${MODEL_NAME}" \
    --data CSAIR_wo_his \
    --features MS --target ZGGG \
    --f_dim 2 \
    --seq_len ${SEQ_LEN} --pred_len ${PRED_LEN} \
    --des "Exp" \
    --batch_size 64 
done
