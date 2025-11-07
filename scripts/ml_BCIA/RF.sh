# 设置工作目录为根目录
cd "$(dirname "$0")"/../.. || exit
# 读取文件名作为模型名
model_name=$(basename "$0" .sh)
dataset=pol_in_2024_h
#pred_lens=(6 12 24 48)
pred_lens=(24)
for pred_len in "${pred_lens[@]}"
do
  python -u run_ml.py \
    --is_training 1 \
    --root_path ./dataset/BCIA/ \
    --data_path $dataset.csv \
    --model_id BCIA2024_48_"$pred_len" \
    --model $model_name \
    --data custom \
    --features S --target sum \
    --f_dim 2 \
    --seq_len ${SEQ_LEN} --pred_len ${PRED_LEN} \
    --des "Exp" \
    --batch_size 64 
done
