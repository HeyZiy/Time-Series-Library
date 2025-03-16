model_name=VCformer
seq_len=48
for pred_len in 6
do
python -u run.py \
    --is_training 1 \
    --root_path ./dataset/BCIA/ \
    --data_path BCIA.csv \
    --model_id traffic_${seq_len}_${pred_len} \
    --model $model_name \
    --data custom \
    --features MS \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --e_layers 1 \
    --factor 3 \
    --d_model 128 \
    --d_ff 512 \
    --batch_size 128 \
    --dropout 0.1 \
    --des 'Exp' \
    --itr 1
done