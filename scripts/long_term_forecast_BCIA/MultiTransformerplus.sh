model_name=MultiTransformerplus
dataset=AirportPassenger
#pred_lens=(6 12 24 48)
pred_lens=(6)
for pred_len in "${pred_lens[@]}"
do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/BCIA/ \
    --data_path $dataset.csv \
    --model_id BCIA_48_"$pred_len" \
    --model $model_name \
    --data custom \
    --features S \
    --enc_in 1 \
    --c_out 1 \
    --seq_len 48 \
    --label_len 48 \
    --pred_len "$pred_len" \
    --e_layers 2 \
    --d_layers 1 \
    --d_model 512 \
    --d_ff 512 \
    --patch_len 12\
    --stride 8\
    --des 'Exp' \
    --batch_size 128 \
    --itr 1
done
