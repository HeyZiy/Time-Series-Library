#model_name=Crossformer
#dataset=BCIA
#pred_lens=(6)
#for pred_len in "${pred_lens[@]}"
#do
#  python -u run.py \
#    --is_training 1 \
#    --root_path ./dataset/BCIA/ \
#    --data_path $dataset.csv \
#    --model_id BCIA_48_"$pred_len" \
#    --model $model_name \
#    --data custom \
#    --features MS \
#    --seq_len 48 \
#    --pred_len 6 \
#    --enc_in 9 \
#    --e_layers 2 \
#    --factor 3 \
#    --des 'Exp' \
#    --d_model 128 \
#    --d_ff 512 \
#    --batch_size 128 \
#    --itr 1
#done

model_name=Crossformer
dataset=AirportPassenger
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
    --features MS \
    --seq_len 48 \
    --pred_len 6 \
    --enc_in 4 \
    --e_layers 2 \
    --factor 3 \
    --des 'Exp' \
    --d_model 128 \
    --d_ff 512 \
    --batch_size 128 \
    --itr 1
done