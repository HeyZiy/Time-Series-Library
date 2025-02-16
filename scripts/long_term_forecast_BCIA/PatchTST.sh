model_name=PatchTST
pred_lens=(6 12 24 48)

for pred_len in "${pred_lens[@]}"
do
  python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./dataset/BCIA/ \
    --data_path sum_out_30Min_ForLearning.csv \
    --model_id BCIA_48_"$pred_len" \
    --model $model_name \
    --data custom \
    --features S \
    --seq_len 48 \
    --label_len 48 \
    --pred_len "$pred_len" \
    --e_layers 2 \
    --d_layers 1 \
    --factor 3 \
    --enc_in 862 \
    --dec_in 862 \
    --c_out 862 \
    --d_model 512 \
    --d_ff 512 \
    --top_k 5 \
    --des 'Exp' \
    --batch_size 128 \
    --itr 1
done
