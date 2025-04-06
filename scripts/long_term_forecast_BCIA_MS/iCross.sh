# 按照龙的运行设置
model_name=iCross
#pred_lens=(6 12 24 48)
pred_lens=(6)
for pred_len in "${pred_lens[@]}"
do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/BCIA/ \
    --data_path BCIA.csv \
    --model_id BCIA_48_"$pred_len" \
    --model $model_name \
    --data custom \
    --features MS \
    --seq_len 48 \
    --pred_len "$pred_len" \
    --e_layers 2 \
    --stride 8 \
    --patch_len 16 \
    --factor 1 \
    --des 'Exp' \
    --d_model 128 \
    --d_ff 256 \
    --batch_size 128 \
    --learning_rate 0.0001 \
    --itr 1
done
#model_name=iCross
##pred_lens=(6 12 24 48)
#pred_lens=(6)
#for pred_len in "${pred_lens[@]}"
#do
#  python -u run.py \
#    --is_training 1 \
#    --root_path ./dataset/BCIA/ \
#    --data_path BCIA.csv \
#    --model_id BCIA_48_"$pred_len" \
#    --model $model_name \
#    --data custom \
#    --features MS \
#    --seq_len 48 \
#    --pred_len "$pred_len" \
#    --e_layers 2 \
#    --stride 12 \
#    --patch_len 12 \
#    --factor 3 \
#    --des 'Exp' \
#    --d_model 128 \
#    --d_ff 512 \
#    --batch_size 128 \
#    --learning_rate 0.0001 \
#    --itr 1
#done