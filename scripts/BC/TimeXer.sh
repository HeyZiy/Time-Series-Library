export CUDA_VISIBLE_DEVICES=0

model_name=PatchTST
des='PatchTST-MS'

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/BC/ \
  --data_path vol_diff_gap8_wide.csv \
  --model_id test \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --pred_len 8 \
  --e_layers 1 \
  --d_layers 1 \
  --factor 3 \
  --d_model 512 \
  --des $des \
  --batch_size 128 \
  --itr 1 --device cpu

