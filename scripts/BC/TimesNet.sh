export CUDA_VISIBLE_DEVICES=0

# TimesNet on BC. 多周期 2D 卷积，历史强基线。

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/BC/ \
  --data_path vol_diff_gap8_wide_clean.csv \
  --model_id BC_TimesNet \
  --model TimesNet \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 16 \
  --enc_in 41 \
  --dec_in 41 \
  --c_out 41 \
  --e_layers 2 \
  --d_layers 1 \
  --d_model 32 \
  --d_ff 32 \
  --top_k 5 \
  --des TimesNet-M \
  --batch_size 16 \
  --learning_rate 0.0001 \
  --train_epochs 10 \
  --patience 3 \
  --inverse \
  --itr 1 --device cpu
