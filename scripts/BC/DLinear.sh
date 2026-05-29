export CUDA_VISIBLE_DEVICES=0

# DLinear baseline on BC.
# 线性模型 baseline——用来检验"复杂模型有没有真正增益"。

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/BC/ \
  --data_path vol_diff_gap8_wide_clean.csv \
  --model_id BC_DLinear \
  --model DLinear \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 16 \
  --enc_in 41 \
  --dec_in 41 \
  --c_out 41 \
  --des DLinear-M \
  --batch_size 32 \
  --learning_rate 0.001 \
  --train_epochs 10 \
  --patience 3 \
  --inverse \
  --itr 1 --device cpu
