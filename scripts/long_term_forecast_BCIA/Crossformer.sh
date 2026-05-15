# Initialize conda for bash
source D:/App/conda/etc/profile.d/conda.sh
# Activate the virtual environment
conda activate d:/Envs/DeepLearning
### 上面的命令根据你的环境进行修改，确保正确激活你的虚拟环境

model_name=Crossformer

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/BCIA/ --data_path BCIA.csv \
  --model_id BCIA \
  --model $model_name \
  --data custom \
  --features MS \
  --seq_len 48 \
  --pred_len 24 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 22 \
  --dec_in 22 \
  --c_out 22 \
  --des 'Exp' \
  --itr 1 \
  --mask mlp --aux_dim 1 --learning_rate 0.0005 --granger_threshold 0.7 --delay_step 6 \
  --train_epoch 300