export CUDA_VISIBLE_DEVICES=0

# Naive baselines on BC (30 min sampling => day=48, week=336)
# Run with --is_training 0 (no training needed); uses long_term_forecast pipeline.
# pred_len=8 to match TimeXer.sh in this folder.

# 共用参数
COMMON="--task_name long_term_forecast --is_training 0 \
  --model Naive --data custom \
  --root_path ./dataset/BC/ --data_path vol_diff_gap8_wide_clean.csv \
  --features M \
  --label_len 0 --pred_len 16 \
  --inverse --itr 1 --device cpu"

# 1) Persistence: 复制最后一个时刻
python -u run.py $COMMON \
  --model_id BC_naive_last --naive_strategy last \
  --seq_len 48 --des persistence

# 2) Lookback mean: 历史窗口均值
python -u run.py $COMMON \
  --model_id BC_naive_mean --naive_strategy mean \
  --seq_len 48 --des mean

# 3) Yesterday: 抄昨天同一时刻
python -u run.py $COMMON \
  --model_id BC_naive_yesterday --naive_strategy season \
  --season_len 48 --seq_len 48 --des yesterday

# 4) Last week: 抄上周同一时刻
python -u run.py $COMMON \
  --model_id BC_naive_lastweek --naive_strategy season \
  --season_len 336 --seq_len 336 --des lastweek

# 5) HA: 过去 2 周同一时刻平均（强 baseline；BC 数据共 ~42 天，不够支撑 4 周）
python -u run.py $COMMON \
  --model_id BC_naive_ha2w --naive_strategy season_mean \
  --season_len 336 --season_k 2 --seq_len 672 --des ha_2weeks
