# 测试模式（无需训练，直接推理评估）
# 直接复制粘贴到命令行使用，懒得在脚本中处理路径问题
python run.py --task_name aurora --is_training 0 --model_id aurora_test --model Aurora --data custom --root_path "D:/Documents/PythonProject/DatasetBCIA/DataProcessing/Processed/AreaPassenger2023/" --data_path pol_out_2023_30min_2023-3-1_000000_2024-3-2_000000.csv --features S --target sum --seq_len 48 --label_len 48 --pred_len 24 --num_samples 1 