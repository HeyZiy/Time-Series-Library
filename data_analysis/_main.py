import numpy as np
from statsmodels.tsa.seasonal import STL
import os
import pandas as pd
import json
from statsmodels.tsa.stattools import adfuller
from scipy.stats import skew, kurtosis
def trend_and_season_strength(series, period):
    """
    参考TFB计算趋势强度(Trend_Strength)
    """
    # 使用 STL 进行时间序列分解
    stl = STL(series, period=period, robust=True)
    result = stl.fit()
    # 获取分解后的分量
    trend = result.trend
    seasonal = result.seasonal
    residual = result.resid
    # 计算方差
    var_residual = np.var(residual)
    # 按公式计算趋势强度
    trend_strength = max(0, 1 - var_residual / np.var(series - trend))
    season_strength = max(0, 1 - var_residual / np.var(series - seasonal))
    return trend_strength, season_strength
def shifting_value(x, m_num):
    """
    TFB；计算时间序列的平移值∈ (0, 1)
    """
    # Step 1: z-score 标准化
    z = (x - np.mean(x)) / np.std(x)
    # Step 2: 计算 z_min 和 z_max
    z_min = np.min(z)
    z_max = np.max(z)
    # Step 3: 构造阈值集合 s
    s = [z_min + (i - 1) * (z_max - z_min) / m_num for i in range(1, m_num + 1)]
    # Step 4: 遍历 s，计算每个阈值对应的中位数
    m = []
    for s_i in s:
        k = [j for j, Z_j in enumerate(z) if Z_j > s_i]
        if k:
            m.append(np.median(k))
        else:
            m.append(0)  # 如果没有满足条件的索引，使用 0 占位
    # Step 5: Min-Max 归一化
    m_min = min(m)
    m_max = max(m)
    if m_max - m_min == 0:  # 避免除以 0
        m_normalized = [0 for _ in m]
    else:
        m_normalized = [(M_i - m_min) / (m_max - m_min) for M_i in m]
    return np.median(m_normalized)

# =========================数据集配置================================
NAME = "CSAIR_departure"
DATA_PATH = "D:/Documents/CodeFile/python/Time-Series-Library-main/dataset/CSAIR/select_arrival.csv" 
PERIOD = 48
COLUMN = "OT"
DATASETS = [
    {"name": NAME, "path": DATA_PATH, "col": COLUMN, "period": PERIOD},
    {"name": "Electricity", "path": "../dataset/electricity/electricity.csv", "col": "OT", "period": 24},
    {"name": "ETTh1", "path": "../dataset/ETT-small/ETTh1.csv", "col": "OT", "period": 24},
    {"name": "ETTh2", "path": "../dataset/ETT-small/ETTh2.csv", "col": "OT", "period": 24},
    {"name": "ETTm1", "path": "../dataset/ETT-small/ETTm1.csv", "col": "OT", "period": 96},
    {"name": "ETTm2", "path": "../dataset/ETT-small/ETTm2.csv", "col": "OT", "period": 96},
    {"name": "Exchange", "path": "../dataset/exchange_rate/exchange_rate.csv", "col": "OT", "period": 7},
    {"name": "traffic", "path": "../dataset/traffic/traffic.csv", "col": "OT", "period": 24},
    {"name": "weather", "path": "../dataset/weather/weather.csv", "col": "OT", "period": 24*6}
]

RESULTS_FILE = 'dataset_results.json'

# 尝试加载已保存的结果
def load_results():
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, 'r') as f:
            try:
                data = json.load(f)
                if isinstance(data, list):
                    return data
                elif isinstance(data, dict):
                    # 兼容旧格式
                    return list(data.values())
            except Exception:
                return []
    elif os.path.exists('results.csv'):
        try:
            df = pd.read_csv('results.csv')
            return df.to_dict(orient='records')
        except Exception:
            return []
    return []

# 保存结果
def save_results(results):
    with open(RESULTS_FILE, 'w') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    # 同步保存为csv
    try:
        df = pd.DataFrame(results)
        df.to_csv('results.csv', index=False)
    except Exception as e:
        print(f"保存csv失败: {e}")

if __name__ == "__main__":
    results = load_results()  # 已有结果，list of dict
    m_num = 10
    # 已有数据集名集合
    existing_names = set([r.get("Dataset") for r in results])

    for dataset in DATASETS:
        # 支持col为str或list
        cols = dataset["col"] if isinstance(dataset["col"], list) else [dataset["col"]]
        df = pd.read_csv(dataset["path"])
        # 平稳性检验（只对Your Data的第一列）
        if dataset["name"] == "Your Data":
            col0 = cols[0]
            result = adfuller(df[col0])
            print("ADF Statistic:", result[0])
            print("p-value:", result[1])
            if len(result) > 4:
                print("Critical Values:", result[4])
            else:
                print("Critical Values: Not available")
            if result[1] < 0.05:
                print("序列是平稳的")
            else:
                print("序列是非平稳的")
        if dataset["name"] not in existing_names:
            period = dataset["period"]
            # 多列分别计算
            shift_list = []
            trend_list = []
            seasonal_list = []
            volatility_list = []
            skewness_list = []
            kurtosis_list = []
            missing_list = []
            for col in cols:
                series = df[col]
                shift_list.append(shifting_value(series, m_num))
                t, s = trend_and_season_strength(series, period)
                trend_list.append(t)
                seasonal_list.append(s)
                volatility_list.append(series.std())
                skewness_list.append(skew(series))
                kurtosis_list.append(kurtosis(series))
                missing_list.append(series.isnull().mean())
            # 取均值
            results.append({
                "Dataset": dataset["name"],
                "Shift": float(np.mean(shift_list)),
                "Trend": float(np.mean(trend_list)),
                "Seasonal": float(np.mean(seasonal_list)),
                "Volatility": float(np.mean(volatility_list)),
                "Skewness": float(np.mean(skewness_list)),
                "Kurtosis": float(np.mean(kurtosis_list)),
                "Missing Value Ratio": float(np.mean(missing_list))
            })
            print(f"已添加新结果: {dataset['name']} (多列均值, 列: {cols})")
        else:
            print(f"已存在结果，跳过: {dataset['name']}")

    # 保存并输出
    save_results(results)
    print("全部结果已保存到 dataset_results.json 和 results.csv")