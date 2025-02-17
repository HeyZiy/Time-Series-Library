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

# 数据集配置（除了第一个其他是标准测试集）
DATASETS = [
    {"name": "Your Data", "path": "../dataset/BCIA/sum_out_30Min_ForLearning.csv", "col": "OT", "period": 48},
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
            return json.load(f)
    return {}

# 保存结果
def save_results(results):
    with open(RESULTS_FILE, 'w') as f:
        json.dump(results, f)

if __name__ == "__main__":
    results = load_results()  # 加载之前的结果
    m_num = 10  # 与示例保持一致

    for dataset in DATASETS:
        if dataset["name"] == "Your Data":
            df = pd.read_csv(dataset["path"])
            # 平稳性检验
            result = adfuller(df[dataset["col"]])
            print("ADF Statistic:", result[0])
            print("p-value:", result[1])
            print("Critical Values:", result[4])
            if result[1] < 0.05:
                print("序列是平稳的")
            else:
                print("序列是非平稳的")
        else:
            # 检查该数据集是否已经处理过
            if dataset["name"] not in results:
                try:
                    df = pd.read_csv(dataset["path"])
                    series = df[dataset["col"]]
                    period = dataset["period"]
                    delta = shifting_value(series, m_num)
                    Ts, Ss = trend_and_season_strength(series, period)
                    # 新增特征
                    # total_change = df[dataset["col"]].max() - df[dataset["col"]].min()
                    # trend_slope = calculate_trend_strength(df[dataset["col"]])
                    volatility = df[dataset["col"]].std()
                    skewness = skew(df[dataset["col"]])
                    kurtosis_value = kurtosis(df[dataset["col"]])
                    missing_value_ratio = df[dataset["col"]].isnull().mean()
                    results.append({
                        "Dataset": dataset["name"],
                        "Shift": delta,
                        "Trend": Ts,
                        "Seasonal": Ss,
                        # "Total Change": total_change,
                        # "Trend Slope": trend_slope,
                        "Volatility": volatility,
                        "Skewness": skewness,
                        "Kurtosis": kurtosis_value,
                        "Missing Value Ratio": missing_value_ratio
                    })
                except Exception as e:
                    print(f"Error processing {dataset['name']}: {str(e)}")
                    results[dataset["name"]] = {"Shift": "Error"}
            else:
                print(f"Using saved results for {dataset['name']}")

    # 保存结果
    save_results(results)

    # 打印对比结果
    print("\nShifting Value Comparison:")
    print(pd.DataFrame(results).T)  # 结果字典转换为DataFrame并转置，便于查看
