import numpy as np
import pandas as pd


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


# 示例用法
if __name__ == "__main__":
    # 示例时间序列数据
    ETTh1 = pd.read_csv(r'D:\CodeFile\python\BasicTSF\data\ETT-small\ETTh1.csv')
    # 计算平移值
    print("Shifting Value (δ):", shifting_value(ETTh1["OT"], 10))
