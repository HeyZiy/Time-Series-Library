"""尝试复现Accuracy law for the future of deep time series forecasting"""
import numpy as np
import pandas as pd
from numpy.fft import fft
def window_pattern_complexity(x: np.ndarray,
                              P: int = 96,
                              F: int = 96) -> float:
    """
    计算论文《Accuracy Law》3.2 节的 window-wise pattern complexity
    参数
    ----
    x : 1-D array-like
        单变量时间序列
    P : int
        输入窗口长度（look-back），默认 96
    F : int
        预测窗口长度（forecast），默认 96
    返回
    ----
    complexity : float
        复杂度指标，越大越难预测
    """
    x = np.asarray(x, dtype=float)
    L = P + F
    N = len(x) - L + 1
    if N <= 1:
        return 0.0

    # 1. 滑窗切分
    windows = np.lib.stride_tricks.sliding_window_view(x, L)   # shape (N, L)

    # 2. 每窗做 FFT，取幅度谱
    amps = np.abs(fft(windows, axis=1))  # shape (N, L)

    # 3. 计算协方差矩阵的迹（trace）
    mean_amp = amps.mean(axis=0, keepdims=True)
    diff = amps - mean_amp  # shape (N, L)

    # 计算每个窗口的L2范数平方，然后求平均
    complexities = np.sum(diff**2, axis=1)
    import matplotlib.pyplot as plt
    plt.hist(complexities, bins=30)
    plt.xlabel("Window-wise Pattern Complexity")
    plt.ylabel("Count")
    plt.title("Predictability Distribution of All Series")
    plt.show()
    complexity = complexities.mean()
    return complexity

def Accuracy_Law(complexity: float, alpha):
    return np.exp(complexity * alpha) - 1

if __name__ == '__main__':
    dataset ={"BCIA": "../dataset/BCIA/BCIA.csv",}
    P = 48
    F = 24
    for k, v in dataset.items():
        data_v = pd.read_csv(v)["OT"].to_numpy()
        print(k)
        complexity = window_pattern_complexity(data_v, P=P, F=F)
        mse_law = Accuracy_Law(complexity, alpha=0.005)
        print(f"dataset:{dataset}, complexity:{complexity}, mse from accurcy law:{mse_law}")
