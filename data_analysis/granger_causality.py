import numpy as np
import pandas as pd
from scipy.stats import f
import random
### 格兰杰因果修改
def create_lagged_matrix(arr, max_lag):
    lagged = []
    for l in range(1, max_lag + 1):
        lagged.append(arr[max_lag-l:-l])
    return np.stack(lagged, axis=-1)

def moving_average(data, window_size):
    # 创建一个窗口
    window = np.ones(window_size) / window_size
    # 使用卷积计算滑动平均
    return np.convolve(data, window, mode='valid')

def GrangerCausalityTest(x,y, lag=4, significance_level=0.2, epo=0.0001):
    """
    输入:
        x_enc: 三维数组 (batch_size, n_vars, seq_len)
        lag: 滞后阶数
        significance_level: 显著性水平
    输出:
        granger_results: 二维数组 (batch_size, n_vars - 1)，表示每个批次中其他特征是否是目标特征的格兰杰因
    """
    Y_lagged = create_lagged_matrix(y, lag)  # (L-lag, lag)
    # 获取滞后数据
    X_lagged = create_lagged_matrix(x, lag)  # (L-lag, lag)
    Y_now = y[lag:]  # (bs, L - lag)

    X_with_all = np.concatenate([X_lagged, Y_lagged], axis=-1) # (L-lag, 2*lag)


    # 最小二乘回归
    beta_with_all, _, _, _ = np.linalg.lstsq(X_with_all, Y_now, rcond=None)
    beta_without_all, _, _, _ = np.linalg.lstsq(Y_lagged, Y_now, rcond=None)
    y_pred_with_all = X_with_all @ beta_with_all
    y_pred_without_all = Y_lagged @ beta_without_all
    RSS_with_all = np.sum((Y_now - y_pred_with_all) ** 2)
    RSS_without_all = np.sum((Y_now - y_pred_without_all) ** 2)
    # F统计量和p值
    df1 = lag
    df2 = len(Y_now) - 2 * lag - 1
    f_statistic = ((RSS_without_all - RSS_with_all) / df1) / (RSS_with_all / df2)
    p_value = 1 - f.cdf(f_statistic, df1, df2)
    granger_results = (p_value < significance_level)

    return granger_results


# 示例使用
flow_data = np.array(pd.read_csv('../dataset/BCIA/BCIA.csv')["OT"])
data = pd.read_csv('../dataset/BCIA/BCIA.csv',index_col=0)
lens = data.shape[0]
print(len,"bins:",int(np.sqrt(lens)))

'''滑动平均'''
# flow_data = moving_average(flow_data, 48)



'''不同品类比较'''
cols = data.columns
for col in cols:
    print(col)
    ex_data = np.array(data[col])
    # ex_data = moving_average(ex_data, 48)
    granger_results = GrangerCausalityTest(ex_data, flow_data)
    print(f"传递熵: {granger_results}")

'''延迟推测'''
ks = [1,2,3,4,5,6,7]
# for k in ks:
#     real_te, p_value = permutation_test(flow_data, flow_data, k=k, l=1, bins=10, num_permutations=100)
#     print(f"延迟k={k}: 传递熵={real_te:.4f}, p值={p_value:.4f}")


# '''不同品类延迟推测'''
# cols = data.columns
# for col in cols:
#     print(col)
#     ex_data = np.array(data[col])
#     for k in ks:
#         real_te, p_value = permutation_test(ex_data, flow_data, k=k, l=4, bins=10, num_permutations=100)
#         print(f"延迟k={k}: 传递熵={real_te:.4f}, p值={p_value:.4f}")