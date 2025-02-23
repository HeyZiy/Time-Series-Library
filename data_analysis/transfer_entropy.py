import numpy as np
import pandas as pd

def transfer_entropy(source, target, k=1, l=1, bins=10):
    """
    计算因果传递熵
    :param source: 源时间序列
    :param target: 目标时间序列
    :param k: 源时间序列的延迟步数
    :param l: 目标时间序列的延迟步数
    :param bins: 用于离散化数据的箱子数
    :return: 因果传递熵值
    """
    n = len(source)
    assert len(target) == n, "源和目标时间序列长度必须相同"

    # 构建延迟向量
    source_lagged = np.array([source[i-k:i] for i in range(k, n)])
    target_lagged = np.array([target[i-l:i] for i in range(l, n)])
    target_future = target[l:]

    # 离散化数据
    source_lagged_hist, _ = np.histogramdd(source_lagged, bins=bins, density=True)
    target_lagged_hist, _ = np.histogramdd(target_lagged, bins=bins, density=True)
    target_future_hist, _ = np.histogramdd(target_future[:, None], bins=bins, density=True)

    # 计算联合概率分布
    joint_hist, _ = np.histogramdd(np.hstack((source_lagged, target_lagged, target_future[:, None])), bins=bins, density=True)

    # 计算边缘概率分布
    source_prob = source_lagged_hist / source_lagged_hist.sum()
    target_prob = target_lagged_hist / target_lagged_hist.sum()
    future_prob = target_future_hist / target_future_hist.sum()

    # 计算条件概率分布
    cond_prob = joint_hist / (source_prob[:, None, None] * target_prob[None, :, None])
    cond_prob = np.nan_to_num(cond_prob)  # 处理除零的情况

    # 计算条件熵：H(Y_t | X_{t-k})
    # 先计算联合熵 H(Y_t, X_{t-k}) 然后减去 H(X_{t-k}) 和 H(Y_t)
    joint_entropy = np.sum(joint_hist * np.log(joint_hist + 1e-10))  # 加上小值避免log(0)
    source_entropy = np.sum(source_prob * np.log(source_prob + 1e-10))
    target_entropy = np.sum(target_prob * np.log(target_prob + 1e-10))

    # 计算传递熵
    te = joint_entropy - source_entropy - target_entropy

    return te

def permutation_test(source, target, k=1, l=1, bins=10, num_permutations=1000):
    """
    进行传递熵的随机化检验
    :param source: 源时间序列
    :param target: 目标时间序列
    :param k: 源时间序列的延迟步数
    :param l: 目标时间序列的延迟步数
    :param bins: 用于离散化数据的箱子数
    :param num_permutations: 随机化次数
    :return: p值，表示真实传递熵值的显著性
    """
    # 计算真实传递熵
    real_te = transfer_entropy(source, target, k, l, bins)

    # 存储随机化后的传递熵
    permuted_te_values = []

    for _ in range(num_permutations):
        # 随机打乱目标时间序列
        permuted_target = np.random.permutation(target)

        # 计算随机化后的传递熵
        permuted_te = transfer_entropy(source, permuted_target, k, l, bins)
        permuted_te_values.append(permuted_te)

    # 转换为numpy数组，方便计算
    permuted_te_values = np.array(permuted_te_values)

    # 计算p值：看真实传递熵值落在随机化分布的百分位数位置
    p_value = np.sum(permuted_te_values >= real_te) / num_permutations

    return real_te, p_value

flow_data = np.array(pd.read_csv('../dataset/BCIA/BCIA.csv')["OT"])
data = pd.read_csv('../dataset/BCIA/BCIA.csv',index_col=0)
lens = data.shape[0]
print(len,"bins:",int(np.sqrt(lens)))
cols = data.columns
for col in cols:
    print(col)
    ex_data = np.array(data[col])
    real_te, p_value = permutation_test(ex_data, flow_data, k=1, l=1, bins=20, num_permutations=1000)
    print(f"真实传递熵值: {real_te}")
    print(f"p值: {p_value}")
