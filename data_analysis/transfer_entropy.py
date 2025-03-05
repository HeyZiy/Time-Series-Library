import numpy as np
import pandas as pd
import random

def moving_average(data, window_size):
    # 创建一个窗口
    window = np.ones(window_size) / window_size
    # 使用卷积计算滑动平均
    return np.convolve(data, window, mode='valid')

# 离散化数据
def discretize(data, bins):
    _, edges = np.histogramdd(data, bins=bins)
    indices = []
    for sample in data:
        indices.append(tuple(
            np.digitize(sample[i], edges[i]) - 1
            for i in range(len(sample))
        ))
    return indices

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

    # 构建历史向量
    min_length = max(k, l) + 1  # 确保足够的长度
    if n < min_length:
        raise ValueError("时间序列长度不足以支持给定的延迟步数")

    # 提取有效样本
    start = max(k, l)
    if k > l :
        source_past = np.array([source[i - k:i] for i in range(k, n)])
        target_past = np.array([target[i - l:i] for i in range(l, n-(k-l))])
    elif k < l:
        source_past = np.array([source[i - k:i] for i in range(k, n-(l-k))])
        target_past = np.array([target[i - l:i] for i in range(l, n)])
    else:
        source_past = np.array([source[i - k:i] for i in range(k, n)])
        target_past = np.array([target[i - l:i] for i in range(l, n)])
    if k-l>1:
        target_future = target[start:-(k-l+1)]
    else:
        target_future = target[start:]


    # 离散化数据

    # 离散化各个部分
    source_past_disc = discretize(source_past, bins)
    target_past_disc = discretize(target_past, bins)
    target_future_disc = discretize(target_future.reshape(-1,1), bins)

    # 统计联合分布和边缘分布
    joint_counts = {}
    yp_xp_counts = {}
    yp_counts = {}
    yf_yp_counts = {}

    for sp, tp, yf in zip(source_past_disc, target_past_disc, target_future_disc):
        # 联合分布：Y_future, Y_past, X_past
        key_joint = (tuple(tp), tuple(sp), tuple(yf))
        joint_counts[key_joint] = joint_counts.get(key_joint, 0) + 1

        # Y_past, X_past 边缘分布
        key_yp_xp = (tuple(tp), tuple(sp))
        yp_xp_counts[key_yp_xp] = yp_xp_counts.get(key_yp_xp, 0) + 1

        # Y_past 边缘分布
        key_yp = tuple(tp)
        yp_counts[key_yp] = yp_counts.get(key_yp, 0) + 1

        # Y_future, Y_past 边缘分布
        key_yf_yp = (tuple(tp), tuple(yf))
        yf_yp_counts[key_yf_yp] = yf_yp_counts.get(key_yf_yp, 0) + 1

    # 计算传递熵
    te = 0.0
    total = len(target_future)

    for key_joint, count in joint_counts.items():
        y_past, x_past, y_future = key_joint
        key_yp_xp = (y_past, x_past)
        key_yp = y_past
        key_yf_yp = (y_past, y_future)

        # 计算概率
        p_joint = count / total

        # 条件概率
        p_cond = (count / yp_xp_counts.get(key_yp_xp, count))  # p(yf|yp,xp)
        p_cond_null = (yf_yp_counts.get(key_yf_yp, 0) / yp_counts.get(key_yp, 1))  # p(yf|yp)

        if p_cond > 0 and p_cond_null > 0:
            te += p_joint * np.log2(p_cond / p_cond_null)

    return te

def permutation_test(source, target, k=1, l=1, bins=10, num_permutations=1000,circle=True):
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
    p = 1
    for _ in range(num_permutations):
        # 随机打乱源时间序列以破坏因果关系
        if circle:
            indices = list(range(len(source)))
            blocks = [indices[i:i+48] for i in range(0, len(indices), 48)]
            # 打乱块顺序
            random.shuffle(blocks)
            # 展平块索引并重排源序列
            shuffled_indices = np.array([idx for block in blocks for idx in block])
            permuted_source = source[shuffled_indices]
        else:
            permuted_source = np.random.permutation(source)
        permuted_te = transfer_entropy(permuted_source, target, k, l, bins)
        if real_te < permuted_te:
            p += 1

    # 计算p值
    p_value = p / (num_permutations + 1)  # 避免零p值

    return real_te, p_value

# 示例使用
flow_data = np.array(pd.read_csv('../dataset/BCIA/BCIA.csv')["OT"])
data = pd.read_csv('../dataset/BCIA/BCIA.csv',index_col=0)
lens = data.shape[0]
print(len,"bins:",int(np.sqrt(lens)))

'''滑动平均'''
flow_data = moving_average(flow_data, 48)



'''不同品类比较'''
cols = data.columns
for col in cols:
    print(col)
    ex_data = np.array(data[col])
    ex_data = moving_average(ex_data, 48)
    real_te, p_value = permutation_test(ex_data, flow_data, k=2, l=2, bins=20, num_permutations=100)
    print(f"传递熵: {real_te}")
    print(f"p值: {p_value}")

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