import torch.nn as nn
import torch
from math import sqrt

import torch.nn.functional as F
from torch.nn.functional import gumbel_softmax
import math
import torch.fft
from einops import rearrange

import numpy as np
from scipy.stats import f


### 自增：格兰杰因果分析掩码
def Granger_causality(x_enc, lag=6, significance_level=0.2, epo=0.0001):
    """
    输入:
        x_enc: 三维数组 (batch_size, seq_len, n_vars)
        lag: 滞后阶数
        significance_level: 显著性水平
    输出:
        granger_results: 二维数组 (batch_size, n_vars - 1)，表示每个批次中其他特征是否是目标特征的格兰杰因
    """
    bs, N, L = x_enc.shape  # batch_size, seq_len, n_vars
    all_result = np.ones((bs, N, N))
    for i in range(N):
        y = x_enc[:,i:i+1,:]
        x = np.concatenate([x_enc[:,:i,:], x_enc[:,i+1:,:]], axis=1)

        # 目标特征是最后一个特征
        # y = x_enc[:, -1:, :]  # (bs, 1, L)
        # x = x_enc[:, :-1, :]  # (bs, N-1, L)

        # 获取滞后数据
        X_lagged = x[:, :, :-lag]  # (bs, N - 1, L - lag)
        Y_lagged = y[:, :, lag:]  # (bs, 1, L - lag)

        # 构建仅包含 y 的滞后项的自变量
        Y_lagged_only = y[:, :, :-lag]  # (bs,1,L - lag)

        # 将数据展平以适应最小二乘法
        Y_lagged_reshaped = np.squeeze(Y_lagged)  # (bs * (L - lag), 1)
        Y_lagged_only_reshaped = np.squeeze(Y_lagged_only)

        Y_temp_tiled = np.tile(Y_lagged_only, (1, N - 1, 1))  # 形状 (bs, N-1, L-lag)

        X_with_all = np.stack([X_lagged, Y_temp_tiled], axis=2).reshape(bs * (N - 1),
                                                                        2 * (L - lag))  # (bs * (N - 1),2 * L - lag)

        # 计算回归系数
        # 包含所有特征的模型
        Y_lagged_temp = np.tile(Y_lagged, (1, N - 1, 1)).reshape(bs * (N - 1), L - lag)
        beta_with_all, _, _, _ = np.linalg.lstsq(X_with_all, Y_lagged_temp, rcond=None)
        # 仅包含 y 滞后项的模型
        beta_without_all, _, _, _ = np.linalg.lstsq(Y_lagged_only_reshaped, Y_lagged_reshaped, rcond=None)
        # 计算预测值

        y_pred_with_all = np.dot(X_with_all, beta_with_all).reshape(bs, N - 1, L - lag)
        y_pred_without_all = np.expand_dims(np.dot(Y_lagged_only_reshaped, beta_without_all), axis=1)

        # 计算残差平方和 (RSS)
        Y_lagged_temp = Y_lagged_temp.reshape(bs, N - 1, L - lag)
        RSS_with_all = np.sum((Y_lagged_temp - y_pred_with_all) ** 2, axis=-1)  # (bs, N - 1)
        RSS_without_all = np.sum((Y_lagged - y_pred_without_all) ** 2, axis=-1)  # (bs,)

        # 计算 F 统计量
        f_statistic = ((RSS_without_all - RSS_with_all) / lag) / (RSS_with_all / (L - 2 * lag - 1))

        # 计算 p 值（使用 F 分布）
        p_value = 1 - f.cdf(f_statistic, lag, L - 2 * lag - 1)

        # # 判断格兰杰因果关系
        granger_results = (p_value < significance_level).astype(int)
        all_result[:, i,:i] = granger_results[:,:i]
        all_result[:,i,i+1:] = granger_results[:,i:]

    return all_result
### 格兰杰因果修改
def create_lagged_matrix(arr, max_lag):
    bs, seq_len = arr.shape
    lagged = []
    for l in range(1, max_lag + 1):
        lagged.append(arr[:, max_lag-l:-l])
    return np.stack(lagged, axis=-1)


def GrangerCausalityTest(x_enc, lag=4, significance_level=0.2, epo=0.0001):
    """
    输入:
        x_enc: 三维数组 (batch_size, n_vars, seq_len)
        lag: 滞后阶数
        significance_level: 显著性水平
    输出:
        granger_results: 二维数组 (batch_size, n_vars - 1)，表示每个批次中其他特征是否是目标特征的格兰杰因
    """
    bs, N, L = x_enc.shape  # batch_size, n_vars, seq_len
    all_result = np.ones((bs, N, N))
    for i in range(N):
        y = x_enc[:,i,:]
        Y_lagged = create_lagged_matrix(y, lag)  # (bs, L-lag, lag)
        for j in range(N):
            if i == j:
                continue  # 跳过自身因果
            x = x_enc[:,j,:]
            # 获取滞后数据
            X_lagged = create_lagged_matrix(x, lag)  # (bs, L-lag, lag)
            Y_now = y[:, lag:]  # (bs, L - lag)

            X_with_all = np.concatenate([X_lagged, Y_lagged], axis=-1) # (bs, L-lag, 2*lag)

            granger_results = np.zeros(bs)
            for b in range(bs):
                # 最小二乘回归
                beta_with_all, _, _, _ = np.linalg.lstsq(X_with_all[b], Y_now[b], rcond=None)
                beta_without_all, _, _, _ = np.linalg.lstsq(Y_lagged[b], Y_now[b], rcond=None)
                y_pred_with_all = X_with_all[b] @ beta_with_all
                y_pred_without_all = Y_lagged[b] @ beta_without_all
                RSS_with_all = np.sum((Y_now[b] - y_pred_with_all) ** 2)
                RSS_without_all = np.sum((Y_now[b] - y_pred_without_all) ** 2)
                # F统计量和p值
                df1 = lag
                df2 = len(Y_now[b]) - 2 * lag - 1
                f_statistic = ((RSS_without_all - RSS_with_all) / df1) / (RSS_with_all / df2)
                p_value = 1 - f.cdf(f_statistic, df1, df2)
                granger_results[b] = (p_value < significance_level)
                # print(i,j,p_value < significance_level)
            all_result[:, i,j] = granger_results

    return all_result


class Mahalanobis_mask(nn.Module):
    def __init__(self, input_size):
        super(Mahalanobis_mask, self).__init__()
        frequency_size = input_size // 2 + 1
        self.A = nn.Parameter(torch.randn(frequency_size, frequency_size), requires_grad=True)

    def calculate_prob_distance(self, X):
        XF = torch.abs(torch.fft.rfft(X, dim=-1))
        X1 = XF.unsqueeze(2)
        X2 = XF.unsqueeze(1)

        # B x C x C x D
        diff = X1 - X2

        temp = torch.einsum("dd,bxcd->bxcd", self.A, diff)

        dist = torch.einsum("bxcd,bxcd->bxc", temp, temp)

        # exp_dist = torch.exp(-dist)
        exp_dist = 1 / (dist + 1e-10)
        # 对角线置零

        identity_matrices = 1 - torch.eye(exp_dist.shape[-1])
        mask = identity_matrices.repeat(exp_dist.shape[0], 1, 1).to(exp_dist.device)
        exp_dist = torch.einsum("bxc,bxc->bxc", exp_dist, mask)
        exp_max, _ = torch.max(exp_dist, dim=-1, keepdim=True)
        exp_max = exp_max.detach()

        # B x C x C
        p = exp_dist / exp_max

        identity_matrices = torch.eye(p.shape[-1])
        p1 = torch.einsum("bxc,bxc->bxc", p, mask)

        diag = identity_matrices.repeat(p.shape[0], 1, 1).to(p.device)
        p = (p1 + diag) * 0.99

        return p

    def bernoulli_gumbel_rsample(self, distribution_matrix):
        b, c, d = distribution_matrix.shape

        flatten_matrix = rearrange(distribution_matrix, 'b c d -> (b c d) 1')
        r_flatten_matrix = 1 - flatten_matrix

        log_flatten_matrix = torch.log(flatten_matrix / r_flatten_matrix)
        log_r_flatten_matrix = torch.log(r_flatten_matrix / flatten_matrix)

        new_matrix = torch.concat([log_flatten_matrix, log_r_flatten_matrix], dim=-1)
        resample_matrix = gumbel_softmax(new_matrix, hard=True)

        resample_matrix = rearrange(resample_matrix[..., 0], '(b c d) -> b c d', b=b, c=c, d=d)
        return resample_matrix

    def forward(self, X):
        p = self.calculate_prob_distance(X)

        # bernoulli中两个通道有关系的概率
        sample = self.bernoulli_gumbel_rsample(p)

        mask = sample.unsqueeze(1)
        cnt = torch.sum(mask, dim=-1)
        return mask
