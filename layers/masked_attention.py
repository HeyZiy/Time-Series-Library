import torch
import torch.fft
import numpy as np
import torch.nn as nn
from scipy.stats import f


def create_lagged_matrix_torch(data, lag):
    bs, seq_len = data.shape
    lagged_data = torch.stack([data[:, i:seq_len - lag + i] for i in range(lag)], dim=-1)
    return lagged_data  # (bs, seq_len - lag, lag)

def GrangerCausalityTestBatchTorch(target, source, lag=4, significance_level=0.2):
    """
    target: (batch, n_target_vars, seq_len)
    source: (batch, n_source_vars, seq_len)
    return: (batch, n_source_vars, n_target_vars) — float tensor
    """
    bs, N_s, L = source.shape
    N_t = target.shape[1]

    # 初始化输出
    all_result = torch.zeros((bs, N_s, N_t), device=target.device)

    # 为所有 source 构建 lag 矩阵和当前值
    Y_lagged_all = [create_lagged_matrix_torch(source[:, i, :], lag) for i in range(N_s)]  # 每项是 (bs, L-lag, lag)
    Y_now_all = [source[:, i, lag:] for i in range(N_s)]  # (bs, L-lag)

    for j in range(N_t):
        x = target[:, j, :]  # (bs, L)
        X_lagged = create_lagged_matrix_torch(x, lag)  # (bs, L-lag, lag)
        for i in range(N_s):
            Y_lagged = Y_lagged_all[i]  # (bs, L-lag, lag)
            Y_now = Y_now_all[i]        # (bs, L-lag)
            # 构建组合输入: (bs, L-lag, 2*lag)
            X_with_all = torch.cat([X_lagged, Y_lagged], dim=-1)
            # 使用 batched lstsq（最小二乘解）
            beta_all = torch.bmm(torch.linalg.pinv(X_with_all), Y_now.unsqueeze(-1))
            beta_y = torch.bmm(torch.linalg.pinv(Y_lagged), Y_now.unsqueeze(-1))
            # 预测值
            pred_all = torch.bmm(X_with_all, beta_all).squeeze(-1)  # (bs, L-lag)
            pred_y = torch.bmm(Y_lagged, beta_y).squeeze(-1)        # (bs, L-lag)
            RSS_all = torch.sum((Y_now - pred_all) ** 2, dim=1)  # (bs,)
            RSS_y = torch.sum((Y_now - pred_y) ** 2, dim=1)      # (bs,)
            df1 = lag
            df2 = Y_now.shape[1] - 2 * lag - 1
            valid_mask = (RSS_all > 1e-8) & (df2 > 0)
            # 计算 f 统计量
            f_stat = torch.zeros(bs, device=target.device)
            f_stat[valid_mask] = ((RSS_y[valid_mask] - RSS_all[valid_mask]) / df1) / (RSS_all[valid_mask] / df2)
            # p-value 用 torch.distributions 中的 F 分布计算
            p_value = 1 - torch.tensor(f.cdf(f_stat.detach().cpu().numpy(), df1, df2), device=target.device)
            all_result[:, i, j] = (p_value < significance_level).float()
    return all_result




def create_lagged_matrix(arr, max_lag):
    lagged = []
    for l in range(1, max_lag + 1):
        lagged.append(arr[max_lag-l:-l])
    return np.stack(lagged, axis=-1)



def GrangerCausalityTestBatch(target, source, lag=4, significance_level=0.2, epo=0.0001):
    """
    输入:
        x_enc: 三维数组 (batch_size, n_vars, seq_len)
        lag: 滞后阶数
        significance_level: 显著性水平
    输出:
        granger_results: 二维数组 (batch_size, n_vars - 1)，表示每个批次中其他特征是否是目标特征的格兰杰因
    """
    bs, N_s, L = source.shape  # batch_size, n_vars, seq_len
    N_t = target.shape[1]
    all_result = np.ones((bs, N_s, N_t))
    for i in range(N_s):
        y = source[:,i,:]
        Y_lagged = create_lagged_matrix(y, lag)  # (bs, L-lag, lag)
        for j in range(N_t):
            if i == j:
                continue  # 跳过自身因果
            x = target[:,j,:]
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



def GrangerCausalityTest(target, source, lag=4, significance_level=0.2, epo=0.0001):
    N_s, L = source.shape  #  n_vars, seq_len
    N_t = target.shape[0]
    all_result = np.ones((N_s, N_t))
    for i in range(N_s):
        x = source[i,:]
        X_lagged = create_lagged_matrix(x, lag)  # (L-lag, lag)
        for j in range(N_t):
            y = target[j,:]
            # 获取滞后数据
            Y_lagged = create_lagged_matrix(y, lag)  # ( L-lag, lag)
            Y_now = y[lag:]  # (L - lag)

            X_with_all = np.concatenate([X_lagged, Y_lagged], axis=-1) # ( L-lag, 2*lag)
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
            # print(i,j,p_value < significance_level)
            all_result[i,j] = granger_results

    return all_result



class GrangerLayer(nn.Module):
    def __init__(self, config, num_vars, target_indices):
        super(GrangerLayer, self).__init__()
        self.target_indices = target_indices
        self.num_targets = len(target_indices)
        self.source_indices = [x for x in range(num_vars - self.num_targets)]
        self.num_vars = num_vars
        self.threshold = 0.4

    def forward(self, x):
        b, L, ts_d = x.shape
        # 提取目标变量和源变量
        target_vars = x[:, :, self.target_indices]  # (b, L, num_targets)
        source_vars = x[:, :, self.source_indices]  # (b, L, num_vars - num_targets)

        # 计算皮尔逊相关系数矩阵
        granger_matrix = GrangerCausalityTestBatchTorch(target_vars.permute(0,2,1), source_vars.permute(0,2,1))

        # 生成因果掩码（仅保留因->果连接）
        channel_mask = granger_matrix.unsqueeze(1)  # 添加时间维度
        loss = 0

        return channel_mask, loss


def activation_helper(activation, dim=None):
    if activation == 'sigmoid':
        act = nn.Sigmoid()
    elif activation == 'tanh':
        act = nn.Tanh()
    elif activation == 'relu':
        act = nn.ReLU()
    elif activation == 'leakyrelu':
        act = nn.LeakyReLU()
    elif activation is None:
        def act(x):
            return x
    else:
        raise ValueError('unsupported activation: %s' % activation)
    return act



class MLP(nn.Module):
    def __init__(self, var_nums, lag, hidden, activation):
        super(MLP, self).__init__()
        self.activation = activation_helper(activation)
        # Set up network.
        layer = nn.Conv1d(var_nums, hidden[0], lag)
        modules = [layer]

        for d_in, d_out in zip(hidden, hidden[1:] + [1]):
            layer = nn.Conv1d(d_in, d_out, 1)
            modules.append(layer)

        # Register parameters.
        self.layers = nn.ModuleList(modules)

    def forward(self, X):
        X = X.transpose(2, 1)
        for i, fc in enumerate(self.layers):
            if i != 0:
                X = self.activation(X)
            X = fc(X)
        return X.transpose(2, 1)



class cMLP(nn.Module):
    def __init__(self, var_nums, lag, hidden, activation='relu'):

        super(cMLP, self).__init__()
        self.var_nums = var_nums
        self.lag = lag
        self.activation = activation_helper(activation)

        # Set up networks.
        self.networks = nn.ModuleList([
            MLP(var_nums, lag, hidden, activation)
            for _ in range(var_nums)])

    def forward(self, X):
        # bs x L x var_num
        pred = [network(X[:,:-1,:]) for network in self.networks]
        pred = torch.cat(pred, dim=2)
        return pred



def pearson_corr(x, y):
    # 计算均值
    x_mean = torch.mean(x, dim=1, keepdim=True)
    y_mean = torch.mean(y, dim=1, keepdim=True)

    # 计算协方差和标准差
    cov = torch.mean((x - x_mean) * (y - y_mean), dim=1)
    x_std = torch.sqrt(torch.mean((x - x_mean) ** 2, dim=1))
    y_std = torch.sqrt(torch.mean((y - y_mean) ** 2, dim=1))

    # 计算皮尔逊相关系数
    corr = cov / (x_std * y_std)
    return corr



class PearsonLayer(nn.Module):
    def __init__(self, config, num_vars, target_indices):
        super(PearsonLayer, self).__init__()
        self.target_indices = target_indices
        self.num_targets = len(target_indices)
        self.source_indices = [x for x in range(num_vars - self.num_targets)]
        self.num_vars = num_vars
        self.threshold = 0.4

    def forward(self, x):
        b, L, ts_d = x.shape
        # 提取目标变量和源变量
        target_vars = x[:, :, self.target_indices]  # (b, L, num_targets)
        source_vars = x[:, :, self.source_indices]  # (b, L, num_vars - num_targets)

        # 计算皮尔逊相关系数矩阵
        corr_matrix = torch.zeros(b, self.num_vars - self.num_targets, self.num_targets, device=x.device)
        for i in range(self.num_vars - self.num_targets):
            for j in range(self.num_targets):
                corr_matrix[:, i, j] = pearson_corr(source_vars[:, :, i], target_vars[:, :, j])

        # 生成因果掩码（仅保留因->果连接）
        channel_mask = (corr_matrix.abs() > self.threshold).float()
        channel_mask = channel_mask.unsqueeze(1)  # 添加时间维度
        loss = 0

        return channel_mask, loss



class MLPGrangerLayer(nn.Module):
    def __init__(self, config, num_vars, target_indices):
        super(MLPGrangerLayer, self).__init__()
        self.target_indices = target_indices
        self.num_targets = len(target_indices)
        self.source_indices = [x for x in range(num_vars - self.num_targets)]
        self.num_vars = num_vars
        self.d_model =config.d_model
        self.win_size = config.window_size
        self.criterion = nn.MSELoss()
        self.cmlp = cMLP(self.num_targets, self.win_size, [self.d_model])
        # 修改MLP输出维度为num_vars * num_targets
        self.mlp = nn.Sequential(
            nn.Linear(self.num_vars, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, (self.num_vars-self.num_targets) * self.num_targets),  # 输出维度调整
            nn.Tanh())
        self.threshold = 0.1
    def forward(self, x):
        b, L, ts_d = x.shape
        # 生成因果系数矩阵（形状调整为b, L, num_vars, num_targets）
        coffes = self.mlp(x).reshape(b, L, self.num_vars-self.num_targets, self.num_targets)
        coffes = torch.mean(coffes, dim=1)  # (b, num_vars, num_targets)
        # 因果掩码生成（仅保留因->果连接）
        channel_mask = (coffes.abs() > self.threshold).float()
        channel_mask = channel_mask.permute(0,2,1).unsqueeze(1)  # 添加时间维度
        new_x = torch.matmul(x[:,:,self.source_indices], coffes)  # (b, L, num_targets)
        preds = self.cmlp(new_x)  # (b, seq_len-win_size, num_targets)
        loss = self.criterion(preds,x[:, self.win_size:, self.target_indices])
        return channel_mask, loss



class SoftMLPGrangerLayer(nn.Module):
    def __init__(self, config, num_vars, target_indices):
        super(SoftMLPGrangerLayer, self).__init__()
        self.target_indices = target_indices
        self.num_targets = len(target_indices)
        self.source_indices = [x for x in range(num_vars - self.num_targets)]
        self.num_vars = num_vars
        self.d_model =config.d_model
        self.win_size = config.window_size
        self.criterion = nn.MSELoss()
        self.cmlp = cMLP(self.num_targets, self.win_size, [self.d_model])
        # 修改MLP输出维度为num_vars * num_targets
        self.mlp = nn.Sequential(
            nn.Linear(self.num_vars, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, (self.num_vars-self.num_targets) * self.num_targets),  # 输出维度调整
            nn.Tanh())
        self.threshold = 0.1
    def forward(self, x, visualize=False):
        b, L, ts_d = x.shape
        # 生成因果系数矩阵（形状调整为b, L, num_vars, num_targets）
        coffes = self.mlp(x).reshape(b, L, self.num_vars-self.num_targets, self.num_targets)
        coffes = torch.mean(coffes, dim=1)  # (b, num_vars, num_targets)
        # 因果掩码生成（仅保留因->果连接）
        temperature = 1.0  # 可调节 sharpness
        channel_mask = torch.sigmoid((coffes - self.threshold) * temperature)
        channel_mask = channel_mask.permute(0,2,1).unsqueeze(1).detach()  # 添加时间维度
        new_x = torch.matmul(x[:,:,self.source_indices], coffes)  # (b, L, num_targets)
        preds = self.cmlp(new_x)  # (b, seq_len-win_size, num_targets)
        loss = self.criterion(preds,x[:, self.win_size:, self.target_indices])
        return channel_mask, loss


def get_mask_function(mask_id, config, num_vars, target_indices):
    assert mask_id in ["corr","mlp",'granger', 'no', 'smlp']
    if mask_id == "corr":
        return PearsonLayer(config, num_vars, target_indices)
    elif mask_id == "mlp":
        return MLPGrangerLayer(config, num_vars, target_indices)
    elif mask_id == "granger":
        return GrangerLayer(config, num_vars, target_indices)
    elif mask_id == "smlp":
        return SoftMLPGrangerLayer(config, num_vars, target_indices)
    return None