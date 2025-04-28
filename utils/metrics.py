import numpy as np
import sklearn.metrics as sm

import numpy as np

def r2_score(y_true, y_pred):
    if hasattr(y_true, 'numpy'):
        y_true = y_true.numpy()
    if hasattr(y_pred, 'numpy'):
        y_pred = y_pred.numpy()
    # 展平所有维度（保留样本量为第一维，其他维度合并）
    y_true_flat = y_true.reshape(-1, y_true.shape[-1])  # 假设最后一维是特征
    y_pred_flat = y_pred.reshape(-1, y_pred.shape[-1])

    # 计算总平方和与残差平方和
    ss_total = np.sum((y_true_flat - np.mean(y_true_flat, axis=0))**2, axis=0)
    ss_res = np.sum((y_true_flat - y_pred_flat)**2, axis=0)

    # 避免除零错误（当数据全为同一值时 R²=1）
    r2 = np.where(ss_total != 0, 1 - ss_res / ss_total, 1.0)

    # 返回所有特征的平均 R²（可改为 `r2` 返回各特征独立值）
    return np.mean(r2)

def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2).sum(0)) * np.sqrt(((pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(true - pred))


def MSE(pred, true):
    return np.mean((true - pred) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    return np.mean(np.abs((true - pred) / true))


def MSPE(pred, true):
    return np.mean(np.square((true - pred) / true))


def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)
    r2 = r2_score(pred, true)

    return mae, mse, rmse, mape, mspe,r2
