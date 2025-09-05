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

def masked_mape(prediction, target, null_val: float = np.nan):
    """
    Calculate the Masked Mean Absolute Percentage Error (MAPE) between predicted and target values,
    ignoring entries that are either zero or match the specified null value in the target tensor.

    This function is particularly useful for time series or regression tasks where the target values may 
    contain zeros or missing values, which could otherwise distort the error calculation. The function 
    applies a mask to ensure these entries do not affect the resulting MAPE.

    Args:
        prediction (torch.Tensor): The predicted values as a tensor.
        target (torch.Tensor): The ground truth values as a tensor with the same shape as `prediction`.
        null_val (float, optional): The value considered as null or missing in the `target` tensor. 
            Defaults to `np.nan`. The function will mask all `NaN` values in the target.

    Returns:
        torch.Tensor: A scalar tensor representing the masked mean absolute percentage error.

    Details:
        - The function creates two masks:
          1. `zero_mask`: This mask excludes entries in the `target` tensor that are close to zero, 
             since division by zero or near-zero values would result in extremely large or undefined errors.
          2. `null_mask`: This mask excludes entries in the `target` tensor that match the specified `null_val`. 
             If `null_val` is `np.nan`, the mask will exclude `NaN` values using `torch.isnan`.
        
        - The final mask is the intersection of `zero_mask` and `null_mask`, ensuring that only valid, non-zero,
          and non-null values contribute to the MAPE calculation.
    """

    # mask to exclude zero values in the target
    zero_mask = ~np.isclose(target, 0, atol=5e-5)

    # mask to exclude null values in the target
    if np.isnan(null_val):
        null_mask = ~np.isnan(target)
    else:
        eps = 5e-5
        null_mask = ~np.isclose(target, null_val, atol=eps)

    # combine zero and null masks
    mask = (zero_mask & null_mask).astype(np.float32)

    mask /= np.mean(mask)
    mask = np.nan_to_num(mask)

    loss = np.abs((prediction - target) / target)
    loss *= mask
    loss = np.nan_to_num(loss)

    return np.mean(loss)

def MSPE(pred, true):
    return np.mean(np.square((true - pred) / true))


def metric(pred, true):
    # 计算所有指标

    results = {"mae" : MAE(pred, true),
               "mse" : MSE(pred, true),
               "rmse" : RMSE(pred, true),
               "mape" : masked_mape(pred, true),
               # "masked_mape" : masked_mape_with_counts(pred, true),
               "mspe" : MSPE(pred, true),
               "r2": r2_score(true, pred),}

    # 转换所有numpy类型为Python原生类型，确保JSON序列化正常
    converted_results = {}
    for key, value in results.items():
        if isinstance(value, np.integer):
            converted_results[key] = int(value)
        elif isinstance(value, np.floating):
            converted_results[key] = float(value)
        elif isinstance(value, np.ndarray):
            converted_results[key] = value.tolist()
        else:
            converted_results[key] = value

    return converted_results
