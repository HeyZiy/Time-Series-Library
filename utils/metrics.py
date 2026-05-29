import numpy as np

EPS = 1e-8


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(true - pred))


def MSE(pred, true):
    return np.mean((true - pred) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    return np.mean(np.abs((true - pred) / (true + EPS)))


def MSPE(pred, true):
    return np.mean(np.square((true - pred) / (true + EPS)))


def WMAPE(pred, true):
    return np.sum(np.abs(true - pred)) / (np.sum(np.abs(true)) + EPS)


def R2(pred, true):
    ss_res = np.sum((true - pred) ** 2)
    ss_tot = np.sum((true - true.mean()) ** 2)
    return 1 - ss_res / (ss_tot + EPS)


_METRIC_KEYS = ["mae", "mse", "rmse", "mape", "mspe", "wmape", "r2"]


def metric(pred, true):
    """Global metrics aggregated over all elements. Returns dict."""
    return {
        "mae": MAE(pred, true),
        "mse": MSE(pred, true),
        "rmse": RMSE(pred, true),
        "mape": MAPE(pred, true),
        "mspe": MSPE(pred, true),
        "wmape": WMAPE(pred, true),
        "r2": R2(pred, true),
    }


def metric_per_step(pred, true):
    """Per-horizon metrics for shape [N, pred_len, F]. Returns dict[str, ndarray(pred_len)]."""
    assert pred.ndim == 3 and pred.shape == true.shape, \
        f"expect [N, pred_len, F], got pred={pred.shape}, true={true.shape}"
    pred_len = pred.shape[1]
    out = {k: np.zeros(pred_len) for k in _METRIC_KEYS}
    for t in range(pred_len):
        m = metric(pred[:, t, :], true[:, t, :])
        for k, v in m.items():
            out[k][t] = v
    return out
