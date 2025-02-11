import pandas as pd
import plotly.express as px
import numpy as np
from statsmodels.tsa.seasonal import STL

def trend_and_season_strength(series, period):
    """
    参考TFB计算趋势强度(Trend_Strength)
    """
    # 使用 STL 进行时间序列分解
    stl = STL(series, period=period, robust=True)
    result = stl.fit()
    # 获取分解后的分量
    trend = result.trend
    seasonal = result.seasonal
    residual = result.resid
    # 计算方差
    var_residual = np.var(residual)
    # 按公式计算趋势强度
    trend_strength = max(0, 1 - var_residual / np.var(series - trend))
    season_strength = max(0, 1 - var_residual / np.var(series - seasonal))
    return trend_strength, season_strength


if __name__=='__main__':
    ETTh1 = pd.read_csv(r'D:\CodeFile\python\BasicTSF\data\ETT-small\ETTh1.csv')
    selected_ETTh1 = ETTh1.iloc[:, 1:8]
    print(trend_and_season_strength(ETTh1["OT"], 24))
    a = ETTh1.copy()
    a['date'] = pd.to_datetime(a.date)
    a["hour"] = a.date.dt.hour
    a["day"] = a.date.dt.day
    a["year"] = a.date.dt.year
    a["month"] = a.date.dt.month
    fig = px.box(a, x="hour", y="OT" , color = "hour", title = "daily OT changes") # 日内变化
    fig.show()
    fig1 = px.box(a, x="year", y="OT" , color = "month", title = "ETT OT changes")
    fig2 = px.box(a, x="year", y="HUFL" , color = "month", title = "HUFL OT changes")
    fig1.show()
    fig2.show()