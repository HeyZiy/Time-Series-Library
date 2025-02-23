import pandas as pd
import numpy as np
import plotly.express as px
from statsmodels.tsa.seasonal import STL


def trend_and_season_strength(series, target, period=48):
    """
    参考TFB计算趋势强度(Trend_Strength)
    """

    # 使用处理后的数据进行STL分解
    stl = STL(series[target], period=period, robust=True)
    result = stl.fit()

    # 获取分解后的分量
    trend = result.trend
    seasonal = result.seasonal
    residual = result.resid

    # 创建包含分量的DataFrame
    data = {
        "date": series.index,
        "trend": trend,
        "seasonal": seasonal,
        "residual": residual
    }
    df_components = pd.DataFrame(data)

    # 绘制各分量图表
    value_columns = ["trend", "seasonal", "residual"]
    for col in value_columns:
        fig = px.line(df_components, x='date', y=col, title=col)
        fig.show()


if __name__ == '__main__':
    bcia = pd.read_csv("../dataset/BCIA/BCIA.csv")
    cleaned_series = bcia.copy()

    cleaned_series["date"] = pd.to_datetime(cleaned_series["date"])
    cleaned_series.set_index("date", inplace=True)
    cleaned_series.replace(-100, np.nan, inplace=True)

    cleaned_series.replace(-1, np.nan, inplace=True)
    # 使用线性插值填充NaN值（可根据数据特性调整插值方法）
    cleaned_series = cleaned_series.interpolate(method='time')

    trend_and_season_strength(cleaned_series, "Total_passenger_flow30min_passenger_flow")
