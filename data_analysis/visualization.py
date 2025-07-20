import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
# Electricity = pd.read_csv('../dataset/BCIA/sum_out_30Min_ForLearning.csv')
# ETTh1 = pd.read_csv('ETTh1.csv')
# ETTh2 = pd.read_csv('ETTh2.csv')
# ETTm1 = pd.read_csv('ETTm1.csv')
# ETTm2 = pd.read_csv('ETTm2.csv')
# Exchange = pd.read_csv('exchange_rate.csv')
# traffic = pd.read_csv('traffic.csv')
# weather = pd.read_csv('weather.csv')
data = pd.read_csv('../dataset/BCIA/sum_out_30Min_ForLearning.csv')
data.head()
fig = px.line(data, x='date', y='sum',title = "Passenger" )

fig.show()

# 读取合并后的数据
file_path = f'../dataset/BCIA/exogenous_variables_2025_02_15.csv'
data = pd.read_csv(file_path)

# 选取所有数值列（排除 `date`）
value_columns = [col for col in data.columns if col != 'date']
for col in value_columns:
    # 画图
    fig = px.line(data, x='date', y=col,title=col)
    fig.show()
