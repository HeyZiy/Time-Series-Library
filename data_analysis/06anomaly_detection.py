import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
''' 在曲线上标记出恶劣天气'''
data = pd.read_csv('../dataset/BCIA/sum_out_30Min_ForLearning.csv')
data.head()
fig = px.line(data, x='date', y='sum',title = "Electricity" )
'''加标记点'''
extreme_weather_data = data[data['extreme_weather'] == 1]
fig.add_trace(
    go.Scatter(
        x=extreme_weather_data['date'],
        y=extreme_weather_data['sum'],
        mode='markers',
        marker=dict(color='red', size=8, symbol='circle'),
        name='Extreme Weather'
    )
)
fig.show()