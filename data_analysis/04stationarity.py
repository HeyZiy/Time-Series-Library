import pandas as pd
from statsmodels.tsa.stattools import adfuller
ETTh1 = pd.read_csv(r'D:\CodeFile\python\BasicTSF\data\ETT-small\ETTh1.csv')
result = adfuller(ETTh1["OT"])
# 输出检验结果
print("ADF Statistic:", result[0])
print("p-value:", result[1])
print("Critical Values:", result[4])

# 判断平稳性
if result[1] < 0.05:
    print("序列是平稳的")
else:
    print("序列是非平稳的")