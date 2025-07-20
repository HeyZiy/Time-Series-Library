import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
ETTh1 = pd.read_csv('D:\CodeFile\python\BasicTSF\data\ETT-small\ETTh1.csv')
selected_ETTh1 = ETTh1.iloc[:, 1:8]
correlation_matrix = selected_ETTh1.corr()
print(correlation_matrix)
plt.rcParams['axes.unicode_minus'] = False
# 绘制热力图
sns.heatmap(correlation_matrix, annot=True, cmap="YlGnBu")
# 设置标题
plt.title("Heatmap of the correlation matrix.")
# 显示图形
plt.show()
