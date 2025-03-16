import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import seaborn as sns

df = pd.read_csv("D:\Documents\CodeFile\python\DatasetBCIA\Processed\AirportPassenger.csv")
def crosscorr(datax, datay, lag=0, wrap=False):
    """ Lag-N cross correlation.
    Shifted data filled with NaNs
    Parameters
    ----------
    lag : int, default 0
    datax, datay : pandas.Series objects of equal length
    Returns
    ----------
    crosscorr : float
    """
    if wrap:
        shiftedy = datay.shift(lag)
        shiftedy.iloc[:lag] = datay.iloc[-lag:].values
        return datax.corr(shiftedy)
    else:
        return datax.corr(datay.shift(lag))


d1 = df['A']
d2 = df['out']
'''全局感觉不大靠谱'''
# rs = [crosscorr(d1,d2, lag) for lag in range(-(6-1),6)]
# offset = np.ceil(len(rs)/2)-np.argmax(rs)
# f,ax=plt.subplots(figsize=(14,3))
# ax.plot(rs)
# ax.axvline(np.ceil(len(rs)/2),color='k',linestyle='--',label='Center')
# ax.axvline(np.argmax(rs),color='r',linestyle='--',label='Peak synchrony')
# # ax.set(title=f'Offset = {offset} frames\nS1 leads <> S2 leads', xlabel='Offset',ylabel='Pearson r')
# # ax.set_xticklabels([int(item-6) for item in ax.get_xticks()])
# plt.legend()
# plt.show()


# 加窗的时间滞后互相关
seconds = 8
fps = 1
no_splits = 372 # 天数
samples_per_split = df.shape[0]/no_splits
rss=[]
for t in range(0, no_splits):
    d1 = df['D'].loc[t * samples_per_split:(t + 1) * samples_per_split]
    d2 = df['in'].loc[t * samples_per_split:(t + 1) * samples_per_split]
    rs = [crosscorr(d1,d2, lag) for lag in range(-int(seconds*fps-1),int(seconds*fps))]
    rss.append(rs)
rss = pd.DataFrame(rss)
f,ax = plt.subplots(figsize=(10,5))
sns.heatmap(rss,cmap='RdBu_r',ax=ax)
ax.set(title=f'Windowed Time Lagged Cross Correlation', xlabel='Offset',ylabel='Window epochs')
ax.set_xticklabels([int(item-seconds+0.5) for item in ax.get_xticks()])
plt.savefig(f"Windowed Time Lagged Cross Correlation")


# # 滑动窗口时间滞后互相关
# seconds = 5
# fps = 30
# window_size = 300 #样本
# t_start = 0
# t_end = t_start + window_size
# step_size = 30
# rss=[]
# while t_end < 5400:
#     d1 = df['A'].iloc[t_start:t_end]
#     d2 = df['out'].iloc[t_start:t_end]
#     rs = [crosscorr(d1,d2, lag, wrap=False) for lag in range(-int(seconds*fps-1),int(seconds*fps))]
#     rss.append(rs)
#     t_start = t_start + step_size
#     t_end = t_end + step_size
# rss = pd.DataFrame(rss)
# f,ax = plt.subplots(figsize=(10,10))
# sns.heatmap(rss,cmap='RdBu_r',ax=ax)
# ax.set(title=f'Rolling Windowed Time Lagged Cross Correlation', xlabel='Offset',ylabel='Epochs')
# ax.set_xticklabels([int(item-150) for item in ax.get_xticks()])
# plt.show()