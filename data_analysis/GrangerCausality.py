"""比较完整的格兰杰因果分析步骤"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

df = pd.read_csv('../dataset/BCIA/BCIA.csv')

df['date'] =  pd.to_datetime(df['date'])
df = df.set_index('date').rename_axis('company', axis=1)

n_obs = 20
df_train, df_test = df[0:-n_obs], df[-n_obs:]

from statsmodels.tsa.stattools import adfuller
'''ADF 平稳性检验'''
def adf_test(df):
    result = adfuller(df.values)
    print('ADF Statistics: %f' % result[0])
    print('p-value: %f' % result[1])
    print('Critical values:')
    for key, value in result[4].items():
        print('\t%s: %.3f' % (key, value))
#
# cols = df.columns
# for col in cols:
#     print(f'ADF Test: {col}')
#     adf_test(df_train[col])
### 除了温度其他都显示平稳

'''KPSS 平稳性检验'''
from statsmodels.tsa.stattools import kpss
def kpss_test(df):
    statistic, p_value, n_lags, critical_values = kpss(df.values)
    print(f'KPSS Statistic: {statistic}')
    print(f'p-value: {p_value}')
    print(f'num lags: {n_lags}')
    print('Critial Values:')
    for key, value in critical_values.items():
        print(f'   {key} : {value}')
#
# cols = df.columns
# for col in cols:
#     print(f'kpss Test: {col}')
#     kpss_test(df_train[col])
'''差分'''
df_train_transformed = df_train.diff().dropna()
# import plotly.express as px
# fig = px.line(df_train_transformed, facet_col="company", facet_col_wrap=1)
# fig.update_yaxes(matches=None)
# fig.show()
# cols = df_train_transformed.columns
# for col in cols:
#     print(f'kpss Test: {col}')
#     kpss_test(df_train_transformed[col])
'''移动平均'''
from statsmodels.tsa.seasonal import STL
stl = STL(df["OT"], period=48).fit()
df_train_trend = df
df_train_trend["OT"] =df["OT"]- stl.seasonal
import plotly.express as px
fig = px.line(df_train_trend, facet_col="company", facet_col_wrap=1)
fig.update_yaxes(matches=None)
fig.show()
cols = df_train_trend.columns
for col in cols:
    print(f'kpss Test: {col}')
    kpss_test(df_train_trend[col])
'''VAR''''''Durbin-Watson检验'''
from statsmodels.tsa.api import VAR
model = VAR(df_train)
# for i in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]:
#     result = model.fit(i)
#     print('Lag Order =', i)
#     print('AIC : ', result.aic)
#     print('BIC : ', result.bic)
#     print('FPE : ', result.fpe)
#     print('HQIC: ', result.hqic, '\n') 选AIC最小的
# results = model.fit(maxlags=15, ic='aic')
# print(results.summary())  ###只有A 和plan_flight存在明显相关性
# from statsmodels.stats.stattools import durbin_watson
# out = durbin_watson(results.resid)
# for col, val in zip(df.columns, out):
#     print(col, ':', round(val, 2)) ###残差之间的自相关性 未检测到
'''格兰杰因果测试'''
from statsmodels.tsa.stattools import grangercausalitytests
maxlag=15
test = 'ssr_chi2test'
def grangers_causation_matrix(data, variables, test='ssr_chi2test', verbose=False):
    df = pd.DataFrame(np.zeros((len(variables), len(variables))), columns=variables, index=variables)
    for c in df.columns:
        for r in df.index:
            test_result = grangercausalitytests(data[[r, c]], maxlag=maxlag, verbose=verbose)
            p_values = [round(test_result[i+1][0][test][1],4) for i in range(maxlag)]
            if verbose: print(f'Y = {r}, X = {c}, P Values = {p_values}')
            min_p_value = np.min(p_values)
            df.loc[r, c] = min_p_value
    df.columns = [var + '_x' for var in variables]
    df.index = [var + '_y' for var in variables]
    return df

print(grangers_causation_matrix(df_train, variables = df_train.columns))