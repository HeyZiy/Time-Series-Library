import pandas as pd
from numpy import array, zeros, full, argmin, inf, ndim
from scipy.spatial.distance import cdist
from math import isinf
import numpy as np
from matplotlib import pyplot as plt
from utils.dtw_metric import dtw
if __name__ == '__main__':
    w = inf
    s = 1.0
    dist_fun = lambda x, y: np.abs(x - y)
    data = pd.read_csv("D:\Documents\CodeFile\python\DatasetBCIA\Processed\AirportPassenger.csv").values
    for day in range(60,90):
        x = data[day*48:day*48+48,1]
        y = data[day*48:day*48+48,4]
        dist, cost, acc, path = dtw(x, y, dist_fun, w=w, s=s)

        # Vizualize
        plt.imshow(cost.T, origin='lower', cmap=plt.cm.Reds, interpolation='nearest')
        plt.plot(path[0], path[1], '-o')  # relation
        plt.xticks(range(len(x)), x)
        plt.yticks(range(len(y)), y)
        plt.xlabel('x')
        plt.ylabel('y')
        plt.axis('tight')
        if isinf(w):
            plt.title('Minimum distance: {}, slope weight: {}'.format(dist, s))
        else:
            plt.title('Minimum distance: {}, window widht: {}, slope weight: {}'.format(dist, w, s))
        plt.show()