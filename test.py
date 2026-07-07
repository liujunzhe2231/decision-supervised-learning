# import pandas as pd

# data1 = pd.read_csv('./data/universe1.csv')
# data2 = pd.read_csv('./data/universe2.csv')

# data2_ids = set(data2["tradingitemid"])
# data1_matched = data1[data1["tradingitemid"].isin(data2_ids)]

# data1_matched.to_csv('./data/universe1_matched.csv', index=False)


# import pickle

# with open("result/universe2_weights_maxsharpe.pkl", "rb") as f:
#     data = pickle.load(f)
    
# import torch

# t = data['2010-07']

# print(t.sum())
# print(t.max())

# second_largest = torch.topk(t, 2).values[1]
# print(second_largest)
# third_largest = torch.topk(t, 3).values[2]
# print(third_largest)

from math import *

def d(f, t, r, p):
    result = 0
    for i in range(len(f)):
        result += f[i] * t[i] * exp(-r * t[i])
    result /= p
    return result

def c(f, t, r, p):
    result = 0
    for i in range(len(f)):
        result += f[i] * t[i]**2 * exp(-r * t[i])
    result /= p
    return result

# d1 = d(f = [1.75, 1.75, 1.75, 101.75],
#          t = [0.5, 1.0, 1.5, 2.0],
#          r = 0.036,
#          p = 99.74643)

# c1 = c(f = [1.75, 1.75, 1.75, 101.75],
#          t = [0.5, 1.0, 1.5, 2.0],
#          r = 0.036,
#          p = 99.74643)

# d2 = d(f = [1.75, 1.75, 1.75, 1.75, 1.75, 101.75], 
#          t = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
#          r = 0.036,
#          p = 99.62633)

# c2 = c(f = [1.75, 1.75, 1.75, 1.75, 1.75, 101.75], 
#          t = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
#          r = 0.036,
#          p = 99.62633)

# print(d1, c1, d2, c2)

def f(f0, c, r, T, t):
    result  = f0
    for i in range(len(t)):
        result += c * exp(r * (T - t[i]))
    return result
    
f1 = f(f0 = 100 * exp(0.006 * 1/6), c = 1.75, r = 0.006, T = 13/6, t = [0.5, 1.0, 1.5, 2.0]) * 14151.96 / 99.74643
print(f1)

f2 = f(f0 = 100 * exp(-0.006 * 5/6), c = 1.75, r = 0.006, T = 13/6, t = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]) * 4347.33 / 99.62633
print(f2)

print(f1+f2)
