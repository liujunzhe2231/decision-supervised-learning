import pandas as pd

df = pd.read_csv('./result/universe1_maxsortino_lstm_adam_32_cum_return.csv')
print(df['cumulative_return'].mean())
print(df['cumulative_return'].std())