import pandas as pd
import matplotlib.pyplot as plt

universe = 'universe2'
equal_weights_backtest_path = f'./result1/{universe}_equal_weights_backtest.csv'
onehot_backtest_path = f'./result1/{universe}_onehot_lstm_adam_32_all_backtest.csv'
maxsharpe_backtest_path = f'./result1/{universe}_maxsharpe_lstm_adam_32_all_backtest.csv'
maxsortino_backtest_path = f'./result1/{universe}_maxsortino_lstm_adam_32_all_backtest.csv'

equal_weights_result = pd.read_csv(equal_weights_backtest_path).iloc[:250]
onehot_result = pd.read_csv(onehot_backtest_path).iloc[2:252]
maxsharpe_result = pd.read_csv(maxsharpe_backtest_path).iloc[2:252]
maxsortino_result = pd.read_csv(maxsortino_backtest_path).iloc[2:252]

equal_weights_cumprod = (1 + equal_weights_result['backtest']).cumprod() - 1
onehot_cumprod = (1 + onehot_result.iloc[:, 1:]).cumprod(axis=0) - 1
maxsharpe_cumprod = (1 + maxsharpe_result.iloc[:, 1:]).cumprod(axis=0) - 1
maxsortino_cumprod = (1 + maxsortino_result.iloc[:, 1:]).cumprod(axis=0) - 1
onehot_cumprod_mean = onehot_cumprod.mean(axis=1)
maxsharpe_cumprod_mean = maxsharpe_cumprod.mean(axis=1)
maxsortino_cumprod_mean = maxsortino_cumprod.mean(axis=1)

dates = pd.to_datetime(equal_weights_result['date'])

plt.figure(figsize=(12, 8))
plt.plot(dates, equal_weights_cumprod, label='Equal Weights', linewidth=2)
plt.plot(dates, onehot_cumprod_mean, label='One-hot LSTM', linewidth=2)
plt.plot(dates, maxsharpe_cumprod_mean, label='Max Sharpe LSTM', linewidth=2)
plt.plot(dates, maxsortino_cumprod_mean, label='Max Sortino LSTM', linewidth=2)
plt.xlabel('Date')
plt.ylabel('Cumulative Return')
plt.title('Backtest Cumulative Returns Comparison')
plt.legend()
plt.tight_layout()
plt.savefig(f'./plots/{universe}.png')
plt.show()