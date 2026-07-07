import os
import pandas as pd


def main():
    universe = 'universe2'
    data_path = f'./data/{universe}.csv'
    data = pd.read_csv(data_path)
    data['date'] = pd.to_datetime(data['date'])
    pivoted_data = data.pivot(index='date', columns='tradingitemid', values='close')
    pivoted_data = pivoted_data.sort_index()
    pivoted_data = pivoted_data.fillna(method='ffill').fillna(method='bfill')
    daily_returns = pivoted_data.pct_change().dropna()
    total_daily_return = daily_returns.mean(axis=1)
    backtest = pd.DataFrame({
        'date': total_daily_return.index,
        'backtest': total_daily_return.values
    })
    compared_data = pd.read_csv(f'./result1/{universe}_maxsharpe_lstm_adam_32_all_backtest.csv')
    valid_date = compared_data.iloc[:, 0]
    backtest = backtest[backtest['date'].isin(valid_date)]
    backtest = backtest[backtest['date'] >= pd.to_datetime('2010-05-05')]
    backtest.to_csv(f'./result1/{universe}_equal_weights_backtest.csv', index=False)
if __name__ == "__main__":
    main()