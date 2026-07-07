import argparse
import pickle

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils import preprocess_data, preprocess_data_rolling_univ
from src.model2 import lstm, trf
from src.loss import loss_fn
from src.train2 import train
from sophia import SophiaG

import ipdb

ipdb.set_trace()

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # Set GPU by CUDA_VISIBLE_DEVICES, fall back to CPU if CUDA is not available

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-u', '--universe', default = 'universe2', type = str)
    parser.add_argument('-i', '--rolling_universe', action = 'store_true')
    parser.add_argument('-p', '--portfolio', default = 'onehot', choices = ['maxsharpe', 'maxsortino', 'onehot'])
    parser.add_argument('-o', '--model', default = 'lstm', choices = ['lstm', 'trf', 'mamba'])
    parser.add_argument('-z', '--optimizer', default = 'adam', choices = ['adam', 'sophia'])
    parser.add_argument('-s', '--train_start', default = '2010-01')
    parser.add_argument('-b', '--backtest_start', default = '2010-05')
    parser.add_argument('-l', '--lr', default = 1e-4, type = float)
    parser.add_argument('-w', '--window_size', default = 32, type = int)
    parser.add_argument('-r', '--num_repeat', default = 10, type = int)
    parser.add_argument('-e', '--num_epoch', default = 50)
    parser.add_argument('-t', '--trading_cost', default = 0.004)
    parser.add_argument('-g', '--lagging', default = 2, type = int)
    args = parser.parse_args()

    with open(f'result/{args.universe}_weights_{args.portfolio}.pkl', 'rb') as f:
        target_weight = pickle.load(f)
    '''
    {'2010-01': tensor([0., 0., 0.,  ..., 0., 0., 0.]),
     ...,
     '2011-04': tensor([1.5993e-06, 1.5993e-06, 1.5993e-06,  ..., 1.5993e-06, 1.5993e-06, 1.5993e-06])}
    '''

    for key in target_weight.keys():
        target_weight[key] = target_weight[key].to(device)

    if args.rolling_universe:
        yearmons, data, torch_data, torch_target_data, missing_mask = preprocess_data_rolling_univ(f'data/{args.universe}.csv', args.train_start, device)
    else:
        yearmons, data, torch_data, torch_target_data, missing_mask = preprocess_data(f'data/{args.universe}.csv', args.train_start, device)

    backtest_start = args.backtest_start # '2011-01'
    backtest_end = yearmons[-1] # '2011-04'
    date2ind = {x:ind for ind, x in enumerate(data.index)}
    yearmon2indices = {x:(date2ind[data.loc[x].index[0]], date2ind[data.loc[x].index[-1]]) for ind, x in enumerate(yearmons)}

    all_backtest, all_weights, all_logits = train(
        yearmons,
        backtest_start,
        backtest_end,
        date2ind,
        yearmon2indices,
        data,
        torch_data,
        torch_target_data,
        missing_mask,
        target_weight,
        eval(args.model),
        SophiaG if args.optimizer == 'sophia' else torch.optim.Adam,
        loss_fn,
        device,
        window_size = args.window_size,
        num_repeat = args.num_repeat,
        num_epoch = args.num_epoch,
        lr = args.lr,
        trading_cost = args.trading_cost,
        lagging = args.lagging)

    print(all_backtest.mean(axis=1)) # average backtest daily return across all repeats
    """
    2011-01-03    0.000000
    2011-01-04    0.000000
    2011-01-05    0.003397
    2011-01-06   -0.000557
    2011-01-07   -0.001351
                    ...
    2011-04-25    0.000422
    2011-04-26   -0.002340
    2011-04-27    0.000321
    2011-04-28    0.000467
    2011-04-29    0.001512
    """
    cum_return = np.exp(all_backtest.sum(axis=0)) - 1
    print(cum_return) # cumulative return across time, for each repeat
    """
    backtest    0.026974
    backtest    0.026585
    backtest    0.019747
    backtest    0.028881
    backtest    0.020317
                ...
    backtest    0.032515
    backtest    0.024232
    backtest    0.027117
    backtest    0.018665
    backtest    0.023528
    """
    print(f'Mean Cum Return: {cum_return.mean():.6f}, Std Cum Return: {cum_return.std():.6f}')

    common_path = f'result1/{args.universe}_{args.portfolio}_{args.model}_{args.optimizer}_{args.window_size}'
    
    with open(common_path + '_all_weights.pkl', 'wb') as f:
        pickle.dump(all_weights, f)
    with open(common_path + '_all_logits.pkl', 'wb') as f:
        pickle.dump(all_logits, f)
    
    all_backtest.to_csv(common_path + '_all_backtest.csv')
    cum_return_df = pd.DataFrame(cum_return, columns=['cumulative_return'])
    cum_return_df.to_csv(common_path + '_cum_return.csv')