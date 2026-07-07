import argparse
import pickle

import torch

from src.utils import preprocess_data, preprocess_data_rolling_univ, get_yearmons
from src.target_portfolio import OneHotWeightCollection, MaxSharpeWeightCollection, MaxSortinoWeightCollection, MarkowitzWeightCollection
import ipdb

ipdb.set_trace()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-f', '--file_name', default = 'universe2', type = str)
    parser.add_argument('-i', '--rolling_universe', default = False, action = 'store_true')
    parser.add_argument('-n', '--num_epoch', default = 1000, type = int)
    args = parser.parse_args()

    if args.rolling_universe:
        yearmons, data, torch_data, torch_target_data, missing_mask = preprocess_data_rolling_univ(
            'data/' + args.file_name + '.csv', '2000-01-01', device)
    else:
        yearmons, data, torch_data, torch_target_data, missing_mask = preprocess_data(
            'data/' + args.file_name + '.csv', '2000-01-01', device)
    
    print(data.head())
        
    '''
    yearmons = ['2010-01', '2010-02', '2010-03', '2010-04', '2010-05', '2010-06', '2010-07', '2010-08', 
                '2010-09', '2010-10', '2010-11', '2010-12', '2011-01', '2011-02', '2011-03', '2011-04']
    data.shape = [363 * 11200] (days * (tickers * attributes))
    torch_data = [363 * 11200]
    torch_target_data = [363 * 2240]
    missing_mask: Dict[Yearmon, Tensor[boolean * days]]
    '''

    # # One Hot
    # weight_collection = OneHotWeightCollection(yearmons, data['log_tr'].columns.__len__(), device) # num_item = 2240
    # weight_collection.calculate_one_hot_weights(data, missing_mask)
    # weights = weight_collection.get_weights() # one 1, others 0
    # with open(f'result/{args.file_name}_weights_onehot.pkl', 'wb') as f:
    #     pickle.dump(weights, f)

    # # Max Sharpe
    # weight_collection = MaxSharpeWeightCollection(yearmons, data['log_tr'].columns.__len__(), device)
    # weight_collection.train_max_sharpe_weights(data, missing_mask, num_epoch = args.num_epoch)
    # weights = weight_collection.get_weights()
    # with open(f'result/{args.file_name}_weights_maxsharpe.pkl', 'wb') as f:
    #     pickle.dump(weights, f)

    # # Max-Sortino
    # weight_collection = MaxSortinoWeightCollection(yearmons, data['log_tr'].columns.__len__(), device)
    # weight_collection.train_max_sortino_weights(data, missing_mask, num_epoch = args.num_epoch)
    # weights = weight_collection.get_weights()
    # with open(f'result/{args.file_name}_weights_maxsortino.pkl', 'wb') as f:
    #     pickle.dump(weights, f)

    # Markowitz
    weight_collection = MarkowitzWeightCollection(yearmons, data['log_tr'].columns.__len__(), device, lambda_target=1e3)
    weight_collection.train_markowitz_weights(data, missing_mask, target_return_by_period = {ym: 0.0153 for ym in yearmons})
    weights = weight_collection.get_weights()
    with open(f'result/{args.file_name}_weights_markowitz.pkl', 'wb') as f:
        pickle.dump(weights, f)