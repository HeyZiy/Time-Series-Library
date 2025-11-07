import argparse
import random

import numpy as np
import torch.backends

from exp.exp_main_ml import ExpLongTermForecast as MainML

if __name__ == '__main__':
    fix_seed = 2021
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    parser = argparse.ArgumentParser(description='TimesNet')

    # basic config======================================================================
    parser.add_argument('--task_name', type=str, default='ml',
                        help='task name, options:[t for time series forecasting, ' \
                        'st for spatio-temporal forecasting, ml for machine learning]')
    ### 修改 任务定义为时序预测和时空图预测
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='RF',
                        help='model name, options: [SVR, RF, BR]')
    # 删除exp参数，因为机器学习只使用MainML

    # data loader=========================================================================
    parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='MS',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--f_dim', type=int, default=2)
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    ### 修改，维度的输出逻辑改为f_dim控制，只能觉得预测最后的f_dim维度。
    ### features和target改为与时空图的节点有关M，在dataset中体现。
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')
    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=0, help='start token length') ### 0表示不使用start token
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=True)
    ### 改动，默认反归一化
    ### 修改，兼容时空图预测任务
    parser.add_argument('--node_num', type=int, default=58, help='number of nodes in the graph, 0 for no graph')
    parser.add_argument('--graph_path', type=str, default='./dataset/CSAIR/flow_graph.csv', help='path to the graph file for spatio-temporal forecasting')

    # machine learning specific
    parser.add_argument('--random_state', type=int, default=28, help='random state for ML models')
    
    # 保留数据相关的参数
    parser.add_argument('--num_workers', type=int, default=0, help='data loader num workers')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--des', type=str, default='test', help='exp description')

    # metrics (dtw)
    parser.add_argument('--use_dtw', type=bool, default=False,
                        help='the controller of using dtw metric (dtw is time consuming, not suggested unless necessary)')


    args = parser.parse_args()
    
    # 机器学习模型不需要GPU设置，但为了兼容性保留device属性
    args.device = torch.device("cpu")
    print('Using CPU for machine learning models')
    # todo: 目前没发打印
    # print('Args in experiment:')
    # print_args(args)

    # 使用机器学习实验类
    Exp = MainML

    if args.is_training:
        # setting record of experiments
        exp = Exp(args)  # set experiments
        setting = (f'{args.model_id}_{args.model}_{args.data}_'
                   f'ft{args.features}_sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}_'
                   f'{args.des}')

        print(f'>>>>>>>start training : {setting}>>>>>>>>>>>>>>>>>>>>>>>>>>')
        exp.train(setting)

        print(f'>>>>>>>testing : {setting}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
        exp.test(setting)
    else:
        exp = Exp(args)  # set experiments
        setting = (f'{args.model_id}_{args.model}_{args.data}_'
                   f'ft{args.features}_sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}_'
                   f'{args.des}')

        print(f'>>>>>>>testing : {setting}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
        exp.test(setting, test=1)
