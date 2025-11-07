import os
import warnings

import numpy as np
import json
from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.dtw_metric import accelerated_dtw
from utils.metrics import metric

warnings.filterwarnings('ignore')


class ExpLongTermForecast(Exp_Basic):
    def __init__(self, args):
        super(ExpLongTermForecast, self).__init__(args)

    def _build_model(self):
        model = self.model_dict_ml[self.args.model] ### 机器学习模型字典，参数需要从字典中修改

        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader


    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        # 转换为ML格式
        X_train, y_train = self.dataset_to_ml_format(train_data)
        self.model.fit(X_train, y_train)
        return self.model

    def test(self, setting, test=0, pred = False): 
        test_data, test_loader = self._get_data(flag='test')
        preds = []
        trues = []
        inputs = []
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        X_test, y_test = self.dataset_to_ml_format(test_data)

        y_pred = self.model.predict(X_test)
        
        # 将预测结果恢复为原始形状
        preds = self.ml_format_to_original_shape(y_pred, test_data)

        # 获取真实值的原始形状
        trues = []
        inputs = []
        for i in range(len(test_data)):
            seq_x, seq_y, seq_x_mark, seq_y_mark = test_data[i]
            trues.append(seq_y)
            inputs.append(seq_x)

        preds = np.array(preds)[..., -self.args.f_dim:]  
        trues = np.array(trues)[..., -self.args.f_dim:]  
        inputs = np.array(inputs)[..., -self.args.f_dim:]  

        # result save

        # dtw calculation
        if self.args.use_dtw:
            dtw_list = []
            manhattan_distance = lambda x, y: np.abs(x - y)
            for i in range(preds.shape[0]):
                x = preds[i].reshape(-1, 1)
                y = trues[i].reshape(-1, 1)
                if i % 100 == 0:
                    print("calculating dtw iter:", i)
                d, _, _, _ = accelerated_dtw(x, y, dist=manhattan_distance)
                dtw_list.append(d)
            dtw = np.array(dtw_list).mean()
        else:
            dtw = 'Not calculated'
        #### 特殊，这一段是根据南航数据要求写的
        metrics_s = metric(inputs[:, 7:23, 0], trues[:, 7:23, 0]) ###计划预测实际
        metrics = metric(preds[:, 7:23, 0], trues[:, 7:23, 0])
        #### ======
        print(f'mse:{metrics["mse"]}, mae:{metrics["mae"]}, dtw:{dtw}')
        print(f'R2:{metrics["r2"]}')
        f = open(f"result_long_term_forecast_{self.args.data_path[:-4]}.txt", 'a') ###改动 增加数据集名称
        f.write(setting + "  \n")
        f.write(f'mse:{metrics["mse"]}, mae:{metrics["mae"]}, mape:{metrics["mape"]}, dtw:{dtw}')
        f.write('\n')
        #### 特殊，这一段是根据南航数据要求写的
        f.write(f'use planned as prediction:\n')
        f.write(f'mse:{metrics_s["mse"]}, mae:{metrics_s["mae"]}, mape:{metrics_s["mape"]}, dtw:{dtw}')
        f.write('\n')
        #### ======
        f.write('\n')
        f.close()

        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)
        complete_metrics = {
            'prediction_metrics': metrics,
            'planned_metrics': metrics_s,
            'dtw': float(dtw) if dtw != 'Not calculated' else None,
            'setting': setting,
            'data_path': self.args.data_path,
            'model': self.args.model,
        }
        with open(folder_path + 'metrics.json', 'w') as f:
            json.dump(complete_metrics, f, indent=4, ensure_ascii=False)

        #### 特殊，这一段是根据南航数据要求写的
        np.savetxt(folder_path + "pred.csv",
                   np.concatenate((inputs.reshape(-1,self.args.f_dim),preds.reshape(-1,self.args.f_dim),
                                   trues.reshape(-1,self.args.f_dim)), axis=1)
                   , delimiter=',', fmt='%.4f',
                   header='input_arrival,input_departure,pred_arrival,pred_departure,true_arrival,true_departure', comments='')
        ####
        return


    def dataset_to_ml_format(self, dataset):
        """
        将Dataset转换为机器学习格式

        Args:
            dataset: Dataset对象

        Returns:
            Tuple[X, y]: 特征和标签
        """
        X, y = [], []

        for i in range(len(dataset)):
            seq_x, seq_y, seq_x_mark, seq_y_mark = dataset[i]

            self.seq_x_shape = seq_x.shape
            self.seq_y_shape = seq_y.shape
            # 展平序列作为特征
            x_features = seq_x.reshape(-1)

            # 预测序列的最后部分作为标签
            y_target = seq_y.reshape(-1)

            X.append(x_features)
            y.append(y_target)

        return np.array(X), np.array(y)

    def ml_format_to_original_shape(self , y_pred, dataset):
        """
        将机器学习模型的预测结果恢复为原始数据集的形状
        
        Args:
            y_pred: 机器学习模型的预测结果 (flattened format)
            dataset: 原始Dataset对象，用于获取形状信息
            
        Returns:
            numpy.ndarray: 恢复原始形状的预测结果
        """
        preds_reshaped = []
        for i in range(len(dataset)):
            # 获取原始数据的形状信息
            if hasattr(self, 'seq_y_shape') and hasattr(self, 'seq_x_shape'):
                pred_reshaped = y_pred[i].reshape(self.seq_y_shape)
                preds_reshaped.append(pred_reshaped)
            else:
                # 如果没有seq_y_shape和seq_x_shape属性，则从dataset中获取形状信息
                seq_x, seq_y, seq_x_mark, seq_y_mark = dataset[i]
                original_shape = seq_y.shape
                # 将展平的预测结果重新reshape为原始形状
                pred_reshaped = y_pred[i].reshape(original_shape)
                preds_reshaped.append(pred_reshaped)

        return np.array(preds_reshaped)