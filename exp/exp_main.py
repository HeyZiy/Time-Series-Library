import os
import time
import warnings
import json
from einops import rearrange,repeat
import numpy as np
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from torch import optim

from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.dtw_metric import accelerated_dtw
from utils.metrics import metric, metric_per_step
from utils.tools import EarlyStopping, adjust_learning_rate, visual

warnings.filterwarnings('ignore')


class ExpLongTermForecast(Exp_Basic):
    def __init__(self, args):
        super(ExpLongTermForecast, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion
 

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                outputs, _ , _ = self._forward_model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = -self.args.f_dim if self.args.features != 'S' else 0
                outputs = outputs[..., f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device) ### 因为要兼容label_len ！= 0

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()

                loss = criterion(pred, true)

                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()
        ### 改动：增加损失记录
        train_losses = []
        val_losses = []

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                outputs, balance_loss , _ = self._forward_model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                ### 改动：变成统一的前向传播方法，增加MN的任务方式。
                f_dim = -self.args.f_dim if self.args.features != 'S' else 0
                outputs = outputs[..., f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device) ### 因为要兼容label_len ！= 0
                loss = criterion(outputs, batch_y) + balance_loss
                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)
            train_losses.append(train_loss)
            val_losses.append(vali_loss)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)
        ### 改动 增加画图
        plt.clf()
        plt.plot(train_losses, label='Train loss')
        plt.plot(val_losses, label='Validation loss')
        plt.legend()
        plt.yscale('log')
        plt.xlabel('Epoch')
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        plt.savefig(folder_path+"loss_for_check_lr")

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting, test=0, pred = False): ###改动，增加画图测试(pred = True)
        if pred:
            test_data, test_loader = self._get_data(flag='pred')
        else:
            test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        preds = []
        trues = []
        inputs = []
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                outputs, _, _ = self._forward_model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -self.args.f_dim if self.args.features != 'S' else 0
                outputs = outputs[..., f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device) ### 因为要兼容label_len ！= 0
                outputs = outputs[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, :] ### .to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                batch_x = batch_x.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = batch_y.shape
                    if outputs.shape[2] != batch_y.shape[2]:
                        outputs = np.tile(outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])])
                    outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)

                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]
                batch_x = batch_x[:, :, f_dim:]

                preds.append(outputs)
                trues.append(batch_y)
                inputs.append(batch_x)
                # if i % 20 == 0: ###改动：全画图

                if test_data.scale and self.args.inverse:
                    shape = batch_x.shape
                    batch_x = test_data.inverse_transform(batch_x.reshape(shape[0] * shape[1], -1)).reshape(shape)
                gt = np.concatenate((batch_x[0, :, -1], batch_y[0, :, -1]), axis=0)
                pd = np.concatenate((batch_x[0, :, -1], outputs[0, :, -1]), axis=0)
                visual(gt, pd, os.path.join(folder_path, str(i) + '.jpg')) ###改动，图片画图

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        print('test shape:', preds.shape, trues.shape)
        # preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        # trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        # print('test shape:', preds.shape, trues.shape)
        ### 没啥用
        ### 画图
        if self.args.task_name == 't':
            # 480个点（10天）一张图，手动参数,只画第一个预测点
            for i in range(preds.shape[0]//480):
                visual(trues[480*i:480*i+480,0],preds[480*i:480*i+480,0], os.path.join(folder_path,  f'test{i}.jpg'))
            visual(trues[480*i+480:,0],preds[480*i+480:,0], os.path.join(folder_path,  f'test{i+1}.jpg'))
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

        metrics = metric(preds, trues) ###改动, 改变输出方式
        per_step = metric_per_step(preds, trues)
        print(f'mse:{metrics["mse"]}, mae:{metrics["mae"]}, wmape:{metrics["wmape"]}, r2:{metrics["r2"]}, dtw:{dtw}')
        f = open(f"result_long_term_forecast_{self.args.data_path[:-4]}.txt", 'a') ###改动 增加数据集名称
        f.write(setting + "  \n")
        f.write(', '.join(f'{k}:{v}' for k, v in metrics.items()))
        f.write(f', dtw:{dtw}\n\n')
        f.close()

        step_header = 'horizon,' + ','.join(per_step.keys())
        step_table = np.column_stack(
            [np.arange(1, preds.shape[1] + 1)] + [per_step[k] for k in per_step]
        )
        np.savetxt(folder_path + 'metrics_per_step.csv', step_table,
                   delimiter=',', header=step_header, comments='',
                   fmt=['%d'] + ['%.6f'] * len(per_step))

        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)
        complete_metrics = {
            'prediction_metrics': metrics,
            'dtw': float(dtw) if dtw != 'Not calculated' else None,
            'setting': setting,
            'data_path': self.args.data_path,
            'model': self.args.model,
        }
        with open(folder_path + 'metrics.json', 'w') as f:
            json.dump(complete_metrics, f, indent=4, ensure_ascii=False)

        return

    def _forward_model(self, batch_x, batch_x_mark, dec_inp, batch_y_mark):
        """统一的模型前向传播方法"""
        # 记录原始形状信息用于后续恢复
        original_shape = batch_x.shape
        reshape_applied = False
        unsqueeze_applied = False

        # 根据任务类型调整batch_x形状
        if self.args.task_name == 't' and len(batch_x.shape) == 4:
            batch_x = batch_x.reshape(batch_x.shape[0], batch_x.shape[1], -1)
            reshape_applied = True
        elif self.args.task_name == 'st' and len(batch_x.shape) == 3:
            batch_x = batch_x.unsqueeze(-1)
            unsqueeze_applied = True

        # 模型前向传播
        if self.args.use_amp:
            with torch.cuda.amp.autocast():
                if self.args.model == 'iCross':
                    outputs, balance_loss, variable_usage = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    balance_loss, variable_usage = 0, None
        else:
            if self.args.model == 'iCross':
                outputs, balance_loss, variable_usage = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            else:
                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                balance_loss, variable_usage = 0, None

        # 对outputs应用相应的逆向操作以匹配原始batch_x形状
        if reshape_applied:
            # 如果之前对batch_x做了reshape，则需要将outputs reshape回去
            # 假设outputs的前两个维度与batch_x相同，最后一个维度需要恢复
            if len(outputs.shape) == 3 and len(original_shape) == 4:
                # 计算原始的最后两个维度
                last_two_dims = original_shape[2] * original_shape[3]
                if outputs.shape[-1] == last_two_dims:
                    outputs = outputs.reshape(outputs.shape[0], outputs.shape[1], original_shape[2], original_shape[3])
        elif unsqueeze_applied:
            # 如果之前对batch_x做了unsqueeze，则需要将outputs squeeze回去
            if len(outputs.shape) == 4 and outputs.shape[-1] == 1:
                outputs = outputs.squeeze(-1)

        return outputs, balance_loss, variable_usage

