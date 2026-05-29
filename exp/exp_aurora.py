from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import visual
from utils.metrics import metric, metric_per_step
import torch
import os
import numpy as np
import warnings

warnings.filterwarnings('ignore')


class Exp_Aurora(Exp_Basic):
	def __init__(self, args):
		super(Exp_Aurora, self).__init__(args)
		self.num_samples = getattr(args, 'num_samples', 1)
		self.inference_token_len = getattr(args, 'inference_token_len', 48)

	def _build_model(self):
		from models.Aurora import Aurora
		model = Aurora(self.args).float()
		if self.args.use_multi_gpu and self.args.use_gpu:
			model = torch.nn.DataParallel(model, device_ids=self.args.device_ids)
		return model

	def _get_data(self, flag):
		data_set, data_loader = data_provider(self.args, flag)
		return data_set, data_loader

	def test(self, setting, test=0):
		test_data, test_loader = self._get_data(flag='test')

		preds = []
		trues = []
		preds_all_samples = []
		folder_path = './test_results/' + setting + '/'
		if not os.path.exists(folder_path):
			os.makedirs(folder_path)

		self.model.eval()
		with torch.no_grad():
			for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
				batch_x = batch_x.float().to(self.device)
				batch_y = batch_y.float().to(self.device)

				outputs = self.model.generate(batch_x)  # (B, pred_len, C)
				batch_y = batch_y[:, -self.args.pred_len:, :]

				pred = outputs.detach().cpu().numpy()
				true = batch_y.detach().cpu().numpy()

				if test_data.scale and self.args.inverse:
					shape = true.shape
					if pred.shape[-1] != true.shape[-1]:
						pred = np.tile(pred, [1, 1, int(true.shape[-1] / pred.shape[-1])])
					pred = test_data.inverse_transform(pred.reshape(shape[0] * shape[1], -1)).reshape(shape)
					true = test_data.inverse_transform(true.reshape(shape[0] * shape[1], -1)).reshape(shape)

				f_dim = -1 if self.args.features == 'MS' else 0
				pred = pred[:, :, f_dim:]
				true = true[:, :, f_dim:]

				preds.append(pred)
				trues.append(true)

				if i % 20 == 0:
					input_seq = batch_x.detach().cpu().numpy()
					if test_data.scale and self.args.inverse:
						shape = input_seq.shape
						input_seq = test_data.inverse_transform(input_seq.reshape(shape[0] * shape[1], -1)).reshape(shape)
					gt = np.concatenate((input_seq[0, :, -1], true[0, :, -1]), axis=0)
					pd = np.concatenate((input_seq[0, :, -1], pred[0, :, -1]), axis=0)
					visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

		preds = np.concatenate(preds, axis=0)
		trues = np.concatenate(trues, axis=0)
		print('test shape:', preds.shape, trues.shape)
		preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
		trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
		print('test shape:', preds.shape, trues.shape)

		folder_path = './results/' + setting + '/'
		if not os.path.exists(folder_path):
			os.makedirs(folder_path)

		metrics = metric(preds, trues)
		per_step = metric_per_step(preds, trues)
		print('mse:{}, mae:{}, wmape:{}, r2:{}'.format(
			metrics['mse'], metrics['mae'], metrics['wmape'], metrics['r2']))
		f = open("result_aurora_forecast.txt", 'a')
		f.write(setting + "  \n")
		f.write(', '.join('{}:{}'.format(k, v) for k, v in metrics.items()))
		f.write('\n\n')
		f.close()

		np.savetxt(folder_path + 'metrics.csv',
				   np.array(list(metrics.values()))[None, :],
				   delimiter=',',
				   header=','.join(metrics.keys()),
				   comments='')
		np.save(folder_path + 'metrics.npy', np.array(list(metrics.values())))

		step_header = 'horizon,' + ','.join(per_step.keys())
		step_table = np.column_stack(
			[np.arange(1, preds.shape[1] + 1)] + [per_step[k] for k in per_step]
		)
		np.savetxt(folder_path + 'metrics_per_step.csv', step_table,
				   delimiter=',', header=step_header, comments='',
				   fmt=['%d'] + ['%.6f'] * len(per_step))

		np.save(folder_path + 'pred.npy', preds)
		np.save(folder_path + 'true.npy', trues)

		if len(preds_all_samples) > 0:
			preds_all_samples = np.concatenate(preds_all_samples, axis=0)
			np.save(folder_path + 'pred_all_samples.npy', preds_all_samples)

		return
