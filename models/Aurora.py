import torch
import torch.nn as nn


class Aurora(nn.Module):
	def __init__(self, args):
		super(Aurora, self).__init__()
		self.pred_len = args.pred_len
		from aurora import load_model
		self.aurora_model = load_model()
		self.aurora_model.eval()

		self.num_samples = args.num_samples
		self.inference_token_len = args.seq_len


	def generate(self, inputs):
		return self.aurora_model.generate(
			inputs=inputs,
			max_output_length=self.pred_len,
			num_samples=self.num_samples,
			inference_token_len=self.inference_token_len,
		)
