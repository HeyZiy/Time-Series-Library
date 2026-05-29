import os

import torch
import torch.nn as nn


def _build_aurora_from_local(ckpt_path: str):
	"""Instantiate AuroraForPrediction from a local weight file (no HF Hub call)."""
	from aurora.modeling_aurora import AuroraForPrediction
	from aurora.configuration_aurora import AuroraConfig
	from aurora.utils.path_utils import get_package_file_path

	config_path = get_package_file_path("config.json")
	config = AuroraConfig.from_json_file(config_path)
	model = AuroraForPrediction(config)

	if ckpt_path.endswith(".safetensors"):
		from safetensors.torch import load_file as safetensors_load_file
		weights = safetensors_load_file(ckpt_path, device="cpu")
	else:
		weights = torch.load(ckpt_path, map_location="cpu")
	model.load_state_dict(weights, strict=False)
	model.eval()
	return model


class Aurora(nn.Module):
	"""Wrap aurora-model so it fits TSLib's [B, L, C] convention.

	Channel-independent multivariate: reshape (B, L, C) -> (B*C, L), run the
	underlying univariate generator once, then fold C back. Truly univariate
	inputs (C=1) take the same path with no extra cost.
	"""

	def __init__(self, args):
		super().__init__()
		self.pred_len = args.pred_len
		self.num_samples = getattr(args, 'num_samples', 1)
		self.inference_token_len = getattr(args, 'inference_token_len', 48)

		ckpt_path = getattr(args, 'aurora_ckpt', None) or os.environ.get('AURORA_CKPT')
		if ckpt_path:
			ckpt_path = os.path.expanduser(ckpt_path)
			if os.path.isdir(ckpt_path):
				ckpt_path = os.path.join(ckpt_path, "model.safetensors")
			if not os.path.isfile(ckpt_path):
				raise FileNotFoundError(f"Aurora ckpt not found: {ckpt_path}")
			print(f"[Aurora] loading local ckpt: {ckpt_path}")
			self.aurora_model = _build_aurora_from_local(ckpt_path)
		else:
			from aurora import load_model
			self.aurora_model = load_model()
		self.aurora_model.eval()

	def generate(self, inputs, **kwargs):
		"""inputs: [B, L, C] or [B, L]. Returns [B, pred_len, C] (mean over samples)."""
		squeezed = False
		if inputs.dim() == 2:
			inputs = inputs.unsqueeze(-1)
			squeezed = True
		assert inputs.dim() == 3, f"expect [B, L, C] or [B, L], got {tuple(inputs.shape)}"

		B, L, C = inputs.shape
		flat = inputs.permute(0, 2, 1).reshape(B * C, L)  # (B*C, L)

		out = self.aurora_model.generate(
			inputs=flat,
			max_output_length=self.pred_len,
			num_samples=self.num_samples,
			inference_token_len=self.inference_token_len,
			**kwargs,
		)  # (B*C, num_samples, pred_len)
		out = out.mean(dim=1)  # (B*C, pred_len)
		out = out.reshape(B, C, self.pred_len).permute(0, 2, 1).contiguous()  # (B, pred_len, C)

		if squeezed:
			out = out.squeeze(-1)
		return out
