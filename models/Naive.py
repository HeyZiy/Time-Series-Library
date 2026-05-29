import torch
import torch.nn as nn


class Model(nn.Module):
	"""Non-learning baselines exposed as a TSLib forecasting model.

	Strategies (set via configs.naive_strategy):
		- "last"          : repeat the last lookback step for the whole horizon (Persistence)
		- "mean"          : repeat the lookback mean
		- "season"        : seasonal naive — copy the values that were season_len steps before now
		- "season_mean"   : average of the last `season_k` seasons at the matching phase (HA-like)

	`season_len` is in steps (e.g. for 30-min data: 48 = daily, 336 = weekly).
	`season_k`   is how many past seasons to average for season_mean.

	Channel-independent: shape preserved [B, L, C] -> [B, pred_len, C].
	The lookback window the model sees is `seq_len`; for "season" / "season_mean"
	the user MUST set seq_len >= season_len * season_k, otherwise we fall back to
	the last available phase.
	"""

	def __init__(self, configs):
		super().__init__()
		self.task_name = configs.task_name
		self.seq_len = configs.seq_len
		self.pred_len = configs.pred_len
		self.strategy = getattr(configs, 'naive_strategy', 'season')
		self.season_len = getattr(configs, 'season_len', 48)
		self.season_k = max(1, int(getattr(configs, 'season_k', 1)))
		# A dummy parameter so optim/EarlyStopping/state_dict don't choke.
		self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

	def _persistence(self, x_enc):
		# x_enc: [B, L, C] -> repeat last step
		last = x_enc[:, -1:, :]
		return last.expand(-1, self.pred_len, -1).clone()

	def _mean(self, x_enc):
		mean = x_enc.mean(dim=1, keepdim=True)
		return mean.expand(-1, self.pred_len, -1).clone()

	def _season(self, x_enc, k=1):
		B, L, C = x_enc.shape
		s = self.season_len
		# How many full seasons does the lookback contain?
		n_avail = L // s
		if n_avail < 1:
			# lookback shorter than one season — degrade to persistence
			return self._persistence(x_enc)
		k = min(k, n_avail)

		# For each future step t (0..pred_len-1), the "matching phase" k seasons ago is:
		#   x_enc[:, L - s*j + (t mod s), :]   for j in 1..k, but only when (t mod s) < s
		# We build it by tiling and slicing.
		# Take the last k*s values, reshape to (B, k, s, C), then index along s by phase.
		tail = x_enc[:, -k * s:, :].reshape(B, k, s, C)  # (B, k, s, C)
		# Phase index for each future step
		idx = torch.arange(self.pred_len, device=x_enc.device) % s  # (pred_len,)
		# gathered: (B, k, pred_len, C)
		gathered = tail[:, :, idx, :]
		# average across the k seasons (k=1 → just that season)
		return gathered.mean(dim=1)

	def forecast(self, x_enc):
		s = self.strategy
		if s == 'last':
			return self._persistence(x_enc)
		if s == 'mean':
			return self._mean(x_enc)
		if s == 'season':
			return self._season(x_enc, k=1)
		if s == 'season_mean':
			return self._season(x_enc, k=self.season_k)
		raise ValueError(f"Unknown naive_strategy: {s}")

	def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
		if self.task_name in ('long_term_forecast', 'short_term_forecast'):
			return self.forecast(x_enc)  # [B, pred_len, C]
		raise NotImplementedError(f"Naive model only supports forecasting, got task: {self.task_name}")
