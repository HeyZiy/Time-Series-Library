import torch
import torch.nn as nn
from einops import rearrange

from layers.Crossformer_EncDec import MyScaleBlock, CrossEncoder
from layers.Embed import MyDataEmbeddingInverted
from layers.masked_attention import granger_causality, GrangerCausalityTest


class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        # self.mask = 'granger'
        # self.mask = None
        self.mask = "zero"
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        self.seg_num = int((self.seq_len - self.patch_len)/self.stride + 1)
        # Embedding
        self.enc_embedding = MyDataEmbeddingInverted(configs.enc_in, configs.seq_len, configs.d_model, configs.patch_len
                                                     , configs.stride, configs.embed, configs.freq, configs.dropout)
        configs.enc_in += 4
        # Encoder
        self.encoder = CrossEncoder(
            [
                MyScaleBlock(configs, self.seg_num, configs.d_model, configs.n_heads, configs.d_ff, 1, configs.dropout, configs.factor
                             ) for _ in range(configs.e_layers)
            ]
        )
        # Decoder

        self.projection = nn.Linear(configs.d_model, configs.seq_len, bias=True)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        _, L, N = x_enc.shape
        changed_input = torch.cat([x_enc, x_mark_enc], 2)
        changed_input = rearrange(changed_input, 'b d n -> b n d')
        channel_mask = None
        if self.mask == 'granger':
            channel_mask = GrangerCausalityTest(changed_input.detach().cpu().numpy())
            channel_mask = torch.from_numpy(channel_mask).to(x_enc.device)
            channel_mask = channel_mask.unsqueeze(1)
        elif self.mask == 'zero':
            channel_mask = torch.eye(changed_input.shape[1], changed_input.shape[1],dtype=torch.bool).to(x_enc.device)
            channel_mask = channel_mask.unsqueeze(0).unsqueeze(0)

        enc_out_dim, enc_out_time = self.enc_embedding(x_enc, x_mark_enc)

        enc_out, attns = self.encoder(enc_out_dim, enc_out_time, channel_mask, attn_mask=None)

        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]

        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]  # [B, L, D]
