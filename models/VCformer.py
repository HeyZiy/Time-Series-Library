import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.KTD import KTDlayer
from layers.VCformer_Enc import Encoder, EncoderLayer
from layers.SelfAttention_Family import VarCorAttention, VarCorAttentionLayer
from layers.Embed import DataEmbeddingInverted
import numpy as np


class Model(nn.Module):
    """
    Paper link: https://arxiv.org/abs/2405.11470
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        # self.output_attention = configs.output_attention
        # Embedding

        self.enc_embedding = DataEmbeddingInverted(configs.seq_len, configs.d_model,configs.dropout)
        # Encoder

        self.encoder = Encoder(
            [
                EncoderLayer(
                    VarCorAttentionLayer(
                        VarCorAttention(configs, False, configs.factor, attention_dropout=configs.dropout,
                                        output_attention=False), configs.d_model, configs.n_heads),
                    KTDlayer(configs, configs.d_model, configs.snap_size,
                             configs.proj_dim, configs.hidden_dim, configs.hidden_layers),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for _ in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )

        # Decoder

        self.projection = nn.Linear(
            configs.d_model, configs.pred_len, bias=True)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        _, _, N = x_enc.shape

        # Embedding
        enc_out = self.enc_embedding(x_enc, x_mark_enc)

        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        # reshape enc_out[B,D,T] -> dec_out[B,T,D]
        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]
        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * \
            (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + \
            (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):

        dec_out= self.forecast(
            x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]  # [B, L, D]
