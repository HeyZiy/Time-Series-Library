from math import ceil

import torch
import torch.nn as nn
from einops import rearrange

from layers.Embed import PatchEmbedding
from layers.SelfAttention_Family import TwoStageAttentionLayer


class scale_block(nn.Module):
    def __init__(self, configs, d_model, n_heads, d_ff, depth, dropout,
                 seg_num=10, factor=10):
        super(scale_block, self).__init__()
        self.encode_layers = nn.ModuleList()
        for i in range(depth):
            self.encode_layers.append(TwoStageAttentionLayer(configs, seg_num, factor, d_model, n_heads,
                                                             d_ff, dropout))

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        _, ts_dim, _, _ = x.shape
        for layer in self.encode_layers:
            x = layer(x)
        return x, None

class Model(nn.Module):
    """
    Paper link: https://openreview.net/pdf?id=vSVLM2j9eie
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.enc_in = configs.enc_in
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.cov_len = 5 #当前的延迟考虑两个小时
        self.seg_len = 12
        self.win_size = 2

        # The padding operation to handle invisible sgemnet length
        self.pad_in_len = ceil(1.0 * configs.seq_len / self.seg_len) * self.seg_len
        self.pad_out_len = ceil(1.0 * configs.pred_len / self.seg_len) * self.seg_len
        self.seg_num = self.pad_in_len // self.seg_len
        self.d_model = configs.d_model

        # Embedding
        self.conv1 = nn.Conv2d(1, configs.enc_in, kernel_size=(4,self.cov_len), stride=1,
                                padding=(0,self.cov_len//2))
        self.enc_value_embedding = PatchEmbedding(configs.d_model, self.seg_len, self.seg_len, self.pad_in_len - configs.seq_len, 0)
        self.enc_pos_embedding = nn.Parameter(
            torch.randn(1, configs.enc_in*2, self.seg_num, configs.d_model))
        self.pre_norm = nn.LayerNorm(configs.d_model)

        # Encoder
        self.encoder = scale_block(configs, configs.d_model, configs.n_heads, configs.d_ff, configs.e_layers, configs.dropout,
                                   self.seg_num , configs.factor)
        # Decoder
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(self.seg_num * self.d_model, self.d_model)
        self.dropout = nn.Dropout(configs.dropout)

        self.projection = nn.Linear(configs.d_model, configs.seq_len, bias=True)

        # Aux fusion
        self.fc = nn.Linear(configs.enc_in * 2, configs.enc_in)
    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        batch, L, N = x_enc.shape
        # embedding
        x_enc_c = rearrange(x_enc, 'b seq n -> b 1 n seq')
        x_enc_c = self.conv1(x_enc_c)
        x_enc_c = rearrange(x_enc_c, 'b n 1 seq -> b seq n')
        x_enc = torch.cat((x_enc, x_enc_c), dim=-1)
        x_enc = rearrange(x_enc, 'b seq n -> b n seq')
        x_enc, n_vars = self.enc_value_embedding(x_enc)
        x_enc = rearrange(x_enc, '(b d) seg_num d_model -> b d seg_num d_model', d = n_vars)
        x_enc += self.enc_pos_embedding
        x_enc = self.pre_norm(x_enc)
        enc_out, attns = self.encoder(x_enc)

        enc_out = self.flatten(enc_out)
        enc_out = self.linear(enc_out)
        enc_out = self.dropout(enc_out) # b ts_d d_model

        dec_out = self.projection(enc_out).permute(0, 2, 1)


        # dec_out = self.fc(dec_out) + dec_out[:,:,:n_vars//2]
        return dec_out[:,:,:n_vars//2]

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]  # [B, L, D]

"""CNN作为全连接。参考了CATS的思路，有一点效果"""
# import torch
# from einops import rearrange
# from torch import nn
#
# from layers.SelfAttention_Family import FullAttention, AttentionLayer
# from layers.Transformer_EncDec import Encoder, EncoderLayer
# from layers.Embed import PositionalEmbedding, PatchEmbedding
# from utils.masking import AtteMask
#
#
# class Transpose(nn.Module):
#     def __init__(self, *dims, contiguous=False):
#         super().__init__()
#         self.dims, self.contiguous = dims, contiguous
#     def forward(self, x):
#         if self.contiguous: return x.transpose(*self.dims).contiguous()
#         else: return x.transpose(*self.dims)
#
#
# class FlattenHead(nn.Module):
#     def __init__(self, n_vars, nf, target_window, head_dropout=0):
#         super().__init__()
#         self.n_vars = n_vars
#         self.flatten = nn.Flatten(start_dim=-2)
#         self.linear = nn.Linear(nf, target_window)
#         self.dropout = nn.Dropout(head_dropout)
#
#     def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
#         x = self.flatten(x)
#         x = self.linear(x)
#         x = self.dropout(x)
#         return x
# ### 全连接掩码，不太行
# # class PatchFCEmbedding(nn.Module):
# #     def __init__(self, configs):
# #         super(PatchFCEmbedding, self).__init__()
# #         # Patching
# #         self.patch_len = configs.patch_len
# #         self.stride = configs.stride
# #         self.padding_patch_layer = nn.ReplicationPad1d((0, 0))
# #         self.d_model = configs.d_model // configs.patch_len
# #
# #         # Backbone, Input encoding: projection of feature vectors onto a d-dim vector space
# #         self.value_embedding = nn.Linear(1, self.d_model, bias=False)
# #
# #         # Positional embedding
# #         self.position_mask = nn.Parameter(torch.zeros(configs.enc_in * configs.patch_len, configs.enc_in * configs.patch_len))
# #         self.position_embedding = PositionalEmbedding(self.d_model)
# #
# #         # encoder as embedding
# #         self.embedding = Encoder(
# #             [
# #                 EncoderLayer(
# #                     AttentionLayer(
# #                         FullAttention(True, configs.factor, attention_dropout=configs.dropout,
# #                                       output_attention=False), self.d_model, configs.n_heads),
# #                     self.d_model,
# #                     configs.d_ff,
# #                     dropout=configs.dropout,
# #                     activation=configs.activation
# #                 ) for l in range(configs.e_layers)
# #             ],
# #         )
# #         # Residual dropout
# #         self.dropout = nn.Dropout(configs.dropout)
# #
# #     def forward(self, x):
# #         # do patching
# #         x = self.padding_patch_layer(x)
# #         n_vars = x.shape[1]
# #         # Input encoding
# #         x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride) # B, N, Seg , PatchLen
# #         seq_num = x.shape[2]
# #         x = nn.functional.relu(self.value_embedding(x.unsqueeze(-1))) # B, N, Seg , PatchLen, d_model
# #         mask = AtteMask(x.shape[0], self.position_mask)
# #         x = rearrange(x, 'b n seg_num patch_len d_model -> (b seg_num) (n patch_len) d_model')
# #         x = x +self.position_embedding(x)
# #         # Input encoding
# #         x,_ = self.embedding(x,mask)
# #         x = rearrange(x, '(b seg_num) (n patch_len) d_model -> (b n) seg_num (patch_len d_model)',
# #                       patch_len=self.patch_len,seg_num=seq_num)
# #         return self.dropout(x), n_vars
#
# class Model(nn.Module):
#     """
#     Paper link: https://arxiv.org/pdf/2211.14730.pdf
#     """
#
#     def __init__(self, configs):
#         """
#         patch_len: int, patch len for patch_embedding
#         stride: int, stride for patch_embedding
#         """
#         super().__init__()
#         self.seq_len = configs.seq_len
#         self.pred_len = configs.pred_len
#         self.cov_len = 5 #当前的延迟考虑两个小时
#         padding = configs.stride
#
#         # patching and embedding
#         self.conv1 = nn.Conv2d(1, configs.enc_in, kernel_size=(4,self.cov_len), stride=1,
#                                padding=(0,self.cov_len//2))
#         self.patch_embedding = PatchEmbedding(
#             configs.d_model, configs.patch_len, configs.stride, padding, configs.dropout)
#
#         # Encoder
#         self.encoder = Encoder(
#             [
#                 EncoderLayer(
#                     AttentionLayer(
#                         FullAttention(False, configs.factor, attention_dropout=configs.dropout,
#                                       output_attention=False), configs.d_model, configs.n_heads),
#                     configs.d_model,
#                     configs.d_ff,
#                     dropout=configs.dropout,
#                     activation=configs.activation
#                 ) for l in range(configs.e_layers)
#             ],
#             norm_layer=nn.Sequential(Transpose(1,2), nn.BatchNorm1d(configs.d_model), Transpose(1,2))
#         )
#
#         # Prediction Head
#         self.head_nf = configs.d_model * \
#                        int((configs.seq_len - configs.patch_len) / configs.stride + 2)
#         self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len,
#                                 head_dropout=configs.dropout)
#
#         # Aux fusion
#         self.fc = nn.Linear(configs.enc_in * 2, configs.enc_in)
#
#     def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
#         # Normalization from Non-stationary Transformer
#         means = x_enc.mean(1, keepdim=True).detach()
#         x_enc = x_enc - means
#         stdev = torch.sqrt(
#             torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
#         x_enc /= stdev
#
#         # do patching and embedding
#         x_enc_c = rearrange(x_enc, 'b seq n -> b 1 n seq')
#         x_enc_c = self.conv1(x_enc_c)
#         x_enc_c = rearrange(x_enc_c, 'b n 1 seq -> b seq n')
#         x_enc = torch.cat((x_enc, x_enc_c), dim=-1)
#         x_enc = rearrange(x_enc, 'b seq n -> b n seq')
#         # u: [bs * nvars x patch_num x d_model]
#         enc_out, n_vars = self.patch_embedding(x_enc)
#
#         # Encoder
#         # z: [bs * nvars x patch_num x d_model]
#         enc_out, attns = self.encoder(enc_out)
#         # z: [bs x nvars x patch_num x d_model]
#         enc_out = torch.reshape(
#             enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
#         # z: [bs x nvars x d_model x patch_num]
#         enc_out = enc_out.permute(0, 1, 3, 2)
#
#         # Decoder
#         dec_out = self.head(enc_out)  # z: [bs x nvars x target_window]
#         dec_out = dec_out.permute(0, 2, 1)
#
#         dec_out = self.fc(dec_out) + dec_out[:,:,:n_vars//2]
#
#         # De-Normalization from Non-stationary Transformer
#         dec_out = dec_out * \
#                   (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
#         dec_out = dec_out + \
#                   (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
#         return dec_out
#
#     def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
#         dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
#         return dec_out[:, -self.pred_len:, :]  # [B, L, D]
