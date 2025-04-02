from math import ceil

import torch
import torch.nn as nn
from einops import rearrange,repeat
import numpy as np
from scipy.stats import f

from layers.Embed import PatchEmbedding
from layers.SelfAttention_Family import AttentionLayer, FullAttention

def create_lagged_matrix(arr, max_lag):
    bs, seq_len = arr.shape
    lagged = []
    for l in range(1, max_lag + 1):
        lagged.append(arr[:, max_lag-l:-l])
    return np.stack(lagged, axis=-1)

def GrangerCausalityTest(source,target, lag=4, significance_level=0.2, epo=0.0001):
    """
    输入:
        x_enc: 三维数组 (batch_size, n_vars, seq_len)
        lag: 滞后阶数
        significance_level: 显著性水平
    输出:
        granger_results: 二维数组 (batch_size, n_vars - 1)，表示每个批次中其他特征是否是目标特征的格兰杰因
    """
    bs, N_s, L = source.shape  # batch_size, n_vars, seq_len
    N_t = target.shape[1]
    all_result = np.ones((bs, N_s, N_t))
    for i in range(N_s):
        y = source[:,i,:]
        Y_lagged = create_lagged_matrix(y, lag)  # (bs, L-lag, lag)
        for j in range(N_t):
            if i == j:
                continue  # 跳过自身因果
            x = target[:,j,:]
            # 获取滞后数据
            X_lagged = create_lagged_matrix(x, lag)  # (bs, L-lag, lag)
            Y_now = y[:, lag:]  # (bs, L - lag)

            X_with_all = np.concatenate([X_lagged, Y_lagged], axis=-1) # (bs, L-lag, 2*lag)

            granger_results = np.zeros(bs)
            for b in range(bs):
                # 最小二乘回归
                beta_with_all, _, _, _ = np.linalg.lstsq(X_with_all[b], Y_now[b], rcond=None)
                beta_without_all, _, _, _ = np.linalg.lstsq(Y_lagged[b], Y_now[b], rcond=None)
                y_pred_with_all = X_with_all[b] @ beta_with_all
                y_pred_without_all = Y_lagged[b] @ beta_without_all
                RSS_with_all = np.sum((Y_now[b] - y_pred_with_all) ** 2)
                RSS_without_all = np.sum((Y_now[b] - y_pred_without_all) ** 2)
                # F统计量和p值
                df1 = lag
                df2 = len(Y_now[b]) - 2 * lag - 1
                f_statistic = ((RSS_without_all - RSS_with_all) / df1) / (RSS_with_all / df2)
                p_value = 1 - f.cdf(f_statistic, df1, df2)
                granger_results[b] = (p_value < significance_level)
                # print(i,j,p_value < significance_level)
            all_result[:, i,j] = granger_results

    return all_result


class TwoStageAttentionLayer(nn.Module):
    def __init__(self, configs,
                 seg_num, factor, d_model, n_heads, d_ff=None, dropout=0.1):
        super(TwoStageAttentionLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.time_attention = AttentionLayer(FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                                           output_attention=False), d_model, n_heads)
        self.ex_attention = AttentionLayer(FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                                           output_attention=False), d_model, n_heads)
        self.dim_sender = AttentionLayer(FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                                       output_attention=False), d_model, n_heads)
        self.dim_receiver = AttentionLayer(FullAttention(True, configs.factor, attention_dropout=configs.dropout,
                                                         output_attention=False), d_model, n_heads)
        self.router = nn.Parameter(torch.randn(seg_num, factor, d_model))

        self.dropout = nn.Dropout(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)
        self.norm_ex1 = nn.LayerNorm(d_model)
        self.norm_ex2 = nn.LayerNorm(d_model)

        self.MLP1 = nn.Sequential(nn.Linear(d_model, d_ff),
                                  nn.GELU(),
                                  nn.Linear(d_ff, d_model))
        self.MLP2 = nn.Sequential(nn.Linear(d_model, d_ff),
                                  nn.GELU(),
                                  nn.Linear(d_ff, d_model))
        self.MLP_ex = nn.Sequential(nn.Linear(d_model, d_ff),
                                  nn.GELU(),
                                  nn.Linear(d_ff, d_model))
    def forward(self, x, ex, attn_mask=None, tau=None, delta=None):
        # Cross ex Stage: Directly apply MSA to each dimension
        batch = x.shape[0]
        ex_in = rearrange(ex, 'b ts_d seg_num d_model -> (b ts_d) seg_num d_model')
        ex_enc, attn = self.ex_attention(ex_in, ex_in, ex_in, attn_mask=None, tau=None, delta=None)
        ex_in = ex_in + self.dropout(ex_enc)
        ex_in = self.norm_ex1(ex_in)
        ex_in = ex_in + self.dropout(self.MLP_ex(ex_in))
        ex_in = self.norm_ex2(ex_in)
        # Cross Time Stage: Directly apply MSA to each dimension
        time_in = rearrange(x, 'b ts_d seg_num d_model -> (b ts_d) seg_num d_model')
        time_enc, attn = self.time_attention(time_in, time_in, time_in, attn_mask=None, tau=None, delta=None)
        dim_in = time_in + self.dropout(time_enc)
        dim_in = self.norm1(dim_in)
        dim_in = dim_in + self.dropout(self.MLP1(dim_in))
        dim_in = self.norm2(dim_in)

        # Cross Dimension Stage: use a small set of learnable vectors to aggregate and distribute messages to build the D-to-D connection
        dim_send = rearrange(dim_in, '(b ts_d) seg_num d_model -> (b seg_num) ts_d d_model', b=batch)
        ex_router = rearrange(ex_in, '(b ts_d) seg_num d_model -> (b seg_num) ts_d d_model', b=batch)
        batch_router = repeat(self.router, 'seg_num factor d_model -> (repeat seg_num) factor d_model', repeat=batch)
        dim_buffer, attn = self.dim_sender(ex_router+batch_router, dim_send, dim_send, attn_mask=None, tau=None, delta=None)
        dim_receive, attn = self.dim_receiver(dim_send, dim_buffer, dim_buffer, attn_mask, tau=None, delta=None)

        dim_enc = dim_send + self.dropout(dim_receive)
        dim_enc = self.norm3(dim_enc)
        dim_enc = dim_enc + self.dropout(self.MLP2(dim_enc))
        dim_enc = self.norm4(dim_enc)
        final_out = rearrange(dim_enc, '(b seg_num) ts_d d_model -> b ts_d seg_num d_model', b=batch)
        ex_out = rearrange(ex_in, '(b ts_d) seg_num d_model -> b ts_d seg_num d_model', b=batch)
        return final_out, ex_out

class scale_block(nn.Module):
    def __init__(self, configs, d_model, n_heads, d_ff, depth, dropout,
                 seg_num=10, factor=10):
        super(scale_block, self).__init__()
        self.encode_layers = nn.ModuleList()
        for i in range(depth):
            self.encode_layers.append(TwoStageAttentionLayer(configs, seg_num, factor, d_model, n_heads,
                                                             d_ff, dropout))

    def forward(self, x, ex, attn_mask=None, tau=None, delta=None):
        for layer in self.encode_layers:
            x, ex = layer(x, ex, attn_mask)
        final_x = torch.cat((x, ex), dim=1)
        return final_x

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
        # 区分外生变量维度和客流维度(前面是外生变量维度)
        self.ex_dim = 5
        self.mask = 'granger'
        self.x_dim = configs.enc_in - self.ex_dim
        assert self.x_dim > 0

        # The padding operation to handle invisible sgemnet length
        self.pad_in_len = ceil(1.0 * configs.seq_len / self.seg_len) * self.seg_len
        self.pad_out_len = ceil(1.0 * configs.pred_len / self.seg_len) * self.seg_len
        self.seg_num = self.pad_in_len // self.seg_len
        self.d_model = configs.d_model

        # Embedding
        self.conv1 = nn.Conv2d(1, self.x_dim, kernel_size=(4,self.cov_len), stride=1,
                                padding=(0,self.cov_len//2))
        self.enc_value_embedding = PatchEmbedding(configs.d_model, self.seg_len, self.seg_len, self.pad_in_len - configs.seq_len, 0)
        self.enc_pos_embedding = nn.Parameter(
            torch.randn(1, configs.enc_in*2 - self.ex_dim, self.seg_num, configs.d_model))
        self.pre_norm = nn.LayerNorm(configs.d_model)

        # Encoder
        self.encoder = scale_block(configs, configs.d_model, configs.n_heads, configs.d_ff, configs.e_layers, configs.dropout,
                                   self.seg_num , self.ex_dim)
        # Decoder
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(self.seg_num * self.d_model, self.d_model)
        self.dropout = nn.Dropout(configs.dropout)

        self.projection = nn.Linear(configs.d_model, configs.seq_len, bias=True)

    def forecast(self, x, x_mark_enc, x_dec, x_mark_dec):
        channel_mask = None
        batch, L, N = x.shape
        ex_enc = x[:,:,:self.ex_dim]
        x_enc = x[:,:,self.ex_dim:]
        if self.mask == 'granger':
            s = rearrange(x_enc, 'b d n -> b n d')
            t = rearrange(ex_enc, 'b d n -> b n d')
            channel_mask = GrangerCausalityTest(s.detach().cpu().numpy(),t.detach().cpu().numpy())
            channel_mask = torch.from_numpy(channel_mask).float().to(x.device)
            channel_mask = channel_mask.unsqueeze(1)
            channel_mask = repeat(channel_mask, 'b 1 n d -> b (1 seg_num) (repeat n) d',repeat=2,seg_num=self.seg_num)
            channel_mask = rearrange(channel_mask, 'b seg_num repeat_n d -> (b seg_num) 1 repeat_n d')
        ex_enc = x[:,:,:self.ex_dim]
        x_enc = x[:,:,self.ex_dim:]
        # embedding
        x_enc_c = rearrange(x_enc, 'b seq n -> b 1 n seq')
        x_enc_c = self.conv1(x_enc_c)
        x_enc_c = rearrange(x_enc_c, 'b n 1 seq -> b seq n')
        x = torch.cat((ex_enc, x_enc, x_enc_c), dim=-1)
        x = rearrange(x, 'b seq n -> b n seq')
        x, n_vars = self.enc_value_embedding(x)
        x = rearrange(x, '(b d) seg_num d_model -> b d seg_num d_model', d = n_vars)
        x += self.enc_pos_embedding
        x = self.pre_norm(x)
        # encoder x:b d seg_num d_model
        enc_out = self.encoder(x[:,self.ex_dim:],x[:,:self.ex_dim], channel_mask)

        enc_out = self.flatten(enc_out)
        enc_out = self.linear(enc_out)
        enc_out = self.dropout(enc_out) # b ts_d d_model

        dec_out = self.projection(enc_out).permute(0, 2, 1)


        # dec_out = self.fc(dec_out) + dec_out[:,:,:n_vars//2]
        return dec_out[:,:,:n_vars-self.x_dim]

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
