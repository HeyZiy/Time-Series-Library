import torch
import torch.nn as nn
from einops import rearrange

from layers.Embed import PatchEmbedding
from layers.SelfAttention_Family import AttentionLayer, FullAttention, CausalGuidedAttention
from layers.masked_attention import get_mask_function

import torch.nn.functional as F

class HardConcreteMask(nn.Module):
    def __init__(self, shape, init_mean=0.2, beta=2/3, gamma=-0.1, zeta=1.1):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(shape) * init_mean)
        self.beta = beta
        self.gamma = gamma
        self.zeta = zeta

    def forward(self, training=True):
        if self.training and training:
            u = torch.rand_like(self.alpha)
            s = torch.sigmoid((torch.log(u) - torch.log(1 - u) + self.alpha) / self.beta)
        else:
            s = torch.sigmoid(self.alpha)
        stretch = s * (self.zeta - self.gamma) + self.gamma
        return torch.clamp(stretch, 0, 1)

    def l0_loss(self):
        threshold = -self.gamma / self.zeta  # > 0
        logits = (self.alpha - torch.log(torch.tensor(threshold))) / self.beta
        p = torch.sigmoid(logits)
        return p.sum()


class TwoStageAttentionLayer(nn.Module):
    def __init__(self, configs, d_model, n_heads, d_ff=None, dropout=0.1):
        super(TwoStageAttentionLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.x_attention = AttentionLayer(FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                                        output_attention=False), d_model, n_heads)
        self.cross_attention = AttentionLayer(CausalGuidedAttention(True, configs.factor, attention_dropout=configs.dropout,
                                                                    output_attention=False), d_model, n_heads)
        self.dim_receiver = AttentionLayer(FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                                         output_attention=False), d_model, n_heads)

        self.dropout = nn.Dropout(dropout)

        self.norm_dim1 = nn.LayerNorm(d_model)
        self.norm_dim2 = nn.LayerNorm(d_model)
        self.norm_time1 = nn.LayerNorm(d_model)
        self.norm_time2 = nn.LayerNorm(d_model)

        self.MLP_dim = nn.Sequential(nn.Linear(d_model, d_ff),
                                     nn.GELU(),
                                     nn.Linear(d_ff, d_model))
        self.MLP_time = nn.Sequential(nn.Linear(d_model, d_ff),
                                      nn.GELU(),
                                      nn.Linear(d_ff, d_model))
    def forward(self, x, ex, attn_mask=None, tau=None, delta=None):
        batch = x.shape[0]
        time_in = rearrange(x, 'b ts_d seg_num d_model -> (b seg_num) ts_d d_model')
        ex_in = rearrange(ex, 'b ts_d seg_num d_model -> (b seg_num) ts_d d_model')
        # 并行计算多个注意力
        x_enc, time_enc = torch.utils.checkpoint.checkpoint(
            lambda x, y, mask: (self.x_attention(x, x, x, mask)[0],
                                self.cross_attention(x, y, y, mask)[0]),
            time_in, ex_in, attn_mask
        )
        #(b ts_d) seg_num d_model
        dim_in = self.dropout(x_enc) + self.dropout(time_enc) + time_in
        dim_in = self.norm_dim1(dim_in)
        #(b ts_d) seg_num d_model
        dim_in = dim_in + self.dropout(self.MLP_dim(dim_in))
        # (b ts_d) seg_num d_model
        dim_in = self.norm_dim2(dim_in)
        #(b seg_num) ts_d d_model
        #发送的注意力信息
        dim_send = rearrange(dim_in, '(b seg_num) ts_d d_model -> (b ts_d) seg_num d_model', b=batch)
        dim_receive, attn = self.dim_receiver(dim_send, dim_send, dim_send, attn_mask=None, tau=None, delta=None)
        dim_enc = dim_send + self.dropout(dim_receive)
        dim_enc = self.norm_time1(dim_enc)
        dim_enc = dim_enc + self.dropout(self.MLP_time(dim_enc))
        dim_enc = self.norm_time2(dim_enc)

        final_out = rearrange(dim_enc, '(b ts_d) seg_num d_model -> b ts_d seg_num d_model', b=batch)
        return final_out, ex


class CrossBlock(nn.Module):
    def __init__(self, configs , d_model, n_heads, d_ff, depth, dropout):
        super(CrossBlock, self).__init__()
        self.encode_layers = nn.ModuleList()
        for i in range(depth):
            self.encode_layers.append(TwoStageAttentionLayer(configs, d_model, n_heads, d_ff, dropout))

    def forward(self, x, ex ,attn_mask=None, tau=None, delta=None):
        for layer in self.encode_layers:
            x, ex = layer(x, ex, attn_mask)
        final_x = torch.cat((ex, x), dim=1)
        return final_x

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.x_dim = 4
        self.ex_dim = configs.enc_in - 4
        self.aux_dim = configs.aux_dim
        self.cov_len = 9 #当前的延迟考虑两个小时
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        self.seg_num = int((self.seq_len - self.patch_len)/self.stride + 1)
        self.d_model = configs.d_model
        # Embedding
        if self.aux_dim != 0:
            self.weight = nn.Parameter(torch.randn(self.aux_dim, 1, self.x_dim, self.cov_len))
            self.gate = HardConcreteMask(self.weight.shape)
        self.enc_pos_embedding = nn.Parameter(torch.randn(1, configs.enc_in + self.aux_dim,
                                                          self.seg_num, configs.d_model))
        # Embedding
        self.enc_embedding = PatchEmbedding(configs.d_model, configs.patch_len, configs.stride, 0
                                            ,configs.dropout)
        self.pre_norm = nn.LayerNorm(configs.d_model)
        # Encoder
        self.encoder = CrossBlock(configs, configs.d_model, configs.n_heads, configs.d_ff, configs.e_layers,
                                  configs.dropout)
        self.mask = configs.mask
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(self.seg_num * self.d_model, self.d_model)
        self.dropout = nn.Dropout(configs.dropout)

        self.projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)

        self.mask_function = get_mask_function(self.mask, configs, configs.enc_in + self.aux_dim,
                                               list(range(-(self.aux_dim+self.x_dim), 0)))
        self.lambda_sparse = 0.001

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        batch, L, N = x_enc.shape
        if self.aux_dim != 0:
            x = x_enc[:,:,self.ex_dim:]
            # embedding
            ax= rearrange(x, 'b seq n -> b 1 n seq')
            cov_mask = self.gate(training=self.training)
            sparse_weight = self.weight * cov_mask
            ax = F.conv2d(ax, sparse_weight, padding=(0,self.cov_len//2))
            sparsity_loss = self.lambda_sparse * self.gate.l0_loss()
            ax = rearrange(ax, 'b n 1 seq -> b seq n')
            x_enc = torch.cat((x_enc, ax), dim=-1)
        else:
            sparsity_loss = 0
            cov_mask = torch.zeros(0)
        if self.mask != "no":
            granger_input = x_enc.unfold(1, self.patch_len, step=self.stride)
            granger_input = rearrange(granger_input, 'bs seg_num ts_d patch_len -> (bs seg_num) patch_len ts_d')
            channel_mask, granger_loss = self.mask_function(granger_input)
            variable_usage = 100 * torch.mean(channel_mask).detach().cpu().numpy()
        else:
            channel_mask = None
            granger_loss = 0
            variable_usage = 0
        enc_in, n_var = self.enc_embedding(x_enc.permute(0, 2, 1))
        enc_in = rearrange(enc_in, '(b d) seg_num d_model -> b d seg_num d_model', d = n_var)
        enc_in += self.enc_pos_embedding
        enc_in = self.pre_norm(enc_in) # bs ts_d seg_num patch_len

        enc_out = self.encoder(enc_in[:,self.ex_dim:],enc_in[:,:self.ex_dim],attn_mask=channel_mask)

        enc_out = self.flatten(enc_out)
        enc_out = self.linear(enc_out)
        enc_out = self.dropout(enc_out) # b ts_d d_model

        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]

        return dec_out , granger_loss+ sparsity_loss, (cov_mask.mean().item(), variable_usage)
