# 250926当前模型：spasemax激活函数，但实际上不好用
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from layers.SelfAttention_Family import AttentionLayer, FullAttention, MaskAttention
from layers.Transformer_EncDec import Encoder, EncoderLayer, CrossEncoder, CrossEncoderLayer
from layers.masked_attention import get_mask_function


class PatchEmbeddingIndividual(nn.Module):
    """改成通道独立的patching"""
    def __init__(self, d_model, patch_len, stride, padding, dropout, var_num = 1):
        super(PatchEmbeddingIndividual, self).__init__()
        # Patching
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        self.multi_var = True if var_num != 1 else False
        # Value embedding, 这种设定不需要分类讨论
        self.value_embedding = nn.ModuleList()
        for i in range(var_num):
            self.value_embedding.append(nn.Linear(patch_len, d_model, bias=False))


        # Residual dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # do patching
        n_vars = x.shape[1]
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # Input encoding
        if self.multi_var:
            out = []
            for i in range(n_vars):
                out.append(self.value_embedding[i](x[:, i]))
            x = torch.stack(out, dim=1)
        else:
            x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
            x = self.value_embedding[0](x)
        return self.dropout(x), n_vars


class TwoStageAttentionLayer(nn.Module):
    def __init__(self, configs):
        super(TwoStageAttentionLayer, self).__init__()

        self.encoder = CrossEncoder(
            [
                CrossEncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False),
                        configs.d_model, configs.n_heads),
                    AttentionLayer(
                        MaskAttention(True, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=True),
                        configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )],
        )
        self.time_attention =  Encoder(
            [EncoderLayer(AttentionLayer(
                FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                              output_attention=False), configs.d_model, configs.n_heads),
                configs.d_model,
                configs.d_ff,
                dropout=configs.dropout,
                activation=configs.activation)],
        )
        self.ex_time_attention =  Encoder(
            [EncoderLayer(AttentionLayer(
                FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                              output_attention=False), configs.d_model, configs.n_heads),
                configs.d_model,
                configs.d_ff,
                dropout=configs.dropout,
                activation=configs.activation)],
        )

    def forward(self, x, ex, attn_mask=None):
        batch = x.shape[0]
        time_in = rearrange(x, 'b ts_d seg_num d_model -> (b seg_num) ts_d d_model')
        ex_in = rearrange(ex, 'b ts_d seg_num d_model -> (b seg_num) ts_d d_model')

        dim_in, _, attns = self.encoder(time_in, ex_in, cross_mask=attn_mask, tau=None, delta=None)
        A = attns[-1]

        dim_send = rearrange(dim_in, '(b seg_num) ts_d d_model -> (b ts_d) seg_num d_model', b=batch)
        dim_receive= self.time_attention(dim_send, attn_mask=None, tau=None, delta=None)[0]

        ex_dim_send = rearrange(ex_in, '(b seg_num) ts_d d_model -> (b ts_d) seg_num d_model', b=batch)
        ex_dim_receive = self.ex_time_attention(ex_dim_send, attn_mask=None, tau=None, delta=None)[0]

        final_out = rearrange(dim_receive, '(b ts_d) seg_num d_model -> b ts_d seg_num d_model', b=batch)
        ex = rearrange(ex_dim_receive, '(b ts_d) seg_num d_model -> b ts_d seg_num d_model', b=batch)
        return final_out, ex, A


class Sparsemax(nn.Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, input):
        # 排序
        input_sorted, _ = torch.sort(input, descending=True, dim=self.dim)

        # 累积和
        cssv = input_sorted.cumsum(dim=self.dim)

        # 判断阈值
        rhos = torch.arange(1, input.size(self.dim)+1, device=input.device, dtype=input.dtype)
        rhos = rhos.view([1]*(-self.dim-1) + [-1]) if self.dim != -1 else rhos

        cond = 1 + rhos * input_sorted > cssv
        k = cond.sum(dim=self.dim, keepdim=True)

        # τ（阈值）
        cssv_k = cssv.gather(self.dim, k-1)
        tau = (cssv_k - 1) / k.to(input.dtype)

        # 计算 sparsemax 输出
        output = torch.clamp(input - tau, min=0)
        return output


class AdaptiveDelayConv(nn.Module):
    """
    机场客流转移延迟建模模块
    核心思想: out客流 = Σ(delay_weight * 历史A客流)
    建模乘客从到达到离开机场的延迟转移过程
    """
    def __init__(self, aux_dim, x_dim, cov_len, delay_prior=None, is_training =True):
        super().__init__()
        self.aux_dim = aux_dim  # 辅助特征维度(如延迟变量)
        self.x_dim = x_dim      # 主要客流特征维度 [A, D, in, out]
        self.cov_len = cov_len  # 延迟窗口长度(建模最大延迟时间)

        # 延迟权重初始化: 融合业务先验知识
        if delay_prior is None:
            self.delay_weights = nn.Parameter(torch.empty(aux_dim, x_dim, cov_len))
            # 使用正态分布初始化，中心偏向较短延迟
            nn.init.normal_(self.delay_weights, mean=0, std=0.1)
            # 给较短延迟更大的初始权重(符合大部分乘客快速通过的现实)
            with torch.no_grad():
                for i in range(cov_len):
                    # 指数衰减：延迟越长，权重越小
                    delay_factor = torch.exp(-torch.tensor(i / 3.0))
                    self.delay_weights[:, :, i] *= delay_factor
        else:
            self.delay_weights = nn.Parameter(delay_prior.view(aux_dim, x_dim, cov_len))

        # 客流转移重要性建模
        # 如果x_dim==4，则使用特定的业务逻辑先验，否则使用均匀初始化
        if x_dim == 4:
            init_importance = torch.tensor([
                [1.0],  # A→out
                [0.1],  # D→in
                [0.3],  # in→buffer
                [0.2]   # out→persistence
            ], dtype=torch.float32)
        else:
            init_importance = torch.ones((x_dim, 1), dtype=torch.float32) * 0.5
            
        self.flow_importance = nn.Parameter(init_importance)

        self.sparsemax = Sparsemax(dim=-1)

        self.is_training = is_training

    def forward(self, x):
        """
        Args:
            x: [batch, seq_len, x_dim] 客流数据 [A, D, in, out]
        Returns:
            延迟转移后的辅助特征 [batch, seq_len, aux_dim]
        """
        # Step 1: 应用客流重要性权重
        # 基于业务逻辑加权不同类型的客流
        flow_weighted_x = x * torch.sigmoid(self.flow_importance).T  # [B, T, 4]

        # Step 2: 计算稀疏延迟权重
        # 使用sparsemax确保只有关键延迟时间点有权重
        sparse_delay_weights = self.sparsemax(self.delay_weights)  # [aux_dim, x_dim, cov_len]

        # Step 3: 对每个辅助特征和源特征对应用一维卷积
        batch_size, seq_len, _ = flow_weighted_x.shape
        delayed_features = torch.zeros(batch_size, seq_len, self.aux_dim, device=x.device)

        for aux_idx in range(self.aux_dim):
            for src_idx in range(self.x_dim):
                # 获取当前源特征的时间序列: [batch, seq_len]
                src_series = flow_weighted_x[:, :, src_idx]

                # 获取对应的延迟权重: [cov_len]
                delay_kernel = sparse_delay_weights[aux_idx, src_idx, :]

                # 应用一维卷积: 建模 src(t-k) -> aux(t) 的延迟转移
                # [batch, 1, seq_len] conv1d [1, 1, cov_len] -> [batch, 1, seq_len]
                src_series_expanded = src_series.unsqueeze(1)  # [batch, 1, seq_len]
                delay_kernel_expanded = delay_kernel.view(1, 1, -1)  # [1, 1, cov_len]

                # 为保持长度且仅使用过去信息，进行左侧填充
                src_series_padded = F.pad(src_series_expanded, (self.cov_len - 1, 0))
                delayed_contrib = F.conv1d(
                    src_series_padded,
                    delay_kernel_expanded,
                    padding=0
                ).squeeze(1)  # [batch, seq_len]

                # 累加到对应的辅助特征
                delayed_features[:, :, aux_idx] += delayed_contrib

        # 可选: 保存权重用于分析延迟模式
        if self.is_training == 0:
            import os
            os.makedirs("plot_data", exist_ok=True)
            torch.save(sparse_delay_weights, 'plot_data/delay_patterns_1d.pt')
            torch.save(torch.sigmoid(self.flow_importance).T, 'plot_data/flow_importance.pt')

        return delayed_features


class Model(nn.Module):
    """
    iCross: 机场客流预测模型
    核心创新: 客流转移延迟建模 + 双阶段注意力机制

    业务场景: 预测机场出口客流(out)
    关键假设: out客流主要来源于延迟的到达客流(A)
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        # 客流特征定义
        self.x_dim = 4                    # 主要客流: [A, D, in, out]
        self.ex_dim = configs.enc_in - 4  # 其他特征: 天气、时间等
        self.aux_dim = configs.aux_dim    # 延迟建模维度
        self.cov_len = configs.delay_step                  # 最大延迟窗口(4.5小时，每30分钟一个点)

        # 序列参数
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        self.seg_num = int((self.seq_len - self.patch_len)/self.stride + 1)
        self.d_model = configs.d_model

        # 延迟建模模块: 建模客流转移延迟效应
        if self.aux_dim != 0:
            self.delay_conv = AdaptiveDelayConv(self.aux_dim, self.x_dim, self.cov_len, is_training=configs.is_training)

        # 位置嵌入
        self.enc_pos_embedding = nn.Parameter(torch.randn(1, configs.enc_in + self.aux_dim,
                                                          self.seg_num, configs.d_model))

        self.enc_embedding = PatchEmbeddingIndividual(configs.d_model, configs.patch_len, configs.stride, 0,
                                                      configs.dropout, var_num=configs.enc_in + self.aux_dim)
        self.pre_norm = nn.LayerNorm(configs.d_model)

        # Encoder
        self.encode_layers = nn.ModuleList()
        for i in range(configs.e_layers):
            self.encode_layers.append(TwoStageAttentionLayer(configs))
        self.mask = configs.mask
        if self.mask != "no" or self.mask == "zero":
            self.mask_function = get_mask_function(self.mask, configs, configs.enc_in + self.aux_dim,
                                                   list(range(-(self.aux_dim+self.x_dim), 0)))
        else:
            self.mask_function = None
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(self.seg_num * self.d_model, self.d_model)
        self.dropout = nn.Dropout(configs.dropout)
        self.projection = nn.Linear(self.seg_num * self.d_model, configs.pred_len, bias=True)


    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        batch, L, N = x_enc.shape
        if self.aux_dim != 0:
            x = x_enc[:,:,self.ex_dim:]
            ax = self.delay_conv(x)
            x_enc = torch.cat((x_enc, ax), dim=-1)

        if self.mask_function is not None:
            granger_input = x_enc.unfold(1, self.patch_len, step=self.stride)
            granger_input = rearrange(granger_input, 'bs seg_num ts_d patch_len -> (bs seg_num) patch_len ts_d')
            channel_mask, granger_loss = self.mask_function(granger_input)
        else:
            channel_mask = None
            granger_loss = 0

        enc_in, n_var = self.enc_embedding(x_enc.permute(0, 2, 1))
        enc_in += self.enc_pos_embedding
        enc_in = self.pre_norm(enc_in)

        x = enc_in[:,self.ex_dim:]
        ex = enc_in[:,:self.ex_dim] if self.mask != "zero" else torch.zeros_like(enc_in[:,:self.ex_dim])
        all_attn = []
        for layer in self.encode_layers:
            x, ex, A = layer(x, ex, channel_mask)
            if A is not None:
                all_attn.append(A)
        enc_out = torch.cat((ex, x), dim=1)

        enc_out = self.flatten(enc_out)
        enc_out = self.dropout(enc_out)


        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]

        # 层平均
        if all_attn:
            attn_stack = torch.stack(all_attn, dim=0)  # [num_layers, B, H, L, S]
            attn_mean = attn_stack.mean(dim=0).mean(dim=1,keepdim=True)       # [B, H, L, S]
        else:
            attn_mean = None

        return dec_out, granger_loss, [channel_mask, attn_mean]
