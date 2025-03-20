import torch
import torch.nn as nn
from einops import rearrange

from layers.Crossformer_EncDec import Cross_Encoder,Cross_block
from layers.Embed import PatchEmbedding
from layers.masked_attention import Mahalanobis_mask,Granger_causality

class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()

        self.mask = configs.mask
        #mask
        self.mask_generator = Mahalanobis_mask(configs.seq_len)


        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        self.seg_num = int((self.seq_len - self.patch_len)/self.stride + 1)
        self.d_model = configs.d_model

        self.enc_pos_embedding = nn.Parameter(torch.randn(1, configs.enc_in, self.seg_num, configs.d_model))
        # Embedding
        self.enc_embedding = PatchEmbedding(configs.d_model,configs.patch_len, configs.stride,0
                                            ,configs.dropout)
        self.pre_norm = nn.LayerNorm(configs.d_model)
        # Encoder
        self.encoder = Cross_Encoder(
            [
                Cross_block(configs,self.seg_num, configs.d_model, configs.n_heads, configs.d_ff, 1, configs.dropout, configs.factor
                            ) for l in range(configs.e_layers)
            ]
        )

        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(self.seg_num * self.d_model, self.d_model)
        self.dropout = nn.Dropout(configs.dropout)

        self.projection = nn.Linear(configs.d_model, configs.seq_len, bias=True)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        batch, L, N = x_enc.shape
        # changed_input = torch.cat([x_enc, x_mark_enc], 2)
        changed_input = x_enc
        changed_input = rearrange(changed_input, 'b d n -> b n d')
        changed_input = changed_input.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        changed_input = rearrange(changed_input, 'b ts_d seg_num patch_len -> (b seg_num) ts_d patch_len')
        channel_mask = None
        if self.mask == 'granger':
            channel_mask = Granger_causality(changed_input.detach().cpu().numpy())
            channel_mask = torch.from_numpy(channel_mask).float().to(x_enc.device)
            channel_mask = channel_mask.unsqueeze(1)

        if self.mask == 'attention':
            channel_mask = Mahalanobis_mask(changed_input)

        if self.mask == 'entropy':
            pass

        #embedding
        enc_in, n_var = self.enc_embedding(x_enc.permute(0, 2, 1))
        enc_in = rearrange(enc_in, '(b d) seg_num d_model -> b d seg_num d_model', d = n_var)
        # print(enc_in.shape,self.enc_pos_embedding.shape)
        enc_in += self.enc_pos_embedding
        enc_in = self.pre_norm(enc_in) # bs ts_d seg_num patch_len

        enc_out, attns = self.encoder(enc_in,attn_mask=channel_mask)

        enc_out = self.flatten(enc_out)
        enc_out = self.linear(enc_out)
        enc_out = self.dropout(enc_out) # b ts_d d_model

        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]

        return dec_out[:, -self.pred_len:, :]  # [B, L, D]


class Flatten_Head(nn.Module):
    def __init__(self,d_model, context_window, target_window, head_dropout=0):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(context_window, d_model),
            nn.Dropout(head_dropout),
            nn.Linear(d_model, target_window)
        )

    def forward(self, x):  # x: [bs x nvars x seq_len]
        return self.head(x)



# import torch
# import torch.nn as nn
# from einops import rearrange
#
# from layers.Crossformer_EncDec import MyScaleBlock, CrossEncoder
# from layers.Embed import LagPatchEmbedding, ExDataEmbedding
# from layers.masked_attention import GrangerCausalityTest
#
#
# class Model(nn.Module):
#
#     def __init__(self, configs):
#         super(Model, self).__init__()
#         # self.mask = 'granger'
#         # self.mask = None
#         self.mask = "zero"
#         self.seq_len = configs.seq_len
#         self.pred_len = configs.pred_len
#         self.patch_len = configs.patch_len
#         self.stride = configs.stride
#         # Embedding
#         self.ex_embedding = ExDataEmbedding(configs.enc_in, configs.seq_len, configs.d_model
#                                             , configs.embed, configs.freq, configs.dropout)
#         paddings = [(1,3),(4,0),(0,4),(0,4)]
#         # paddings = [(0,0),(0,0),(0,0),(0,0)]
#         self.seg_num = int((self.seq_len - self.patch_len + 4)/self.stride + 1)
#         self.enc_embedding = LagPatchEmbedding(configs.d_model, configs.patch_len
#                                                , configs.stride, paddings, configs.dropout)
#         configs.enc_in += 4
#         # Encoder
#         self.encoder = CrossEncoder(
#             [
#                 MyScaleBlock(configs, self.seg_num, configs.d_model, configs.n_heads, configs.d_ff, 1, configs.dropout, configs.factor
#                              ) for _ in range(configs.e_layers)
#             ]
#         )
#         # Decoder
#
#         self.projection = nn.Linear(configs.d_model, configs.seq_len, bias=True)
#
#     def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
#         _, L, N = x_enc.shape
#         ex, x = x_enc[:,:,:-4], x_enc[:,:,-4:]
#         # print(ex.shape, x.shape)
#         enc_out_dim = self.ex_embedding(x_enc,x_mark_enc)
#         channel_mask = self.get_channel_mask(x_enc, x_mark_enc, x_dec, x_mark_dec)
#         enc_out_time = self.enc_embedding(x.permute(0, 2, 1))
#         # print(enc_out_time.shape,enc_out_dim.shape,channel_mask.shape)
#         enc_out, _ = self.encoder(enc_out_dim, enc_out_time, channel_mask)
#         dec_out = x_enc
#         dec_out[:,:,-4:] = self.projection(enc_out).permute(0, 2, 1)
#         return dec_out
#
#     def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
#         dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
#         return dec_out[:, -self.pred_len:, :]  # [B, L, D]
#
#     def get_channel_mask(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
#         _, L, N = x_enc.shape
#         if self.mask == 'granger':
#             changed_input = torch.cat([x_enc, x_mark_enc], 2)
#             changed_input = rearrange(changed_input, 'b d n -> b n d')
#             channel_mask = GrangerCausalityTest(changed_input.detach().cpu().numpy())
#             channel_mask = torch.from_numpy(channel_mask).to(x_enc.device)
#             channel_mask = channel_mask.unsqueeze(1)
#         elif self.mask == 'zero':
#             channel_mask = torch.eye(N+x_mark_dec.shape[2], N+x_mark_dec.shape[2],dtype=torch.bool).to(x_enc.device)
#             channel_mask = channel_mask.unsqueeze(0).unsqueeze(0)
#         else:
#             channel_mask = None
#         return channel_mask
### 版本（1），来自龙的原版
# import torch
# import torch.nn as nn
# from einops import rearrange
#
# from layers.Crossformer_EncDec import MyScaleBlock, CrossEncoder
# from layers.Embed import MyDataEmbeddingInverted
# from layers.masked_attention import granger_causality, GrangerCausalityTest
#
#
# class Model(nn.Module):
#
#     def __init__(self, configs):
#         super(Model, self).__init__()
#         # self.mask = 'granger'
#         # self.mask = None
#         self.mask = "zero"
#         self.seq_len = configs.seq_len
#         self.pred_len = configs.pred_len
#         self.patch_len = configs.patch_len
#         self.stride = configs.stride
#         self.seg_num = int((self.seq_len - self.patch_len)/self.stride + 1)
#         # Embedding
#         self.enc_embedding = MyDataEmbeddingInverted(configs.enc_in, configs.seq_len, configs.d_model, configs.patch_len
#                                                      , configs.stride, configs.embed, configs.freq, configs.dropout)
#         configs.enc_in += 4
#         # Encoder
#         self.encoder = CrossEncoder(
#             [
#                 MyScaleBlock(configs, self.seg_num, configs.d_model, configs.n_heads, configs.d_ff, 1, configs.dropout, configs.factor
#                              ) for _ in range(configs.e_layers)
#             ]
#         )
#         # Decoder
#
#         self.projection = nn.Linear(configs.d_model, configs.seq_len, bias=True)
#
#     def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
#         _, L, N = x_enc.shape
#         changed_input = torch.cat([x_enc, x_mark_enc], 2)
#         changed_input = rearrange(changed_input, 'b d n -> b n d')
#         channel_mask = None
#         if self.mask == 'granger':
#             channel_mask = GrangerCausalityTest(changed_input.detach().cpu().numpy())
#             channel_mask = torch.from_numpy(channel_mask).to(x_enc.device)
#             channel_mask = channel_mask.unsqueeze(1)
#         elif self.mask == 'zero':
#             channel_mask = torch.eye(changed_input.shape[1], changed_input.shape[1],dtype=torch.bool).to(x_enc.device)
#             channel_mask = channel_mask.unsqueeze(0).unsqueeze(0)
#
#         enc_out_dim, enc_out_time = self.enc_embedding(x_enc, x_mark_enc)
#
#         enc_out, attns = self.encoder(enc_out_dim, enc_out_time, channel_mask)
#
#         dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]
#
#         return dec_out
#
#     def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
#         dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
#         return dec_out[:, -self.pred_len:, :]  # [B, L, D]

### 自改版本对应结果（2），但是因为缺了时间戳不如（1）？
# import torch
# import torch.nn as nn
# from einops import rearrange
#
# from layers.Crossformer_EncDec import MyScaleBlock, CrossEncoder
# from layers.Embed import LagPatchEmbedding, ExDataEmbedding
# from layers.masked_attention import GrangerCausalityTest
#
#
# class Model(nn.Module):
#
#     def __init__(self, configs):
#         super(Model, self).__init__()
#         # self.mask = 'granger'
#         # self.mask = None
#         self.mask = "zero"
#         self.seq_len = configs.seq_len
#         self.pred_len = configs.pred_len
#         self.patch_len = configs.patch_len
#         self.stride = configs.stride
#         self.seg_num = int((self.seq_len - self.patch_len)/self.stride + 1)
#         # Embedding
#         self.ex_embedding = ExDataEmbedding(configs.enc_in, configs.seq_len, configs.d_model
#                                             , configs.embed, configs.freq, configs.dropout)
#         self.enc_embedding = LagPatchEmbedding(configs.d_model, configs.patch_len
#                                               , configs.stride,0, configs.dropout)
#         configs.enc_in += 4
#         # Encoder
#         self.encoder = CrossEncoder(
#             [
#                 MyScaleBlock(configs, self.seg_num, configs.d_model, configs.n_heads, configs.d_ff, 1, configs.dropout, configs.factor
#                              ) for _ in range(configs.e_layers)
#             ]
#         )
#         # Decoder
#
#         self.projection = nn.Linear(configs.d_model, configs.seq_len, bias=True)
#
#     def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
#         _, L, N = x_enc.shape
#         # print(ex.shape, x.shape)
#         enc_out_dim = self.ex_embedding(x_enc,x_mark_enc)
#         channel_mask = self.get_channel_mask(x_enc, x_mark_enc, x_dec, x_mark_dec)
#         enc_out_time = self.enc_embedding(x_enc.permute(0, 2, 1))
#         # print(enc_out_time.shape,enc_out_dim.shape,channel_mask.shape)
#         enc_out, _ = self.encoder(enc_out_dim, enc_out_time, channel_mask)
#         dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]
#
#         return dec_out
#
#     def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
#         dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
#         return dec_out[:, -self.pred_len:, :]  # [B, L, D]
#
#     def get_channel_mask(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
#         _, L, N = x_enc.shape
#         if self.mask == 'granger':
#             changed_input = torch.cat([x_enc, x_mark_enc], 2)
#             changed_input = rearrange(changed_input, 'b d n -> b n d')
#             channel_mask = GrangerCausalityTest(changed_input.detach().cpu().numpy())
#             channel_mask = torch.from_numpy(channel_mask).to(x_enc.device)
#             channel_mask = channel_mask.unsqueeze(1)
#         elif self.mask == 'zero':
#             channel_mask = torch.eye(N+x_mark_dec.shape[2], N+x_mark_dec.shape[2],dtype=torch.bool).to(x_enc.device)
#             channel_mask = channel_mask.unsqueeze(0).unsqueeze(0)
#         else:
#             channel_mask = None
#         return channel_mask