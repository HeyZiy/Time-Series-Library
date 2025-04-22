import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Decoder, DecoderLayer, Encoder, EncoderLayer, ConvLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding,DataEmbedding_wo_pos,DataEmbedding_wo_temp,DataEmbedding_wo_pos_temp
from utils.timefeatures import time_features
import pandas as pd
import numpy as np
import random
import math

class Model(nn.Module):
    """
    multitransformerplus
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.pred_len = configs.pred_len
        self.Patch_num=configs.Patch_num
        self.seq_len=configs.seq_len
        self.device='cuda:0'
        
        parameter1=torch.rand(self.Patch_num)
        parameter2=torch.rand(self.Patch_num)
        
        self.start = nn.Parameter(parameter1,requires_grad=True)
        self.length = nn.Parameter(parameter2,requires_grad=True)
        
        
        self.mask_list = []
        for i in range(self.Patch_num):
            self.mask_list.append(torch.ones((1, self.seq_len,1))) 
    
        

        # Embedding

        self.enc_embedding = DataEmbedding(configs.enc_in, configs.d_model, configs.embed, configs.freq,
                                                configs.dropout)
        self.dec_embedding = DataEmbedding(configs.dec_in, configs.d_model, configs.embed, configs.freq,
                                                configs.dropout)


        
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        self.encoders_list=nn.ModuleList([self.encoder for i in range(self.Patch_num)])
        self.encoder2 = Encoder(
                    [
                        EncoderLayer(
                            AttentionLayer(
                                FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                              output_attention=False), configs.d_model, configs.n_heads),
                            configs.d_model,
                            configs.d_ff,
                            dropout=configs.dropout,
                            activation=configs.activation
                        ) for l in range(configs.e_layers)
                    ],
                    norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        
        #DataEmbedding_wo_pos_temp
        self.enc_embedding2 = DataEmbedding_wo_temp(configs.d_model, configs.d_model, configs.embed, configs.freq,
                                                    configs.dropout)
        self.Linear=nn.Linear(configs.d_model,configs.c_out,bias=True)
            

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):

        ############第一层
        enc_outs=[]
        maxv=self.seq_len-1
        minv=0
      
        for i in range(self.Patch_num):
            module=self.encoders_list[i]
            temp1=torch.ones((1, self.seq_len,1)).to(self.device)
            for a in range(self.seq_len):
                temp=4*torch.cos(2*math.pi*a/(self.length[i]*48)+self.start[i]*48)-2
                #print(temp)
                temp2=(torch.mul(self.mask_list[i][0,a,0],torch.sigmoid(-temp)))
                if temp2>0.9:
                    temp1[0,a,0]=temp2
                else:
                    temp1[0,a,0]=0
            #print(self.lenth[i])
           # print(self.start[i])
            #print(temp1)
            
            x_input=x_enc*temp1
            x_input_mark=x_mark_enc*temp1#(np.reshape(mask,(1,x_mark_enc.shape[1],1)))
            enc_out=self.enc_embedding(x_input,x_input_mark)
            enc_out, attns = module(enc_out, attn_mask=enc_self_mask)
            enc_outs.append(enc_out)
    ###########第二层
        enc_outs=torch.cat(enc_outs,dim=1)
       #print(enc_outs.size())
        enc_out = self.enc_embedding2(enc_outs,x_enc) #print(enc_out.size())#64, 48,128 batch 拼接，d_model
        enc_out_sum, attns = self.encoder2(enc_out, attn_mask=enc_self_mask)#64,4,128,batch 拼接，d_model
        
      
        #enc_out_sum=enc_out_sum.reshape(enc_out_sum.shape[0],enc_out_sum.shape[1]*enc_out_sum.shape[2])###64，4*128
        dec_out = self.Linear(enc_out_sum)
        #print(dec_out.size())
        #dec_out=dec_out.reshape(dec_out.shape[0],dec_out.shape[1],1)#
        #print(dec_out.size())

        return dec_out[:, -self.pred_len:, :]  # [B, L, D]