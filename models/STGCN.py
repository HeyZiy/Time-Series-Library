import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


class GraphConv(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(GraphConv, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.w = nn.Parameter(torch.Tensor(in_dim, out_dim))
        self.bias = nn.Parameter(torch.Tensor(out_dim))
        self.reset_parameter()

    def reset_parameter(self):
        init.xavier_normal_(self.w)  # 均匀分布初始化权重
        init.zeros_(self.bias)

    def forward(self, A, X):
        # A: (N, N) or (B, N, N), X: (B, N, F)
        support = torch.matmul(X, self.w)  # (B, N, out_dim)
        if A.dim() == 2:
            output = torch.matmul(A, support)  # (B, N, out_dim)
        else:
            output = torch.bmm(A, support)  # (B, N, out_dim)
        return output + self.bias


class TemporalConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super(TemporalConv, self).__init__()
        self.conv_1 = nn.Conv2d(in_channels, out_channels, (1, kernel_size))
        self.conv_2 = nn.Conv2d(in_channels, out_channels, (1, kernel_size))
        self.conv_3 = nn.Conv2d(in_channels, out_channels, (1, kernel_size))

    def forward(self, X: torch.FloatTensor) -> torch.FloatTensor:
        X = X.permute(0, 3, 2, 1)
        P = self.conv_1(X)
        Q = torch.sigmoid(self.conv_2(X))
        PQ = P * Q
        H = F.relu(PQ + self.conv_3(X))
        H = H.permute(0, 3, 2, 1)
        return H


class STConv(nn.Module):
    def __init__(
            self,
            num_nodes: int,
            in_channels: int,
            hidden_channels: int,
            out_channels: int,
            kernel_size: int,
            K: int,
            normalization: str = "sym",
            bias: bool = True,
    ):
        super(STConv, self).__init__()
        self.num_nodes = num_nodes
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.K = K
        self.normalization = normalization
        self.bias = bias

        self._temporal_conv1 = TemporalConv(
            in_channels=in_channels,
            out_channels=hidden_channels,
            kernel_size=kernel_size,
        )

        self._graph_conv = GraphConv(hidden_channels, hidden_channels)

        self._temporal_conv2 = TemporalConv(
            in_channels=hidden_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
        )

        self._batch_norm = nn.BatchNorm2d(num_nodes)

    def forward(
            self,
            X: torch.FloatTensor,
            A: torch.FloatTensor,
    ) -> torch.FloatTensor:
        T_0 = self._temporal_conv1(X)  # (B, T, N, F)
        B, L, N, C = T_0.shape
        T_0_reshape = T_0.reshape(B * L, N, C)
        # A: (N, N)
        A_expand = A if A.dim() == 2 else A.repeat(B * L, 1, 1)
        T_reshape = self._graph_conv(A_expand, T_0_reshape)  # (B*T, N, F)
        T = T_reshape.reshape(B, L, N, C)
        T = F.relu(T)
        T = self._temporal_conv2(T)
        T = T.permute(0, 2, 1, 3)
        T = self._batch_norm(T)
        T = T.permute(0, 2, 1, 3)
        return T


class OutputLayer(nn.Module):
    def __init__(self, in_dim, out_dim, seq_len,node_num):
        super(OutputLayer, self).__init__()
        self.conv = TemporalConv(in_dim, in_dim, seq_len)
        self.tc1_ln = nn.LayerNorm([node_num, in_dim])
        self.fc1 = nn.Linear(in_features=in_dim, out_features=in_dim)
        self.fc2 = nn.Linear(in_features=in_dim, out_features=out_dim)
        self.dropout = nn.Dropout(0.01)

    def forward(self, v):
        x = self.conv(v)
        x = self.tc1_ln(x)  # (B,S,N,H)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class Model(nn.Module):
    def __init__(self, configs, kt=2):
        super(Model, self).__init__()
        graph = pd.read_csv(configs.graph_path, header=0, index_col="airport").values.astype(np.float32)
        self.register_buffer('graph', torch.from_numpy(graph).float())
        self.graph_processing()
        self.ST_block1 = STConv(num_nodes=configs.node_num,
                                in_channels=configs.enc_in,
                                hidden_channels=16,
                                kernel_size=kt,
                                K=1,
                                out_channels=configs.d_model)
        self.ST_block2 = STConv(num_nodes=configs.node_num,
                                in_channels=configs.d_model,
                                hidden_channels=16,
                                kernel_size=kt,
                                K=1,
                                out_channels=configs.d_model)
        self.OutputLayer = OutputLayer(configs.d_model, configs.c_out,
                                       configs.seq_len - 4 * kt + 5 - configs.pred_len,
                                       node_num=configs.node_num)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # (Batch size , Input time steps , Num nodes , In channels).
        h = self.ST_block1(x_enc, self.graph)
        h = self.ST_block2(h, self.graph)
        h = self.OutputLayer(h)
        return h

    def graph_processing(self):
        nor_g = self.graph + torch.eye(self.graph.shape[0], device=self.graph.device)
        degree = nor_g.sum(dim=1)
        D = torch.diag(torch.pow(degree, -0.5))
        self.graph = D @ nor_g @ D