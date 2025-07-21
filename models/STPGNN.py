import torch
import torch.nn as nn
import torch.nn.functional as F

class nconv(nn.Module):
    def __init__(self):
        super(nconv, self).__init__()

    def forward(self, x, A):
        x = torch.einsum('ncvl,nwv->ncwl', (x, A))
        return x.contiguous()

class pconv(nn.Module):
    def __init__(self):
        super(pconv, self).__init__()

    def forward(self, x, A):
        x = torch.einsum('bcnt, bmn->bc', (x, A))
        return x.contiguous()

class linear(nn.Module):
    def __init__(self, c_in, c_out):
        super(linear, self).__init__()
        self.mlp = torch.nn.Conv2d(c_in, c_out, kernel_size=(1, 1), padding=(0, 0), stride=(1, 1), bias=True)

    def forward(self, x):
        return self.mlp(x)

class gcn(nn.Module):
    def __init__(self, c_in, c_out, dropout, support_len=3, order=2):
        super(gcn, self).__init__()
        self.nconv = nconv()
        c_in = (order * support_len + 1) * c_in
        self.mlp = linear(c_in, c_out)
        self.dropout = dropout
        self.order = order

    def forward(self, x, support):
        out = [x]
        for a in support:
            x1 = self.nconv(x, a)
            out.append(x1)
            for k in range(2, self.order + 1):
                x2 = self.nconv(x1, a)
                out.append(x2)
                x1 = x2

        h = torch.cat(out, dim=1)
        h = self.mlp(h)
        return h
    
class pgcn(nn.Module):
    def __init__(self, c_in, c_out, dropout, support_len=3, order=2, temp=1):
        super(pgcn, self).__init__()
        self.nconv = nconv()
        self.temp = temp
        c_in = (order * support_len + 1) * c_in
        self.mlp = linear(c_in, c_out)
        self.dropout = dropout
        self.order = order

    def forward(self, x, support):
        out = [x]
        for a in support:
            x1 = self.nconv(x, a)
            out.append(x1)
            for k in range(2, self.order + 1):
                x2 = self.nconv(x1, a)
                out.append(x2)
                x1 = x2

        h = torch.cat(out, dim=1)
        h = self.mlp(h)
        h = h[:,:,:,-h.size(3):-self.temp]
        return h

class Model(nn.Module):
    '''config:{enc_in, node_num, c_out, pred_len}'''
    def __init__(self, configs, dropout=0.3, topk=35, residual_channels=16, dilation_channels=16, end_channels=512,
                 kernel_size=2, blocks=4, layers=2, days=24, dims=40, order=2, normalization="batch"):
        super(Model, self).__init__()
        self.alpha = nn.Parameter(torch.tensor(-5.0))  
        self.topk = topk
        self.dropout = dropout
        self.blocks = blocks
        self.layers = layers

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.normal = nn.ModuleList()
        self.gconv = nn.ModuleList()

        self.residual_convs_a = nn.ModuleList()
        self.skip_convs_a = nn.ModuleList()
        self.normal_a = nn.ModuleList()
        self.pgconv = nn.ModuleList()

        self.start_conv_a = nn.Conv2d(in_channels=configs.enc_in,
                                      out_channels=1,
                                      kernel_size=(1, 1))
        self.start_conv = nn.Conv2d(in_channels=configs.enc_in,
                                    out_channels=residual_channels,
                                    kernel_size=(1, 1))

        receptive_field = 1

        self.supports_len = 1
        self.nodevec_p1 = nn.Parameter(torch.randn(days, dims), requires_grad=True)
        self.nodevec_p2 = nn.Parameter(torch.randn(configs.node_num, dims), requires_grad=True)
        self.nodevec_p3 = nn.Parameter(torch.randn(configs.node_num, dims), requires_grad=True)
        self.nodevec_pk = nn.Parameter(torch.randn(dims, dims, dims), requires_grad=True)
        self.pivweight = nn.Parameter(torch.randn(configs.node_num, configs.node_num), requires_grad=True)
  
        for b in range(blocks):
            additional_scope = kernel_size - 1
            new_dilation = 1
            for i in range(layers):
                # dilated convolutions
                self.filter_convs.append(nn.Conv2d(in_channels=residual_channels,
                                                   out_channels=dilation_channels,
                                                   kernel_size=(1, kernel_size), dilation=new_dilation))

                self.gate_convs.append(nn.Conv2d(in_channels=residual_channels,
                                                 out_channels=dilation_channels,
                                                 kernel_size=(1, kernel_size), dilation=new_dilation))

                self.residual_convs.append(nn.Conv2d(in_channels=dilation_channels,
                                                     out_channels=residual_channels,
                                                     kernel_size=(1, 1)))

                self.skip_convs.append(nn.Conv2d(in_channels=dilation_channels,
                                                 out_channels=configs.c_out,
                                                 kernel_size=(1, 1)))

                self.residual_convs_a.append(nn.Conv2d(in_channels=dilation_channels,
                                                       out_channels=residual_channels,
                                                       kernel_size=(1, 1)))
                
                self.pgconv.append(
                    pgcn(dilation_channels, residual_channels, dropout, support_len=self.supports_len, order=order, temp=new_dilation))
                
                self.gconv.append(
                    gcn(dilation_channels, residual_channels, dropout, support_len=self.supports_len, order=order))
                
                if normalization == "batch":
                    self.normal.append(nn.BatchNorm2d(residual_channels))
                    self.normal_a.append(nn.BatchNorm2d(residual_channels))
                elif normalization == "layer":
                    self.normal.append(nn.LayerNorm([residual_channels, configs.node_num, 13 - receptive_field - new_dilation + 1]))
                    self.normal_a.append(nn.LayerNorm([residual_channels, configs.node_num, 13 - receptive_field - new_dilation + 1]))
                new_dilation *= 2
                receptive_field += additional_scope
                additional_scope *= 2

        self.relu = nn.ReLU(inplace=True)

        self.end_conv_1 = nn.Conv2d(in_channels= (47 + 45 + 44 + 42 + 41 + 39 + 38 + 36),
                                    out_channels=end_channels,
                                    kernel_size=(1, 1),
                                    bias=True)

        self.end_conv_2 = nn.Conv2d(in_channels=end_channels,
                                    out_channels=configs.pred_len,
                                    kernel_size=(1, 1),
                                    bias=True)

        self.receptive_field = receptive_field
        print(self.receptive_field)

    def dgconstruct(self, time_embedding, source_embedding, target_embedding, core_embedding):
        adp = torch.einsum('ai, ijk->ajk', time_embedding, core_embedding)
        adp = torch.einsum('bj, ajk->abk', source_embedding, adp)
        adp = torch.einsum('ck, abk->abc', target_embedding, adp)
        adp = F.softmax(F.relu(adp), dim=2)
        return adp
    
    def pivotalconstruct(self, x, adj, k):
        """
        构建基于关键节点的图邻接矩阵
        
        Args:
            x: 输入特征张量 (B, 1, N, T)
            adj: 预定义的邻接矩阵 (N, N)
            k: 选择的top-k关键节点数量
            
        Returns:
            adjp: 基于关键节点的邻接矩阵 (1, N, N)
        """
        # x: (B, 1, N, T) -> (B, N, T) 去除通道维度
        x = x.squeeze(1)
        
        # x: (B, N, T) -> (N, T) 对批次维度求和
        x = x.sum(dim=0)
        
        # y: (N, T) -> (N,) -> (1, N) 对时间维度求和并增加批次维度
        y = x.sum(dim=1).unsqueeze(0)
        
        # 计算节点间的相关性矩阵
        # x[:,:-1]: (N, T-1) 去掉最后一个时间步
        # x.transpose(0, 1)[1:,:]: (T-1, N) 去掉第一个时间步并转置
        # adjp: (N, N) 节点间的时序相关性矩阵，除以归一化因子y
        adjp = torch.einsum('ij, jk->ik', x[:,:-1], x.transpose(0, 1)[1:,:]) / y
        
        # adjp: (N, N) 与预定义邻接矩阵相乘，保留结构信息
        adjp = adjp * adj
        
        # score: (N,) 计算每个节点的重要性分数（入度+出度）
        score = adjp.sum(dim=0) + adjp.sum(dim=1)
        
        # 获取节点数量
        N = x.size(0)
        
        # 选择top-k重要节点
        # topk_indices: (k,) 最重要的k个节点的索引
        _, topk_indices = torch.topk(score, k)
        
        # mask: (N,) 创建布尔掩码，标记重要节点
        mask = torch.zeros(N, dtype=torch.bool, device=x.device)
        mask[topk_indices] = True
        
        # 只保留重要节点之间的连接
        # mask.unsqueeze(1): (N, 1) mask.unsqueeze(0): (1, N)
        # masked_matrix: (N, N) 只有重要节点之间的连接被保留
        masked_matrix = adjp * mask.unsqueeze(1) * mask.unsqueeze(0)
        
        # adjp: (N, N) 对掩码后的矩阵进行ReLU激活和行归一化
        adjp = F.softmax(F.relu(masked_matrix), dim=1)
        
        # return: (1, N, N) 增加批次维度用于后续卷积操作
        return (adjp.unsqueeze(0))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        """
        input: (B, F, N, T)
        """
        inputs = x_enc.permute(0, 3, 2, 1)
        ind = x_mark_enc[:,0,-1].long()
        in_len = inputs.size(3)
        num_nodes = inputs.size(2)
        if in_len < self.receptive_field:
            xo = nn.functional.pad(inputs, (self.receptive_field - in_len, 0, 0, 0))
        else:
            xo = inputs
        x = self.start_conv(xo)
        x_a = self.start_conv_a(xo)
        skip = None
        adj = self.dgconstruct(self.nodevec_p1[ind], self.nodevec_p2, self.nodevec_p3, self.nodevec_pk)
        adj_p = self.pivotalconstruct(x_a, self.pivweight.to(x.device), self.topk)
        supports = [adj]
        supports_a = [adj_p]
    
        for i in range(self.blocks * self.layers):
            residual = x
            filter = self.filter_convs[i](residual)
            filter = torch.tanh(filter)
            gate = self.gate_convs[i](residual)
            gate = torch.sigmoid(gate)
            x = filter * gate
            x_a = self.pgconv[i](residual, supports_a)
            x = self.gconv[i](x, supports)
            alpha_sigmoid = torch.sigmoid(self.alpha)  
            x = alpha_sigmoid * x_a +  (1 - alpha_sigmoid) * x
            x = x + residual[:, :, :, -x.size(3):]
            s = x
            s = self.skip_convs[i](s)
            if skip is None:
                skip = s
            else:
                skip = torch.cat([s, skip], dim=-1)
            x = self.normal[i](x)

        x = F.relu(skip).permute(0, 3, 2, 1) if skip is not None else torch.zeros_like(x)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)
        return x
