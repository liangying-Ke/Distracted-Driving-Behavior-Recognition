import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from timm.models.layers import DropPath, trunc_normal_
import math
from torch_geometric.nn.norm import PairNorm


def sym_norm(A, eps=1e-6):
    # 對稱正規化 D^{-1/2} A D^{-1/2}；用 row-sum 當度數（此處等同 in-degree）
    d = A.sum(axis=1)                     # (V,)
    d = 1.0 / np.sqrt(d + eps)            # (V,)
    D = np.diag(d)                        # (V,V)
    return (D @ A @ D).astype(np.float32) # (V,V)


def edge2mat(edges, num_node):
    A = np.zeros((num_node, num_node))
    for i, j in edges:
        A[i, j] = 1.0
        A[j, i] = 1.0
    np.fill_diagonal(A, 1.0)  # self-loops
    return A
    

class Graph(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_node = 17
        self.inward = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 7), (6, 8), 
                       (7, 9), (8, 10), (5, 11), (6, 12), (11, 13), (12, 14), (13, 15), (14, 16), (11, 12)]
        A = sym_norm(edge2mat(self.inward, self.num_node))
        self.A = torch.tensor(A, dtype=torch.float32, requires_grad=False)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]
    

class TemporalConv2d(nn.Module):
    def __init__(self, c1, c2, k=3, s=1):
        super().__init__()
        self.s = s
        self.p = (k - 1) // 2
        padding_mode = 'zeros'
        if self.p > 1:
            padding_mode = 'reflect'
        self.conv1 = nn.Conv2d(c1, c2, kernel_size=(k, 1), stride=(s, 1), padding=(self.p, 0), groups=math.gcd(c1, c2), padding_mode=padding_mode, bias=False) 
    
    def forward(self, x):
        B, C, T, V = x.shape
        x = self.conv1(x)
        return x
    
    
class GCN(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1))
        
        self.conv_a = nn.Conv2d(c1, c1, 1)
        self.conv_b = nn.Conv2d(c1, c1, 1)
        
        self.conv1 = nn.Conv2d(c1, c2, kernel_size=1, bias=False) 
        self.norm1 = nn.GroupNorm(min(c2, 16), num_channels=c2)
        self.actv1 = nn.GELU()
        
    def forward(self, x, A):
        B, C, T, V = x.shape
        
        A1 = self.conv_a(x).view(B, C*T, V).permute(0, 2, 1).contiguous()
        A2 = self.conv_b(x).view(B, C*T, V)
        A = A + self.alpha * F.tanh(torch.matmul(A1, A2) / A1.size(-1))  # N V V

        x = torch.einsum("nctv,nvw->nctw", x, A)     
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.actv1(x)
        return x
    

class TCN(nn.Module):
    def __init__(self, c1, c2, k=3, s=1):
        super().__init__()
        self.conv1 = TemporalConv2d(c1, c1, k, s)
        self.conv2 = nn.Conv2d(c1  , c1*4, kernel_size=1)
        self.conv3 = nn.Conv2d(c1*4, c2  , kernel_size=1)
        self.norm1 = nn.GroupNorm(min(c2, 16), num_channels=c2)

        self.actv1 = nn.GELU()

    def forward(self, x):
        B, C, T, V = x.shape
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.conv2(x)
        x = self.actv1(x)
        x = self.conv3(x)
        return x


class STGCN(nn.Module):
    def __init__(self, c1, c2, s=1, dropout=0.1, layerscale_value=1e-6):
        super().__init__()
        # ---- 圖鄰接矩陣 (K,V,V) ----
        A = Graph().A
        self.register_buffer('A', A)
        self.PA = nn.Parameter(torch.zeros_like(A), requires_grad=True)
        nn.init.constant_(self.PA, 1e-6)

        self.down = nn.Identity() if (c1 == c2) and (s == 1) else nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=1, bias=False),
            TemporalConv2d(c2, c2, k=3, s=s) if s != 1 else nn.Identity()
        )
        self.norm1 = nn.GroupNorm(min(c2, 16), num_channels=c2)
        self.norm2 = nn.GroupNorm(min(c2, 16), num_channels=c2)
        
        self.gcn = GCN(c2, c2)
        self.tcn = TCN(c2, c2, k=3)
        self.actv = nn.GELU()

        self.gamma_1 = nn.Parameter(layerscale_value * torch.ones((1, c2, 1, 1)), requires_grad=True)
        self.gamma_2 = nn.Parameter(layerscale_value * torch.ones((1, c2, 1, 1)), requires_grad=True)
        self.drop_path = DropPath(dropout)
    
    def forward(self, x):
        # B, C, T, P = x.shape
        
        A = self.A + self.PA
        x = self.down(x)
        x = x + self.drop_path(self.gamma_1 * self.gcn(self.norm1(x), A))
        x = x + self.drop_path(self.gamma_2 * self.tcn(self.norm2(x)))
        return self.actv(x)
    

class CustomMultiheadAttention(nn.Module):
    def __init__(self, seq_len, c1, num_heads=4, qkv_bias=True):
        super().__init__()
        self.qkv = nn.Linear(c1, c1 * 3, bias=qkv_bias)
        self.chan_pos  = PositionalEncoding(c1)
        self.spat_pos  = PositionalEncoding(seq_len*17)
        self.chan_attn = nn.MultiheadAttention(c1, num_heads=num_heads, batch_first=True)
        self.spat_attn = nn.MultiheadAttention(seq_len*17, num_heads=1, batch_first=True)
        self.proj = nn.Linear(c1*2, c1)

    def forward(self, x):
        # B, T, P, C
        B, C, T, P = x.shape

        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(B, -1, C)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.chan_pos(q) 
        k = self.chan_pos(k)
        v = self.chan_pos(v)
        chan_attn = self.chan_attn(q, k, v)[0]

        q_t = q.permute(0, 2, 1).contiguous()
        k_t = k.permute(0, 2, 1).contiguous()
        v_t = v.permute(0, 2, 1).contiguous()
        q_t = self.spat_pos(q_t) 
        k_t = self.spat_pos(k_t)
        v_t = self.spat_pos(v_t)
        spat_attn = self.spat_attn(q_t, k_t, v_t)[0]
        spat_attn = spat_attn.permute(0, 2, 1).contiguous()

        out = torch.cat([chan_attn, spat_attn], dim=-1)
        return self.proj(out).view(B, T, P, C).permute(0, 3, 1, 2).contiguous()
    

class FusionModel(nn.Module):
    def __init__(self, c1, num_heads, seq_len, dropout=0.2, layerscale_value=1e-6):
        super().__init__()
        self.c1 = c1
        self.num_heads = num_heads

        self.norm1 = nn.GroupNorm(min(c1, 16), num_channels=c1)
        self.in_proj = nn.Conv2d(c1, c1, kernel_size=1)
        self.act_proj = nn.Conv2d(c1, c1, kernel_size=1)

        self.act = nn.GELU()
        self.out_proj = nn.Conv2d(c1, c1, kernel_size=1)
        self.atn = CustomMultiheadAttention(seq_len, c1, num_heads=self.num_heads)

        self.norm2 = nn.GroupNorm(min(c1, 16), num_channels=c1)
        self.mlp = nn.Sequential(
            nn.Conv2d(c1, c1*4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(c1*4, c1, kernel_size=1),
        )
        self.gamma_1 = nn.Parameter(layerscale_value * torch.ones((1, c1, 1, 1)), requires_grad=True)
        self.gamma_2 = nn.Parameter(layerscale_value * torch.ones((1, c1, 1, 1)), requires_grad=True)
        self.drop_path = DropPath(dropout)

    def forward(self, x):
        B, C, T, V = x.shape
        x_ = self.norm1(x)
        attn = self.act(self.in_proj(x_))
        attn = self.atn(attn)
        attn = self.out_proj(attn * self.act(self.act_proj(x_)))
        x = x + self.drop_path(self.gamma_1 * attn)
        
        mlp = self.norm2(x)
        mlp = self.mlp(mlp)
        x = x + self.drop_path(self.gamma_2 * mlp)
        return x
    

class ViewAttentionFusion(nn.Module):
    def __init__(self, c1=256):
        super().__init__()
        self.norm = nn.GroupNorm(min(c1, 16), num_channels=c1)
        # self.norm = nn.BatchNorm2d(c1)
        self.attn = nn.Sequential(
            nn.Conv2d(c1, c1*4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(c1*4, c1, kernel_size=1),
        )

    def forward(self, x):  
        B, M, C, T, V = x.shape
        x = x.view(B*M, C, T, V)
        scores = self.norm(x)
        scores = self.attn(scores)
        scores = scores.view(B, M, C, T, V)
        scores = torch.softmax(scores, dim=1)     
        x = x.view(B, M, C, T, V)
        return torch.sum(x*scores, dim=1)
    

class BodyPoint(nn.Module):
    def __init__(self, args, dropout=0.1):
        super(BodyPoint, self).__init__()
        chs = [64, 96, 128]
        self.views = args.views
        seq_len = args.seq_len

        self.data_bn = nn.BatchNorm1d(3 * 17)
        self.stage1 = STGCN(3     , chs[0], s=1, dropout=dropout)
        self.stage2 = STGCN(chs[0], chs[1], s=1, dropout=dropout)
        self.stage3 = STGCN(chs[1], chs[2], s=1, dropout=dropout)
        self.fusion = ViewAttentionFusion(chs[-1]) if len(self.views) > 1 else nn.Identity()
        self.attn = FusionModel(chs[-1], num_heads=8, seq_len=seq_len, dropout=dropout) if args.TSAM else nn.Identity()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(chs[-1], args.classes)
        self.apply(self.init_weight)
        self.get_drop_path()

    def init_weight(self, m):
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_out')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.GroupNorm) or isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    def get_drop_path(self):
        blocks = [self.stage1, self.stage2, self.stage3, self.attn]
        # 收集實際需要設定的目標模組
        self.targets = []
        for blk in blocks:
            if hasattr(blk, "drop_path"):
                candidate = getattr(blk, "drop_path")
                self.targets.append(candidate)

    def update_drop_path(self, drop_path_rate):
        self.drop_path = float(drop_path_rate) 
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, len(self.targets))]
        for module, drop_rate in zip(self.targets, dp_rates):
            module.drop_prob = drop_rate
        
    def forward(self, x):
        B, M, T, V, C = x.shape

        x = x.reshape(B*M, T, V, C)
        x = x.permute(0, 2, 3, 1).contiguous().view(B*M, V*C, T)
        x = self.data_bn(x)
        x = x.view(B*M, V, C, T).permute(0, 2, 3, 1).contiguous()

        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        if M >= 2:
            x = x.reshape(B, M, *x.shape[-3:])
        x = self.fusion(x)
        x = self.attn(x)
        x = self.pool(x).flatten(1)      
        return self.classifier(x)