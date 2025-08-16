import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange, repeat
from einops.layers.torch import Rearrange

class SpatialTemporalAttention(nn.Module):
    """
    创新的时空注意力机制，专门用于EEG P300特征提取
    """
    def __init__(self, d_model, n_heads=8, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        
        # 空间注意力分支
        self.spatial_query = nn.Linear(d_model, d_model)
        self.spatial_key = nn.Linear(d_model, d_model)
        self.spatial_value = nn.Linear(d_model, d_model)
        
        # 时间注意力分支
        self.temporal_query = nn.Linear(d_model, d_model)
        self.temporal_key = nn.Linear(d_model, d_model)
        self.temporal_value = nn.Linear(d_model, d_model)
        
        # 跨维度融合
        self.cross_dim_fusion = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        
        # 自适应权重
        self.adaptive_weights = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 2),
            nn.Softmax(dim=-1)
        )
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def spatial_attention(self, x):
        """空间维度注意力计算"""
        B, T, C, D = x.shape
        x_reshaped = x.view(B * T, C, D)
        
        q = self.spatial_query(x_reshaped)
        k = self.spatial_key(x_reshaped)
        v = self.spatial_value(x_reshaped)
        
        # 多头注意力
        q = q.view(B * T, C, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B * T, C, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B * T, C, self.n_heads, self.head_dim).transpose(1, 2)
        
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(B * T, C, D)
        return attn_output.view(B, T, C, D), attn_weights
    
    def temporal_attention(self, x):
        """时间维度注意力计算"""
        B, T, C, D = x.shape
        x_reshaped = x.permute(0, 2, 1, 3).contiguous().view(B * C, T, D)
        
        q = self.temporal_query(x_reshaped)
        k = self.temporal_key(x_reshaped)
        v = self.temporal_value(x_reshaped)
        
        # 多头注意力
        q = q.view(B * C, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B * C, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B * C, T, self.n_heads, self.head_dim).transpose(1, 2)
        
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(B * C, T, D)
        return attn_output.view(B, C, T, D).permute(0, 2, 1, 3), attn_weights
    
    def forward(self, x):
        # x shape: (B, T, C, D) - Batch, Time, Channels, Features
        residual = x
        
        # 计算空间和时间注意力
        spatial_out, spatial_weights = self.spatial_attention(x)
        temporal_out, temporal_weights = self.temporal_attention(x)
        
        # 自适应融合权重
        combined_features = torch.cat([spatial_out.mean(dim=(1, 2)), temporal_out.mean(dim=(1, 2))], dim=-1)
        fusion_weights = self.adaptive_weights(combined_features)  # (B, 2)
        
        # 加权融合
        fused_output = (fusion_weights[:, 0:1, None, None, None] * spatial_out + 
                       fusion_weights[:, 1:2, None, None, None] * temporal_out)
        
        # 残差连接和层归一化
        output = self.layer_norm(fused_output + residual)
        
        return output, (spatial_weights, temporal_weights, fusion_weights)

class MultiScaleConvBlock(nn.Module):
    """
    多尺度卷积块，用于提取不同时间尺度的P300特征
    """
    def __init__(self, in_channels, out_channels, kernel_sizes=[3, 5, 7], dropout=0.1):
        super().__init__()
        self.kernel_sizes = kernel_sizes
        
        # 多尺度分支
        self.conv_branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_channels, out_channels // len(kernel_sizes), 
                         kernel_size=k, padding=k//2),
                nn.BatchNorm1d(out_channels // len(kernel_sizes)),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            ) for k in kernel_sizes
        ])
        
        # 1x1卷积进行特征融合
        self.fusion_conv = nn.Conv1d(out_channels, out_channels, kernel_size=1)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # 通道注意力
        self.channel_attention = nn.Sequential(
            nn.Linear(out_channels, out_channels // 4),
            nn.ReLU(),
            nn.Linear(out_channels // 4, out_channels),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # x shape: (B, C, T)
        branch_outputs = []
        for conv_branch in self.conv_branches:
            branch_outputs.append(conv_branch(x))
        
        # 拼接多尺度特征
        multi_scale_features = torch.cat(branch_outputs, dim=1)
        fused_features = self.fusion_conv(multi_scale_features)
        
        # 通道注意力
        pool_features = self.global_pool(fused_features).squeeze(-1)
        channel_weights = self.channel_attention(pool_features).unsqueeze(-1)
        attended_features = fused_features * channel_weights
        
        return attended_features

class P300SpatialTemporalNet(nn.Module):
    """
    针对PTSD P300时空特征差异分类的创新CNN+Transformer模型
    """
    def __init__(self, 
                 n_channels=64,
                 n_timepoints=250,
                 n_classes=2,
                 d_model=256,
                 n_heads=8,
                 n_layers=4,
                 dropout=0.1):
        super().__init__()
        
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.d_model = d_model
        
        # 空间卷积层 - 提取电极间关系
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(1, 5), padding=(0, 2)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=(n_channels, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout2d(dropout)
        )
        
        # 时间多尺度卷积
        self.temporal_conv_blocks = nn.ModuleList([
            MultiScaleConvBlock(64, 128, kernel_sizes=[3, 5, 7]),
            MultiScaleConvBlock(128, 256, kernel_sizes=[5, 9, 13]),
            MultiScaleConvBlock(256, d_model, kernel_sizes=[7, 11, 15])
        ])
        
        # 特征投影到Transformer维度
        self.feature_projection = nn.Linear(n_timepoints, d_model)
        
        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model, max_len=n_timepoints)
        
        # 时空注意力层
        self.attention_layers = nn.ModuleList([
            SpatialTemporalAttention(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        
        # P300特异性特征提取器
        self.p300_feature_extractor = nn.Sequential(
            nn.Conv1d(d_model, d_model // 2, kernel_size=15, padding=7),
            nn.BatchNorm1d(d_model // 2),
            nn.ReLU(),
            nn.Conv1d(d_model // 2, d_model // 4, kernel_size=25, padding=12),
            nn.BatchNorm1d(d_model // 4),
            nn.ReLU()
        )
        
        # 全局特征聚合
        self.global_pooling = nn.AdaptiveAvgPool1d(1)
        self.max_pooling = nn.AdaptiveMaxPool1d(1)
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(d_model // 2, d_model // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 4, n_classes)
        )
        
        # 辅助任务分支（用于提高泛化能力）
        self.aux_classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_classes)
        )
        
    def forward(self, x, return_attention=False):
        # x shape: (B, C, T) - EEG数据
        batch_size = x.size(0)
        
        # 添加通道维度进行空间卷积
        x = x.unsqueeze(1)  # (B, 1, C, T)
        
        # 空间特征提取
        spatial_features = self.spatial_conv(x)  # (B, 64, 1, T)
        spatial_features = spatial_features.squeeze(2)  # (B, 64, T)
        
        # 时间多尺度特征提取
        temporal_features = spatial_features
        for conv_block in self.temporal_conv_blocks:
            temporal_features = conv_block(temporal_features)
        
        # 准备Transformer输入
        # temporal_features: (B, d_model, T)
        transformer_input = temporal_features.permute(0, 2, 1)  # (B, T, d_model)
        transformer_input = self.pos_encoding(transformer_input)
        
        # 重塑为时空格式
        # 假设将时间维度分割成时间片段
        time_chunks = 10
        chunk_size = self.n_timepoints // time_chunks
        st_input = transformer_input[:, :chunk_size * time_chunks, :].view(
            batch_size, time_chunks, chunk_size, self.d_model)
        
        # 时空注意力处理
        attention_weights = []
        for attention_layer in self.attention_layers:
            st_input, attn_weights = attention_layer(st_input)
            if return_attention:
                attention_weights.append(attn_weights)
        
        # 重新整形回时间序列
        attended_features = st_input.view(batch_size, -1, self.d_model)
        attended_features = attended_features.permute(0, 2, 1)  # (B, d_model, T)
        
        # P300特异性特征提取
        p300_features = self.p300_feature_extractor(attended_features)
        
        # 全局特征聚合
        avg_pooled = self.global_pooling(p300_features).squeeze(-1)
        max_pooled = self.max_pooling(p300_features).squeeze(-1)
        global_features = avg_pooled + max_pooled
        
        # 主分类输出
        main_output = self.classifier(global_features)
        
        # 辅助分类输出（用于多任务学习）
        aux_features = self.global_pooling(attended_features).squeeze(-1)
        aux_output = self.aux_classifier(aux_features)
        
        if return_attention:
            return {
                'main_output': main_output,
                'aux_output': aux_output,
                'attention_weights': attention_weights,
                'features': global_features
            }
        else:
            return {
                'main_output': main_output,
                'aux_output': aux_output
            }

class PositionalEncoding(nn.Module):
    """位置编码"""
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        return x + self.pe[:x.size(1), :].transpose(0, 1)

# 模型工厂函数
def create_p300_model(config):
    """根据配置创建P300分类模型"""
    return P300SpatialTemporalNet(
        n_channels=config.get('n_channels', 64),
        n_timepoints=config.get('n_timepoints', 250),
        n_classes=config.get('n_classes', 2),
        d_model=config.get('d_model', 256),
        n_heads=config.get('n_heads', 8),
        n_layers=config.get('n_layers', 4),
        dropout=config.get('dropout', 0.1)
    )