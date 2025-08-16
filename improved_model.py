import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class MultiScaleCNN(nn.Module):
    """Multi-scale CNN for extracting temporal and spatial features from EEG signals"""
    
    def __init__(self, input_channels: int = 64, output_dim: int = 256):
        super(MultiScaleCNN, self).__init__()
        
        # Temporal convolution layers with different kernel sizes for multi-scale feature extraction
        self.temporal_conv1 = nn.Conv1d(input_channels, 64, kernel_size=25, padding=12)  # ~50ms at 500Hz
        self.temporal_conv2 = nn.Conv1d(input_channels, 64, kernel_size=13, padding=6)   # ~25ms at 500Hz  
        self.temporal_conv3 = nn.Conv1d(input_channels, 64, kernel_size=7, padding=3)    # ~15ms at 500Hz
        
        # Depthwise separable convolution for spatial filtering
        self.spatial_conv = nn.Conv1d(192, 192, kernel_size=1, groups=192)
        self.pointwise_conv = nn.Conv1d(192, output_dim, kernel_size=1)
        
        # Batch normalization and dropout
        self.bn1 = nn.BatchNorm1d(192)
        self.bn2 = nn.BatchNorm1d(output_dim)
        self.dropout = nn.Dropout(0.25)
        
        # Average pooling to reduce temporal dimension
        self.avg_pool = nn.AdaptiveAvgPool1d(128)
        
    def forward(self, x):
        # x shape: (batch_size, channels, time_points)
        
        # Multi-scale temporal feature extraction
        temp1 = F.elu(self.temporal_conv1(x))
        temp2 = F.elu(self.temporal_conv2(x))
        temp3 = F.elu(self.temporal_conv3(x))
        
        # Concatenate multi-scale features
        temp_features = torch.cat([temp1, temp2, temp3], dim=1)
        temp_features = self.bn1(temp_features)
        temp_features = self.dropout(temp_features)
        
        # Spatial filtering
        spatial_features = F.elu(self.spatial_conv(temp_features))
        features = F.elu(self.pointwise_conv(spatial_features))
        features = self.bn2(features)
        features = self.dropout(features)
        
        # Adaptive pooling to fixed sequence length
        features = self.avg_pool(features)
        
        return features.transpose(1, 2)  # (batch_size, seq_len, feature_dim)


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        return x + self.pe[:x.size(0), :]


class EnhancedTransformerEncoder(nn.Module):
    """Enhanced Transformer encoder with skip connections and layer normalization"""
    
    def __init__(self, d_model: int = 256, nhead: int = 8, num_layers: int = 6, 
                 dim_feedforward: int = 1024, dropout: float = 0.1):
        super(EnhancedTransformerEncoder, self).__init__()
        
        self.pos_encoder = PositionalEncoding(d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.layer_norm = nn.LayerNorm(d_model)
        
        # Global attention pooling
        self.attention_pooling = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        batch_size = x.size(0)
        
        # Add positional encoding
        x = self.pos_encoder(x.transpose(0, 1)).transpose(0, 1)
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        # Apply transformer encoder
        encoded = self.transformer_encoder(x)
        encoded = self.layer_norm(encoded)
        
        # Extract CLS token representation
        cls_output = encoded[:, 0, :]  # (batch_size, d_model)
        
        return cls_output, encoded


class AttentionHead(nn.Module):
    """Multi-head attention for feature fusion"""
    
    def __init__(self, d_model: int, num_heads: int = 4):
        super(AttentionHead, self).__init__()
        self.multihead_attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, query, key, value):
        attn_output, attn_weights = self.multihead_attn(query, key, value)
        output = self.layer_norm(query + self.dropout(attn_output))
        return output, attn_weights


class ImprovedPTSDClassifier(nn.Module):
    """
    Improved CNN+Transformer model for PTSD P300 classification
    
    Key improvements:
    1. Multi-scale CNN for better temporal feature extraction
    2. Enhanced transformer with positional encoding and CLS token
    3. Attention-based feature fusion
    4. Residual connections and layer normalization
    5. Regularization techniques (dropout, batch norm)
    6. Multi-task learning capability
    """
    
    def __init__(self, 
                 input_channels: int = 64,
                 num_classes: int = 2,
                 d_model: int = 256,
                 nhead: int = 8,
                 num_transformer_layers: int = 6,
                 enable_multitask: bool = False):
        super(ImprovedPTSDClassifier, self).__init__()
        
        self.enable_multitask = enable_multitask
        
        # Multi-scale CNN feature extractor
        self.cnn_backbone = MultiScaleCNN(input_channels, d_model)
        
        # Enhanced transformer encoder
        self.transformer_encoder = EnhancedTransformerEncoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_transformer_layers,
            dim_feedforward=d_model * 4,
            dropout=0.1
        )
        
        # Feature fusion with attention
        self.feature_fusion = AttentionHead(d_model, num_heads=4)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(d_model // 2, d_model // 4),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(d_model // 4, num_classes)
        )
        
        # Multi-task heads (optional)
        if enable_multitask:
            # P300 amplitude regression
            self.amplitude_regressor = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(d_model // 2, 1)
            )
            
            # P300 latency regression  
            self.latency_regressor = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(d_model // 2, 1)
            )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input EEG data (batch_size, channels, time_points)
            
        Returns:
            Dictionary containing classification logits and optional multi-task outputs
        """
        # Extract CNN features
        cnn_features = self.cnn_backbone(x)  # (batch_size, seq_len, d_model)
        
        # Apply transformer encoder
        cls_output, encoded_features = self.transformer_encoder(cnn_features)
        
        # Feature fusion with self-attention
        fused_features, attention_weights = self.feature_fusion(
            cls_output.unsqueeze(1), 
            encoded_features, 
            encoded_features
        )
        final_features = fused_features.squeeze(1)
        
        # Classification
        logits = self.classifier(final_features)
        
        outputs = {
            'logits': logits,
            'features': final_features,
            'attention_weights': attention_weights
        }
        
        # Multi-task outputs
        if self.enable_multitask:
            outputs['amplitude'] = self.amplitude_regressor(final_features)
            outputs['latency'] = self.latency_regressor(final_features)
        
        return outputs


class MultiTaskLoss(nn.Module):
    """Multi-task loss function with uncertainty weighting"""
    
    def __init__(self, enable_multitask: bool = False):
        super(MultiTaskLoss, self).__init__()
        self.enable_multitask = enable_multitask
        
        # Learnable loss weights
        if enable_multitask:
            self.log_vars = nn.Parameter(torch.zeros(3))  # classification, amplitude, latency
        
    def forward(self, outputs, targets):
        """
        Compute multi-task loss
        
        Args:
            outputs: Model outputs dictionary
            targets: Target dictionary with 'labels', 'amplitude', 'latency'
        """
        # Classification loss
        classification_loss = F.cross_entropy(outputs['logits'], targets['labels'])
        
        if not self.enable_multitask:
            return classification_loss
        
        # Multi-task losses
        amplitude_loss = F.mse_loss(outputs['amplitude'].squeeze(), targets['amplitude'])
        latency_loss = F.mse_loss(outputs['latency'].squeeze(), targets['latency'])
        
        # Uncertainty weighting
        precision1 = torch.exp(-self.log_vars[0])
        precision2 = torch.exp(-self.log_vars[1])
        precision3 = torch.exp(-self.log_vars[2])
        
        total_loss = (precision1 * classification_loss + self.log_vars[0] + 
                     precision2 * amplitude_loss + self.log_vars[1] + 
                     precision3 * latency_loss + self.log_vars[2])
        
        return total_loss


def create_model(config: dict) -> ImprovedPTSDClassifier:
    """
    Create model instance with configuration
    
    Args:
        config: Model configuration dictionary
        
    Returns:
        Initialized model
    """
    model = ImprovedPTSDClassifier(
        input_channels=config.get('input_channels', 64),
        num_classes=config.get('num_classes', 2),
        d_model=config.get('d_model', 256),
        nhead=config.get('nhead', 8),
        num_transformer_layers=config.get('num_transformer_layers', 6),
        enable_multitask=config.get('enable_multitask', False)
    )
    
    return model


if __name__ == "__main__":
    # Example usage
    config = {
        'input_channels': 64,
        'num_classes': 2,
        'd_model': 256,
        'nhead': 8,
        'num_transformer_layers': 6,
        'enable_multitask': True
    }
    
    model = create_model(config)
    
    # Test forward pass
    batch_size = 8
    channels = 64
    time_points = 512
    
    x = torch.randn(batch_size, channels, time_points)
    outputs = model(x)
    
    print("Model outputs:")
    for key, value in outputs.items():
        if torch.is_tensor(value):
            print(f"{key}: {value.shape}")
        else:
            print(f"{key}: {value}")
    
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")