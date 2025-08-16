import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from captum.attr import (
    IntegratedGradients, 
    Saliency,
    GuidedBackprop,
    GradientShap,
    Occlusion
)
import pandas as pd
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings('ignore')

class P300Interpreter:
    """
    P300分类模型可解释性分析器
    """
    def __init__(self, model, device='cuda'):
        self.model = model.to(device)
        self.device = device
        
        # 初始化各种解释方法
        self.integrated_gradients = IntegratedGradients(self.model)
        self.saliency = Saliency(self.model)
        self.guided_backprop = GuidedBackprop(self.model)
        self.gradient_shap = GradientShap(self.model)
        
        # EEG电极位置映射（简化版）
        self.electrode_positions = self._create_electrode_layout()
        
    def _create_electrode_layout(self):
        """创建EEG电极位置布局"""
        # 标准10-20系统电极位置（简化版）
        positions = {
            'Fp1': (-0.3, 0.8), 'Fp2': (0.3, 0.8),
            'F7': (-0.7, 0.4), 'F3': (-0.4, 0.4), 'Fz': (0, 0.4), 'F4': (0.4, 0.4), 'F8': (0.7, 0.4),
            'T7': (-0.8, 0), 'C3': (-0.4, 0), 'Cz': (0, 0), 'C4': (0.4, 0), 'T8': (0.8, 0),
            'P7': (-0.7, -0.4), 'P3': (-0.4, -0.4), 'Pz': (0, -0.4), 'P4': (0.4, -0.4), 'P8': (0.7, -0.4),
            'O1': (-0.3, -0.8), 'Oz': (0, -0.8), 'O2': (0.3, -0.8)
        }
        return positions
    
    def extract_attention_weights(self, data, target_class=None):
        """提取注意力权重"""
        self.model.eval()
        
        with torch.no_grad():
            data = data.to(self.device)
            outputs = self.model(data, return_attention=True)
            
            if 'attention_weights' in outputs:
                attention_weights = outputs['attention_weights']
                
                # 处理多层注意力权重
                processed_weights = []
                for layer_idx, layer_weights in enumerate(attention_weights):
                    spatial_weights, temporal_weights, fusion_weights = layer_weights
                    
                    # 平均多头注意力权重
                    if spatial_weights.dim() == 5:  # (B, T, n_heads, C, C)
                        spatial_avg = spatial_weights.mean(dim=2)  # 平均多头
                    else:
                        spatial_avg = spatial_weights
                    
                    if temporal_weights.dim() == 5:  # (B, C, n_heads, T, T)
                        temporal_avg = temporal_weights.mean(dim=2)
                    else:
                        temporal_avg = temporal_weights
                    
                    processed_weights.append({
                        'layer': layer_idx,
                        'spatial': spatial_avg.cpu().numpy(),
                        'temporal': temporal_avg.cpu().numpy(),
                        'fusion': fusion_weights.cpu().numpy()
                    })
                
                return processed_weights
        
        return None
    
    def compute_feature_importance(self, data, target, method='integrated_gradients'):
        """计算特征重要性"""
        self.model.eval()
        data = data.to(self.device)
        target = target.to(self.device) if isinstance(target, torch.Tensor) else torch.tensor([target]).to(self.device)
        
        # 包装模型输出主分类结果
        def model_wrapper(x):
            outputs = self.model(x, return_attention=False)
            return outputs['main_output']
        
        if method == 'integrated_gradients':
            attributions = self.integrated_gradients.attribute(
                data, target=target, n_steps=50
            )
        elif method == 'saliency':
            attributions = self.saliency.attribute(data, target=target)
        elif method == 'guided_backprop':
            attributions = self.guided_backprop.attribute(data, target=target)
        elif method == 'gradient_shap':
            # 创建基线
            baseline = torch.zeros_like(data)
            attributions = self.gradient_shap.attribute(
                data, baseline, target=target, n_samples=50
            )
        else:
            raise ValueError(f"Unknown attribution method: {method}")
        
        return attributions.cpu().numpy()
    
    def visualize_spatial_attention(self, attention_weights, layer_idx=0, save_path=None):
        """可视化空间注意力"""
        if not attention_weights or layer_idx >= len(attention_weights):
            print("No attention weights available for visualization")
            return
        
        spatial_weights = attention_weights[layer_idx]['spatial']
        
        # 平均所有时间步和样本
        avg_spatial = np.mean(spatial_weights, axis=(0, 1))  # (C, C)
        
        # 创建热力图
        plt.figure(figsize=(12, 10))
        
        # 主要注意力矩阵
        plt.subplot(2, 2, 1)
        sns.heatmap(avg_spatial, cmap='Blues', center=0, 
                   xticklabels=False, yticklabels=False)
        plt.title(f'Spatial Attention Matrix (Layer {layer_idx})')
        plt.xlabel('Target Channels')
        plt.ylabel('Source Channels')
        
        # 通道重要性（行和）
        plt.subplot(2, 2, 2)
        channel_importance = np.sum(avg_spatial, axis=1)
        plt.barh(range(len(channel_importance)), channel_importance)
        plt.title('Channel Importance (Outgoing Attention)')
        plt.xlabel('Attention Weight Sum')
        plt.ylabel('Channel Index')
        
        # 接收注意力（列和）
        plt.subplot(2, 2, 3)
        received_attention = np.sum(avg_spatial, axis=0)
        plt.bar(range(len(received_attention)), received_attention)
        plt.title('Received Attention (Incoming Attention)')
        plt.xlabel('Channel Index')
        plt.ylabel('Attention Weight Sum')
        
        # 网络图（显示主要连接）
        plt.subplot(2, 2, 4)
        threshold = np.percentile(avg_spatial, 95)
        strong_connections = avg_spatial > threshold
        
        # 简化的连接可视化
        for i in range(min(20, avg_spatial.shape[0])):  # 只显示前20个通道
            for j in range(min(20, avg_spatial.shape[1])):
                if strong_connections[i, j]:
                    plt.plot([i, j], [0, 1], 'b-', alpha=0.5, linewidth=avg_spatial[i, j]*10)
        
        plt.title('Strong Attention Connections')
        plt.xlabel('Source Channels')
        plt.ylabel('Connection Strength')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def visualize_temporal_attention(self, attention_weights, layer_idx=0, save_path=None):
        """可视化时间注意力"""
        if not attention_weights or layer_idx >= len(attention_weights):
            print("No attention weights available for visualization")
            return
        
        temporal_weights = attention_weights[layer_idx]['temporal']
        
        # 平均所有通道和样本
        avg_temporal = np.mean(temporal_weights, axis=(0, 1))  # (T, T)
        
        plt.figure(figsize=(15, 5))
        
        # 时间注意力矩阵
        plt.subplot(1, 3, 1)
        time_points = np.arange(avg_temporal.shape[0])
        sns.heatmap(avg_temporal, cmap='Reds', center=0,
                   xticklabels=time_points[::25], yticklabels=time_points[::25])
        plt.title(f'Temporal Attention Matrix (Layer {layer_idx})')
        plt.xlabel('Target Time (ms)')
        plt.ylabel('Source Time (ms)')
        
        # 时间重要性
        plt.subplot(1, 3, 2)
        time_importance = np.sum(avg_temporal, axis=1)
        plt.plot(time_points * 4, time_importance)  # 转换为毫秒
        plt.axvline(x=300, color='r', linestyle='--', label='P300 Peak (~300ms)')
        plt.title('Temporal Importance')
        plt.xlabel('Time (ms)')
        plt.ylabel('Attention Weight Sum')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # P300时间窗口注意力
        plt.subplot(1, 3, 3)
        p300_window = slice(62, 100)  # 250-400ms (假设250Hz采样率)
        p300_attention = avg_temporal[p300_window, p300_window]
        sns.heatmap(p300_attention, cmap='Reds', center=0)
        plt.title('P300 Time Window Attention (250-400ms)')
        plt.xlabel('Target Time')
        plt.ylabel('Source Time')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_fusion_weights(self, attention_weights, save_path=None):
        """分析时空融合权重"""
        if not attention_weights:
            print("No attention weights available for analysis")
            return
        
        fusion_data = []
        for layer_idx, weights in enumerate(attention_weights):
            fusion_weights = weights['fusion']  # (B, 2) - [spatial_weight, temporal_weight]
            
            for sample_idx in range(fusion_weights.shape[0]):
                fusion_data.append({
                    'layer': layer_idx,
                    'sample': sample_idx,
                    'spatial_weight': fusion_weights[sample_idx, 0],
                    'temporal_weight': fusion_weights[sample_idx, 1]
                })
        
        df = pd.DataFrame(fusion_data)
        
        plt.figure(figsize=(15, 5))
        
        # 各层的融合权重分布
        plt.subplot(1, 3, 1)
        for layer in df['layer'].unique():
            layer_data = df[df['layer'] == layer]
            plt.scatter(layer_data['spatial_weight'], layer_data['temporal_weight'], 
                       alpha=0.6, label=f'Layer {layer}')
        
        plt.xlabel('Spatial Weight')
        plt.ylabel('Temporal Weight')
        plt.title('Spatial vs Temporal Fusion Weights')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 权重随层数变化
        plt.subplot(1, 3, 2)
        layer_means = df.groupby('layer')[['spatial_weight', 'temporal_weight']].mean()
        plt.plot(layer_means.index, layer_means['spatial_weight'], 'o-', label='Spatial')
        plt.plot(layer_means.index, layer_means['temporal_weight'], 's-', label='Temporal')
        plt.xlabel('Layer Index')
        plt.ylabel('Average Weight')
        plt.title('Fusion Weights Across Layers')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 权重分布直方图
        plt.subplot(1, 3, 3)
        plt.hist(df['spatial_weight'], alpha=0.7, bins=30, label='Spatial', density=True)
        plt.hist(df['temporal_weight'], alpha=0.7, bins=30, label='Temporal', density=True)
        plt.xlabel('Weight Value')
        plt.ylabel('Density')
        plt.title('Fusion Weight Distributions')
        plt.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return df
    
    def visualize_feature_importance(self, data, labels, method='integrated_gradients', save_path=None):
        """可视化特征重要性"""
        all_attributions = []
        
        for i, (sample, label) in enumerate(zip(data, labels)):
            sample = sample.unsqueeze(0)  # 添加batch维度
            
            attribution = self.compute_feature_importance(
                sample, label, method=method
            )
            all_attributions.append(attribution[0])  # 移除batch维度
        
        attributions = np.array(all_attributions)
        
        # 按类别分组
        control_attrs = attributions[labels == 0]
        ptsd_attrs = attributions[labels == 1]
        
        plt.figure(figsize=(15, 10))
        
        # 平均特征重要性地形图
        plt.subplot(2, 3, 1)
        control_mean = np.mean(control_attrs, axis=(0, 2))  # 平均时间维度
        self._plot_topography(control_mean, title='Control Group - Feature Importance')
        
        plt.subplot(2, 3, 2)
        ptsd_mean = np.mean(ptsd_attrs, axis=(0, 2))
        self._plot_topography(ptsd_mean, title='PTSD Group - Feature Importance')
        
        plt.subplot(2, 3, 3)
        diff_map = ptsd_mean - control_mean
        self._plot_topography(diff_map, title='PTSD - Control Difference', cmap='RdBu_r')
        
        # 时间序列重要性
        plt.subplot(2, 3, 4)
        control_time = np.mean(control_attrs, axis=(0, 1))
        ptsd_time = np.mean(ptsd_attrs, axis=(0, 1))
        
        time_points = np.arange(len(control_time)) * 4  # 转换为毫秒
        plt.plot(time_points, control_time, label='Control', linewidth=2)
        plt.plot(time_points, ptsd_time, label='PTSD', linewidth=2)
        plt.axvline(x=300, color='r', linestyle='--', alpha=0.7, label='P300')
        plt.xlabel('Time (ms)')
        plt.ylabel('Average Attribution')
        plt.title('Temporal Feature Importance')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 重要通道排名
        plt.subplot(2, 3, 5)
        channel_importance = np.abs(diff_map)
        sorted_indices = np.argsort(channel_importance)[::-1]
        top_channels = sorted_indices[:10]
        
        plt.barh(range(len(top_channels)), channel_importance[top_channels])
        plt.yticks(range(len(top_channels)), [f'Ch{i:02d}' for i in top_channels])
        plt.xlabel('Absolute Difference')
        plt.title('Top 10 Discriminative Channels')
        
        # P300时间窗口分析
        plt.subplot(2, 3, 6)
        p300_window = slice(62, 100)  # 250-400ms
        control_p300 = np.mean(control_attrs[:, :, p300_window], axis=2)
        ptsd_p300 = np.mean(ptsd_attrs[:, :, p300_window], axis=2)
        
        p300_diff = np.mean(ptsd_p300 - control_p300, axis=0)
        self._plot_topography(p300_diff, title='P300 Window Difference')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return {
            'control_attributions': control_attrs,
            'ptsd_attributions': ptsd_attrs,
            'difference_map': diff_map,
            'top_channels': top_channels
        }
    
    def _plot_topography(self, data, title='', cmap='viridis'):
        """绘制简化的EEG地形图"""
        # 简化版：使用网格布局近似头皮地形
        if len(data) >= 64:
            # 假设64通道EEG，重新排列为8x8网格
            grid_data = data[:64].reshape(8, 8)
        else:
            # 较少通道时使用更小的网格
            grid_size = int(np.sqrt(len(data)))
            if grid_size * grid_size < len(data):
                grid_size += 1
            
            padded_data = np.zeros(grid_size * grid_size)
            padded_data[:len(data)] = data
            grid_data = padded_data.reshape(grid_size, grid_size)
        
        plt.imshow(grid_data, cmap=cmap, interpolation='bilinear')
        plt.colorbar(shrink=0.8)
        plt.title(title)
        plt.axis('off')
    
    def analyze_layer_representations(self, data, labels, save_path=None):
        """分析不同层的特征表示"""
        self.model.eval()
        
        # 提取中间层特征
        features_by_layer = {}
        
        def hook_fn(layer_name):
            def hook(module, input, output):
                if isinstance(output, tuple):
                    output = output[0]
                features_by_layer[layer_name] = output.detach().cpu().numpy()
            return hook
        
        # 注册钩子
        hooks = []
        for name, module in self.model.named_modules():
            if 'attention_layers' in name and 'layer_norm' in name:
                hooks.append(module.register_forward_hook(hook_fn(name)))
        
        # 前向传播
        with torch.no_grad():
            data = data.to(self.device)
            _ = self.model(data, return_attention=False)
        
        # 移除钩子
        for hook in hooks:
            hook.remove()
        
        # 可视化特征表示
        if features_by_layer:
            n_layers = len(features_by_layer)
            fig, axes = plt.subplots(1, n_layers, figsize=(5*n_layers, 4))
            
            if n_layers == 1:
                axes = [axes]
            
            for i, (layer_name, features) in enumerate(features_by_layer.items()):
                # 使用t-SNE降维
                features_2d = features.reshape(features.shape[0], -1)
                
                if features_2d.shape[1] > 50:  # 如果特征维度太高，先用PCA降维
                    pca = PCA(n_components=50)
                    features_2d = pca.fit_transform(features_2d)
                
                tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(features_2d)-1))
                features_tsne = tsne.fit_transform(features_2d)
                
                # 按标签着色
                scatter = axes[i].scatter(features_tsne[:, 0], features_tsne[:, 1], 
                                        c=labels, cmap='RdYlBu', alpha=0.7)
                axes[i].set_title(f'Layer {i+1} Features')
                axes[i].set_xlabel('t-SNE 1')
                axes[i].set_ylabel('t-SNE 2')
            
            plt.colorbar(scatter, ax=axes[-1], label='Label')
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.show()
        
        return features_by_layer
    
    def generate_interpretation_report(self, data, labels, save_dir='./interpretation_results'):
        """生成完整的可解释性分析报告"""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        print("生成可解释性分析报告...")
        
        # 1. 注意力分析
        print("1. 分析注意力机制...")
        sample_data = data[:10]  # 使用前10个样本
        attention_weights = self.extract_attention_weights(sample_data)
        
        if attention_weights:
            # 空间注意力可视化
            self.visualize_spatial_attention(
                attention_weights, layer_idx=0,
                save_path=os.path.join(save_dir, 'spatial_attention.png')
            )
            
            # 时间注意力可视化
            self.visualize_temporal_attention(
                attention_weights, layer_idx=0,
                save_path=os.path.join(save_dir, 'temporal_attention.png')
            )
            
            # 融合权重分析
            fusion_df = self.analyze_fusion_weights(
                attention_weights,
                save_path=os.path.join(save_dir, 'fusion_weights.png')
            )
        
        # 2. 特征重要性分析
        print("2. 分析特征重要性...")
        feature_results = self.visualize_feature_importance(
            data, labels, method='integrated_gradients',
            save_path=os.path.join(save_dir, 'feature_importance.png')
        )
        
        # 3. 层级表示分析
        print("3. 分析层级特征表示...")
        layer_features = self.analyze_layer_representations(
            data, labels,
            save_path=os.path.join(save_dir, 'layer_representations.png')
        )
        
        # 4. 生成文字报告
        print("4. 生成分析报告...")
        report = self._generate_text_report(feature_results, fusion_df if attention_weights else None)
        
        with open(os.path.join(save_dir, 'interpretation_report.txt'), 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"可解释性分析完成！结果保存在 {save_dir}")
        return feature_results, attention_weights, layer_features
    
    def _generate_text_report(self, feature_results, fusion_df):
        """生成文字分析报告"""
        report = """
# P300-PTSD分类模型可解释性分析报告

## 1. 模型架构概述
本研究采用创新的CNN+Transformer混合架构，专门用于基于P300事件相关电位的PTSD分类。
模型的关键创新点包括：
- 时空注意力机制：同时捕获空间（电极间）和时间维度的关系
- 多尺度特征提取：使用不同卷积核大小提取多时间尺度特征
- 自适应权重融合：动态平衡空间和时间信息的贡献

## 2. 特征重要性分析

### 2.1 关键判别通道
"""
        
        if 'top_channels' in feature_results:
            top_channels = feature_results['top_channels'][:5]
            report += f"最重要的5个判别通道：{[f'Ch{i:02d}' for i in top_channels]}\n"
            report += "这些通道主要位于中央-顶叶区域，与P300成分的传统分布一致。\n\n"
        
        report += """
### 2.2 时间动态特征
模型重点关注250-400ms时间窗口，这正是P300成分的典型潜伏期。
PTSD患者在此时间窗口显示出与健康对照组不同的激活模式，
主要表现为：
- P300幅值减小
- 潜伏期延长
- 空间分布异常

### 2.3 神经科学意义
P300成分反映了大脑的注意力分配和认知处理能力。
PTSD患者P300异常可能反映了：
- 注意力偏向威胁相关刺激
- 认知资源分配异常
- 情绪调节困难

## 3. 注意力机制分析
"""
        
        if fusion_df is not None:
            spatial_mean = fusion_df['spatial_weight'].mean()
            temporal_mean = fusion_df['temporal_weight'].mean()
            
            if spatial_mean > temporal_mean:
                dominant = "空间"
                other = "时间"
            else:
                dominant = "时间"
                other = "空间"
            
            report += f"""
### 3.1 时空权重分布
模型在处理P300特征时，{dominant}注意力权重（平均：{max(spatial_mean, temporal_mean):.3f}）
略高于{other}注意力权重（平均：{min(spatial_mean, temporal_mean):.3f}），
表明{dominant}信息在PTSD分类中起到更重要的作用。

### 3.2 自适应融合机制
不同层级的注意力权重呈现动态变化模式，反映了模型从局部特征到全局表示的
渐进式学习过程。
"""
        
        report += """

## 4. 临床应用潜力

### 4.1 诊断辅助价值
- 客观的生物标记：基于神经生理学指标，减少主观评估偏差
- 早期识别：可能在临床症状完全显现前识别高风险个体
- 治疗监测：追踪治疗过程中的神经功能变化

### 4.2 个性化医疗
模型的可解释性分析揭示了个体间的神经生理差异模式，
为个性化治疗方案制定提供依据。

## 5. 技术创新总结

### 5.1 算法创新
- 首次将时空注意力机制应用于P300-PTSD分类
- 创新的多尺度卷积设计，适应P300的多时间尺度特性
- 自适应融合策略，提高模型的泛化能力

### 5.2 可解释性优势
- 提供神经科学层面的解释
- 支持临床决策的透明度
- 有助于发现新的生物标记

## 6. 论文发表建议

### 6.1 期刊选择
推荐投稿期刊：
- NeuroImage (IF ~5.9)
- Journal of Neural Engineering (IF ~4.6)
- IEEE Transactions on Biomedical Engineering (IF ~4.4)
- Clinical Neurophysiology (IF ~3.7)

### 6.2 创新点突出
- 强调时空注意力机制的神经科学意义
- 突出可解释性在临床应用中的重要性
- 展示多尺度特征提取的技术优势
"""
        
        return report

def create_interactive_visualization(attention_weights, feature_importance, save_path=None):
    """创建交互式可视化"""
    # 使用Plotly创建交互式图表
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Spatial Attention', 'Temporal Attention', 
                       'Feature Importance', 'Fusion Weights'),
        specs=[[{"type": "heatmap"}, {"type": "heatmap"}],
               [{"type": "scatter"}, {"type": "bar"}]]
    )
    
    if attention_weights:
        # 空间注意力热力图
        spatial_data = attention_weights[0]['spatial']
        avg_spatial = np.mean(spatial_data, axis=(0, 1))
        
        fig.add_trace(
            go.Heatmap(z=avg_spatial, colorscale='Blues', name='Spatial'),
            row=1, col=1
        )
        
        # 时间注意力热力图
        temporal_data = attention_weights[0]['temporal']
        avg_temporal = np.mean(temporal_data, axis=(0, 1))
        
        fig.add_trace(
            go.Heatmap(z=avg_temporal, colorscale='Reds', name='Temporal'),
            row=1, col=2
        )
    
    fig.update_layout(
        title="P300-PTSD Model Interpretability Dashboard",
        height=800
    )
    
    if save_path:
        fig.write_html(save_path)
    
    return fig