# 改进的PTSD P300分类模型

基于CNN+Transformer架构的增强型PTSD（创伤后应激障碍）P300分类模型，用于EEG信号的智能诊断。

## 🚀 核心特性

- **多尺度CNN特征提取**：捕获不同时间尺度的EEG特征
- **增强Transformer编码器**：集成位置编码和CLS token的全局序列建模
- **注意力特征融合**：自适应特征选择和融合机制
- **多任务学习**：同时进行分类、P300振幅和潜伏期预测
- **高级正则化**：多层次正则化技术防止过拟合
- **完整训练流水线**：从数据预处理到模型评估的端到端解决方案

## 📊 模型架构

```
EEG输入 → 多尺度CNN → 增强Transformer → 注意力融合 → 多任务输出
   ↓            ↓             ↓            ↓          ↓
64通道×512点  时间特征提取   全局序列建模   特征融合    PTSD分类
                                                    P300振幅
                                                    P300潜伏期
```

## 🔧 主要改进

### 相比原始模型的提升：

| 组件 | 原始模型 | 改进模型 | 提升效果 |
|------|----------|----------|----------|
| **特征提取** | 单尺度CNN | 多尺度CNN (25/13/7ms窗口) | 更丰富的时间特征 |
| **序列建模** | 基础Transformer | 增强Transformer + CLS Token | 更好的全局建模能力 |
| **特征融合** | 简单拼接 | 多头注意力融合 | 自适应特征选择 |
| **学习策略** | 单任务 | 多任务学习 | 更全面的特征利用 |
| **正则化** | 基础Dropout | 多层次正则化 | 更强的泛化能力 |

## 📦 安装依赖

```bash
pip install -r requirements.txt
```

## 🏃‍♂️ 快速开始

### 1. 基本使用

```python
from improved_model import create_model
from training_pipeline import PTSDTrainer

# 模型配置
model_config = {
    'input_channels': 64,
    'num_classes': 2,
    'd_model': 256,
    'nhead': 8,
    'num_transformer_layers': 6,
    'enable_multitask': True
}

# 训练配置
training_config = {
    'batch_size': 32,
    'learning_rate': 1e-4,
    'weight_decay': 1e-5,
    'num_epochs': 100,
    'patience': 15,
    'use_augmentation': True
}

# 创建和训练模型
model = create_model(model_config)
trainer = PTSDTrainer(model_config, training_config)
history = trainer.train(X_train, y_train, amplitudes, latencies)
```

### 2. 模型评估

```python
# 评估模型性能
results = trainer.evaluate(X_test, y_test, amplitudes_test, latencies_test)

# 可视化训练历史
trainer.plot_training_history()
```

### 3. 生成架构图

```python
# 创建模型架构可视化
python3 architecture_diagram.py  # 需要matplotlib环境
```

## 📁 项目结构

```
P300PTSDmodel/
├── improved_model.py              # 改进的模型架构
├── training_pipeline.py           # 完整训练流水线
├── architecture_diagram.py        # 架构图生成脚本
├── model_improvements_documentation.md  # 详细技术文档
├── requirements.txt               # 依赖包列表
└── README.md                     # 项目说明
```

## 🎯 核心技术特性

### 多尺度CNN特征提取
- **时间窗口**：25ms、13ms、7ms (@500Hz)
- **深度可分离卷积**：降低参数量，提升效率
- **自适应池化**：固定输出序列长度

### 增强Transformer编码器
- **位置编码**：Sin/Cos位置嵌入
- **CLS Token**：全局序列表示学习
- **多头注意力**：8个注意力头，捕获复杂依赖

### 多任务学习
- **主任务**：PTSD vs 健康对照分类
- **辅助任务**：P300振幅和潜伏期回归
- **不确定性加权**：自动平衡多任务贡献

### 数据增强技术
- **高斯噪声添加** (std=0.01)
- **时间平移** (±10个时间点)
- **幅度缩放** (0.9-1.1倍)

## 📈 性能指标

模型评估包括以下指标：

- **分类性能**：准确率、AUC、敏感性、特异性
- **回归性能**：P300振幅/潜伏期的平均绝对误差
- **可视化分析**：ROC曲线、混淆矩阵、注意力权重

## 🧠 生物学意义

### P300成分特征
- **正常范围**：刺激后250-450ms
- **PTSD变化**：振幅降低、潜伏期延迟
- **临床价值**：客观的神经生理学指标

### 多尺度分析优势
- **短时窗 (7ms)**：捕获快速瞬态特征
- **中时窗 (13ms)**：平衡时间和频率分辨率
- **长时窗 (25ms)**：捕获低频振荡模式

## 🔬 技术创新

1. **EEG特异性设计**：针对脑电信号特点的多尺度建模
2. **NLP技术迁移**：CLS Token机制应用于EEG分析
3. **自适应多任务**：不确定性加权的联合学习
4. **端到端优化**：从信号预处理到多维度输出

## 📚 详细文档

更多技术细节请参考：
- [详细技术文档](model_improvements_documentation.md)
- [模型架构图](improved_model_architecture.png)
- [对比分析图](model_comparison.png)

## 🚀 未来发展

- **Vision Transformer**：探索ViT在EEG的应用
- **跨模态学习**：结合其他生理信号
- **图神经网络**：利用EEG通道空间关系
- **可解释性增强**：更深入的模型解释

## 📜 引用

如果此模型对您的研究有帮助，请考虑引用：

```bibtex
@misc{improved_ptsd_model_2024,
  title={Improved CNN+Transformer Model for PTSD P300 Classification},
  author={[Your Name]},
  year={2024},
  url={https://github.com/[your-repo]/P300PTSDmodel}
}
```

## 📞 联系方式

如有问题或建议，请通过以下方式联系：
- 提交Issue：[GitHub Issues](https://github.com/[your-repo]/P300PTSDmodel/issues)
- 邮箱：[your-email@domain.com]

---

**免责声明**：本模型仅用于研究目的，不应直接用于临床诊断。实际应用需要经过严格的临床验证。