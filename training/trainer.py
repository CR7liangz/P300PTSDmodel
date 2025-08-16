import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
import numpy as np
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                           confusion_matrix, roc_auc_score, classification_report)
import wandb
import json
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import time

class FocalLoss(nn.Module):
    """
    Focal Loss用于处理类别不平衡问题
    """
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss

class ContrastiveLoss(nn.Module):
    """
    对比学习损失，用于学习更好的特征表示
    """
    def __init__(self, temperature=0.07, base_temperature=0.07):
        super(ContrastiveLoss, self).__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature
        
    def forward(self, features, labels):
        batch_size = features.shape[0]
        labels = labels.contiguous().view(-1, 1)
        
        # 计算相似度矩阵
        anchor_dot_contrast = torch.div(
            torch.matmul(features, features.T), self.temperature)
        
        # 归一化
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        
        # 创建掩码
        mask = torch.eq(labels, labels.T).float()
        
        # 移除对角线元素
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size).view(-1, 1).to(mask.device),
            0
        )
        mask = mask * logits_mask
        
        # 计算概率
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
        
        # 计算损失
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(1, batch_size).mean()
        
        return loss

class P300Trainer:
    """
    P300分类模型训练器
    """
    def __init__(self, 
                 model,
                 device='cuda',
                 use_wandb=True,
                 save_dir='./checkpoints',
                 experiment_name='p300_ptsd_classification'):
        
        self.model = model.to(device)
        self.device = device
        self.use_wandb = use_wandb
        self.save_dir = save_dir
        self.experiment_name = experiment_name
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 初始化损失函数
        self.focal_loss = FocalLoss(alpha=1, gamma=2)
        self.contrastive_loss = ContrastiveLoss(temperature=0.07)
        self.cross_entropy = nn.CrossEntropyLoss()
        
        # 训练历史
        self.history = defaultdict(list)
        
        # 最佳模型
        self.best_val_auc = 0.0
        self.best_model_path = None
        
    def setup_training(self, 
                      train_loader, 
                      val_loader, 
                      test_loader,
                      class_weights=None,
                      learning_rate=1e-3,
                      weight_decay=1e-4,
                      scheduler_type='plateau'):
        
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        # 设置优化器
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.999)
        )
        
        # 设置学习率调度器
        if scheduler_type == 'plateau':
            self.scheduler = ReduceLROnPlateau(
                self.optimizer, mode='max', factor=0.5, 
                patience=10, verbose=True, min_lr=1e-6
            )
        elif scheduler_type == 'cosine':
            self.scheduler = CosineAnnealingLR(
                self.optimizer, T_max=100, eta_min=1e-6
            )
        
        # 设置类别权重
        if class_weights is not None:
            self.class_weights = class_weights.to(self.device)
            self.weighted_ce = nn.CrossEntropyLoss(weight=self.class_weights)
        else:
            self.weighted_ce = self.cross_entropy
            
        # 初始化wandb
        if self.use_wandb:
            wandb.init(
                project="ptsd-p300-classification",
                name=self.experiment_name,
                config={
                    "learning_rate": learning_rate,
                    "weight_decay": weight_decay,
                    "scheduler": scheduler_type,
                    "model_type": "CNN_Transformer"
                }
            )
    
    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        predictions = []
        true_labels = []
        
        progress_bar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}')
        
        for batch_idx, (data, labels) in enumerate(progress_bar):
            data, labels = data.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            # 前向传播
            outputs = self.model(data, return_attention=False)
            main_output = outputs['main_output']
            aux_output = outputs['aux_output']
            
            # 计算损失
            main_loss = self.focal_loss(main_output, labels)
            aux_loss = self.weighted_ce(aux_output, labels)
            
            # 如果有特征输出，添加对比损失
            if 'features' in outputs:
                features = outputs['features']
                features = nn.functional.normalize(features, dim=1)
                contrastive_loss = self.contrastive_loss(features, labels)
                total_loss = main_loss + 0.3 * aux_loss + 0.1 * contrastive_loss
            else:
                total_loss = main_loss + 0.3 * aux_loss
            
            # 反向传播
            total_loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            running_loss += total_loss.item()
            
            # 记录预测结果
            with torch.no_grad():
                pred = torch.argmax(main_output, dim=1)
                predictions.extend(pred.cpu().numpy())
                true_labels.extend(labels.cpu().numpy())
            
            # 更新进度条
            progress_bar.set_postfix({
                'Loss': f'{total_loss.item():.4f}',
                'Avg Loss': f'{running_loss/(batch_idx+1):.4f}'
            })
        
        # 计算训练指标
        train_acc = accuracy_score(true_labels, predictions)
        avg_loss = running_loss / len(self.train_loader)
        
        return avg_loss, train_acc
    
    def validate_epoch(self):
        """验证一个epoch"""
        self.model.eval()
        running_loss = 0.0
        predictions = []
        true_labels = []
        probabilities = []
        
        with torch.no_grad():
            for data, labels in self.val_loader:
                data, labels = data.to(self.device), labels.to(self.device)
                
                outputs = self.model(data, return_attention=False)
                main_output = outputs['main_output']
                aux_output = outputs['aux_output']
                
                # 计算损失
                main_loss = self.focal_loss(main_output, labels)
                aux_loss = self.weighted_ce(aux_output, labels)
                total_loss = main_loss + 0.3 * aux_loss
                
                running_loss += total_loss.item()
                
                # 记录预测结果
                pred = torch.argmax(main_output, dim=1)
                prob = torch.softmax(main_output, dim=1)[:, 1]  # 正类概率
                
                predictions.extend(pred.cpu().numpy())
                true_labels.extend(labels.cpu().numpy())
                probabilities.extend(prob.cpu().numpy())
        
        # 计算验证指标
        val_acc = accuracy_score(true_labels, predictions)
        val_auc = roc_auc_score(true_labels, probabilities)
        avg_loss = running_loss / len(self.val_loader)
        
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, predictions, average='binary'
        )
        
        return avg_loss, val_acc, val_auc, precision, recall, f1
    
    def train(self, epochs=100, early_stopping_patience=20):
        """完整的训练流程"""
        print(f"开始训练 {epochs} epochs...")
        
        best_val_auc = 0.0
        patience_counter = 0
        
        for epoch in range(epochs):
            start_time = time.time()
            
            # 训练
            train_loss, train_acc = self.train_epoch(epoch)
            
            # 验证
            val_loss, val_acc, val_auc, val_precision, val_recall, val_f1 = self.validate_epoch()
            
            # 更新学习率
            if hasattr(self.scheduler, 'step'):
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_auc)
                else:
                    self.scheduler.step()
            
            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['val_auc'].append(val_auc)
            self.history['val_precision'].append(val_precision)
            self.history['val_recall'].append(val_recall)
            self.history['val_f1'].append(val_f1)
            
            epoch_time = time.time() - start_time
            
            # 打印进度
            print(f'Epoch {epoch+1}/{epochs} ({epoch_time:.2f}s)')
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val AUC: {val_auc:.4f}')
            print(f'Val Precision: {val_precision:.4f}, Val Recall: {val_recall:.4f}, Val F1: {val_f1:.4f}')
            print('-' * 60)
            
            # wandb记录
            if self.use_wandb:
                wandb.log({
                    'epoch': epoch + 1,
                    'train_loss': train_loss,
                    'train_acc': train_acc,
                    'val_loss': val_loss,
                    'val_acc': val_acc,
                    'val_auc': val_auc,
                    'val_precision': val_precision,
                    'val_recall': val_recall,
                    'val_f1': val_f1,
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                })
            
            # 保存最佳模型
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                self.best_val_auc = val_auc
                patience_counter = 0
                
                # 保存模型
                model_path = os.path.join(self.save_dir, 'best_model.pth')
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_auc': val_auc,
                    'history': self.history
                }, model_path)
                self.best_model_path = model_path
                
                print(f'新的最佳模型保存于: {model_path} (AUC: {val_auc:.4f})')
            else:
                patience_counter += 1
            
            # 早停
            if patience_counter >= early_stopping_patience:
                print(f'早停于epoch {epoch + 1}，最佳AUC: {best_val_auc:.4f}')
                break
        
        print(f'训练完成！最佳验证AUC: {best_val_auc:.4f}')
        return self.history
    
    def evaluate(self, data_loader, dataset_name='Test'):
        """评估模型性能"""
        if self.best_model_path:
            # 加载最佳模型
            checkpoint = torch.load(self.best_model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
        
        self.model.eval()
        predictions = []
        true_labels = []
        probabilities = []
        all_features = []
        
        print(f'评估 {dataset_name} 数据集...')
        
        with torch.no_grad():
            for data, labels in tqdm(data_loader, desc=f'Evaluating {dataset_name}'):
                data, labels = data.to(self.device), labels.to(self.device)
                
                outputs = self.model(data, return_attention=True)
                main_output = outputs['main_output']
                features = outputs.get('features', None)
                
                pred = torch.argmax(main_output, dim=1)
                prob = torch.softmax(main_output, dim=1)[:, 1]
                
                predictions.extend(pred.cpu().numpy())
                true_labels.extend(labels.cpu().numpy())
                probabilities.extend(prob.cpu().numpy())
                
                if features is not None:
                    all_features.extend(features.cpu().numpy())
        
        # 计算详细指标
        accuracy = accuracy_score(true_labels, predictions)
        auc = roc_auc_score(true_labels, probabilities)
        
        precision, recall, f1, support = precision_recall_fscore_support(
            true_labels, predictions, average=None
        )
        
        # 混淆矩阵
        cm = confusion_matrix(true_labels, predictions)
        
        # 分类报告
        report = classification_report(true_labels, predictions, 
                                     target_names=['Control', 'PTSD'])
        
        results = {
            'accuracy': accuracy,
            'auc': auc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': support,
            'confusion_matrix': cm,
            'classification_report': report,
            'predictions': predictions,
            'true_labels': true_labels,
            'probabilities': probabilities
        }
        
        if all_features:
            results['features'] = np.array(all_features)
        
        # 打印结果
        print(f'\n{dataset_name} 数据集评估结果:')
        print(f'准确率: {accuracy:.4f}')
        print(f'AUC: {auc:.4f}')
        print(f'精确率 (Control/PTSD): {precision[0]:.4f} / {precision[1]:.4f}')
        print(f'召回率 (Control/PTSD): {recall[0]:.4f} / {recall[1]:.4f}')
        print(f'F1分数 (Control/PTSD): {f1[0]:.4f} / {f1[1]:.4f}')
        print(f'\n分类报告:\n{report}')
        
        # 保存结果
        results_path = os.path.join(self.save_dir, f'{dataset_name.lower()}_results.json')
        
        # 准备可序列化的结果
        serializable_results = {
            'accuracy': float(accuracy),
            'auc': float(auc),
            'precision': precision.tolist(),
            'recall': recall.tolist(),
            'f1': f1.tolist(),
            'support': support.tolist(),
            'confusion_matrix': cm.tolist(),
            'classification_report': report
        }
        
        with open(results_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        # 绘制混淆矩阵
        self.plot_confusion_matrix(cm, dataset_name)
        
        return results
    
    def plot_confusion_matrix(self, cm, dataset_name):
        """绘制混淆矩阵"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Control', 'PTSD'],
                   yticklabels=['Control', 'PTSD'])
        plt.title(f'Confusion Matrix - {dataset_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        plot_path = os.path.join(self.save_dir, f'{dataset_name.lower()}_confusion_matrix.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        if self.use_wandb:
            wandb.log({f'{dataset_name}_confusion_matrix': wandb.Image(plot_path)})
    
    def plot_training_history(self):
        """绘制训练历史"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 损失曲线
        axes[0, 0].plot(self.history['train_loss'], label='Train Loss')
        axes[0, 0].plot(self.history['val_loss'], label='Validation Loss')
        axes[0, 0].set_title('Loss Curves')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # 准确率曲线
        axes[0, 1].plot(self.history['train_acc'], label='Train Accuracy')
        axes[0, 1].plot(self.history['val_acc'], label='Validation Accuracy')
        axes[0, 1].set_title('Accuracy Curves')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # AUC曲线
        axes[1, 0].plot(self.history['val_auc'], label='Validation AUC')
        axes[1, 0].set_title('AUC Curve')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('AUC')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # F1分数曲线
        axes[1, 1].plot(self.history['val_f1'], label='Validation F1')
        axes[1, 1].set_title('F1 Score Curve')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('F1 Score')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        plot_path = os.path.join(self.save_dir, 'training_history.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        if self.use_wandb:
            wandb.log({'training_history': wandb.Image(plot_path)})
        
        return plot_path

class ModelEnsemble:
    """
    模型集成类，用于提高分类性能
    """
    def __init__(self, models, device='cuda'):
        self.models = [model.to(device) for model in models]
        self.device = device
        
    def predict(self, data_loader):
        """集成预测"""
        all_predictions = []
        
        for model in self.models:
            model.eval()
            predictions = []
            
            with torch.no_grad():
                for data, _ in data_loader:
                    data = data.to(self.device)
                    outputs = model(data, return_attention=False)
                    prob = torch.softmax(outputs['main_output'], dim=1)
                    predictions.append(prob.cpu().numpy())
            
            all_predictions.append(np.vstack(predictions))
        
        # 平均集成
        ensemble_predictions = np.mean(all_predictions, axis=0)
        return ensemble_predictions