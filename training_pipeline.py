import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from improved_model import ImprovedPTSDClassifier, MultiTaskLoss, create_model


class EEGDataset(Dataset):
    """Custom dataset for EEG P300 data"""
    
    def __init__(self, data, labels, amplitudes=None, latencies=None, transform=None):
        self.data = data
        self.labels = labels
        self.amplitudes = amplitudes
        self.latencies = latencies
        self.transform = transform
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = {
            'data': torch.FloatTensor(self.data[idx]),
            'label': torch.LongTensor([self.labels[idx]])[0]
        }
        
        if self.amplitudes is not None:
            sample['amplitude'] = torch.FloatTensor([self.amplitudes[idx]])[0]
        if self.latencies is not None:
            sample['latency'] = torch.FloatTensor([self.latencies[idx]])[0]
            
        if self.transform:
            sample = self.transform(sample)
            
        return sample


class EEGAugmentation:
    """Data augmentation techniques for EEG signals"""
    
    def __init__(self, noise_std=0.01, time_shift_range=10, amplitude_scale_range=(0.9, 1.1)):
        self.noise_std = noise_std
        self.time_shift_range = time_shift_range
        self.amplitude_scale_range = amplitude_scale_range
    
    def add_noise(self, data):
        """Add Gaussian noise"""
        noise = torch.randn_like(data) * self.noise_std
        return data + noise
    
    def time_shift(self, data):
        """Apply random time shift"""
        shift = np.random.randint(-self.time_shift_range, self.time_shift_range + 1)
        if shift > 0:
            data = torch.cat([torch.zeros(data.size(0), shift), data[:, :-shift]], dim=1)
        elif shift < 0:
            data = torch.cat([data[:, -shift:], torch.zeros(data.size(0), -shift)], dim=1)
        return data
    
    def amplitude_scaling(self, data):
        """Apply random amplitude scaling"""
        scale = np.random.uniform(*self.amplitude_scale_range)
        return data * scale
    
    def __call__(self, sample):
        data = sample['data']
        
        # Apply random augmentations
        if np.random.random() < 0.5:
            data = self.add_noise(data)
        if np.random.random() < 0.3:
            data = self.time_shift(data)
        if np.random.random() < 0.3:
            data = self.amplitude_scaling(data)
            
        sample['data'] = data
        return sample


class EEGPreprocessor:
    """Preprocessing pipeline for EEG data"""
    
    def __init__(self, sampling_rate=500, bandpass_low=0.1, bandpass_high=40, 
                 baseline_duration=0.1, epoch_duration=0.8):
        self.sampling_rate = sampling_rate
        self.bandpass_low = bandpass_low
        self.bandpass_high = bandpass_high
        self.baseline_duration = baseline_duration
        self.epoch_duration = epoch_duration
        
    def bandpass_filter(self, data):
        """Apply bandpass filter using simple moving average (placeholder for real filter)"""
        # In practice, use scipy.signal for proper filtering
        # This is a simplified version
        return data
    
    def baseline_correction(self, data):
        """Apply baseline correction"""
        baseline_samples = int(self.baseline_duration * self.sampling_rate)
        baseline = data[:, :baseline_samples].mean(dim=1, keepdim=True)
        return data - baseline
    
    def z_score_normalization(self, data):
        """Apply z-score normalization"""
        mean = data.mean(dim=1, keepdim=True)
        std = data.std(dim=1, keepdim=True)
        return (data - mean) / (std + 1e-8)
    
    def preprocess(self, data):
        """Apply full preprocessing pipeline"""
        data = self.bandpass_filter(data)
        data = self.baseline_correction(data)
        data = self.z_score_normalization(data)
        return data


class PTSDTrainer:
    """Training pipeline for PTSD P300 classification"""
    
    def __init__(self, model_config, training_config):
        self.model_config = model_config
        self.training_config = training_config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize model
        self.model = create_model(model_config).to(self.device)
        
        # Initialize loss function
        self.criterion = MultiTaskLoss(model_config.get('enable_multitask', False))
        
        # Initialize optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=training_config['learning_rate'],
            weight_decay=training_config['weight_decay']
        )
        
        # Initialize scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=training_config['scheduler_t0'],
            T_mult=2,
            eta_min=training_config['learning_rate'] * 0.01
        )
        
        # Initialize preprocessor and augmentation
        self.preprocessor = EEGPreprocessor()
        self.augmentation = EEGAugmentation() if training_config['use_augmentation'] else None
        
        # Training history
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': [],
            'train_auc': [], 'val_auc': []
        }
    
    def prepare_data(self, X, y, amplitudes=None, latencies=None, test_size=0.2, random_state=42):
        """Prepare training and validation datasets"""
        
        # Preprocess data
        X_processed = []
        for sample in X:
            processed = self.preprocessor.preprocess(torch.FloatTensor(sample))
            X_processed.append(processed.numpy())
        X_processed = np.array(X_processed)
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X_processed, y, test_size=test_size, random_state=random_state, 
            stratify=y
        )
        
        if amplitudes is not None and latencies is not None:
            amp_train, amp_val, lat_train, lat_val = train_test_split(
                amplitudes, latencies, test_size=test_size, random_state=random_state,
                stratify=y
            )
        else:
            amp_train = amp_val = lat_train = lat_val = None
        
        # Create datasets
        train_dataset = EEGDataset(
            X_train, y_train, amp_train, lat_train, 
            transform=self.augmentation if self.training_config['use_augmentation'] else None
        )
        
        val_dataset = EEGDataset(X_val, y_val, amp_val, lat_val)
        
        # Create data loaders with class balancing
        class_counts = np.bincount(y_train)
        class_weights = 1. / class_counts
        sample_weights = class_weights[y_train]
        
        train_sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.training_config['batch_size'],
            sampler=train_sampler,
            num_workers=4,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.training_config['batch_size'],
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        return train_loader, val_loader
    
    def train_epoch(self, train_loader):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(train_loader, desc='Training')
        for batch in pbar:
            data = batch['data'].to(self.device)
            labels = batch['label'].to(self.device)
            
            # Prepare targets
            targets = {'labels': labels}
            if 'amplitude' in batch:
                targets['amplitude'] = batch['amplitude'].to(self.device)
            if 'latency' in batch:
                targets['latency'] = batch['latency'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(data)
            loss = self.criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = torch.max(outputs['logits'], 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # For AUC calculation
            probs = torch.softmax(outputs['logits'], dim=1)[:, 1]
            all_preds.extend(probs.cpu().detach().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
        
        epoch_loss = total_loss / len(train_loader)
        epoch_acc = 100 * correct / total
        epoch_auc = roc_auc_score(all_labels, all_preds)
        
        return epoch_loss, epoch_acc, epoch_auc
    
    def validate_epoch(self, val_loader):
        """Validate for one epoch"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                data = batch['data'].to(self.device)
                labels = batch['label'].to(self.device)
                
                # Prepare targets
                targets = {'labels': labels}
                if 'amplitude' in batch:
                    targets['amplitude'] = batch['amplitude'].to(self.device)
                if 'latency' in batch:
                    targets['latency'] = batch['latency'].to(self.device)
                
                # Forward pass
                outputs = self.model(data)
                loss = self.criterion(outputs, targets)
                
                # Statistics
                total_loss += loss.item()
                _, predicted = torch.max(outputs['logits'], 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                # For AUC calculation
                probs = torch.softmax(outputs['logits'], dim=1)[:, 1]
                all_preds.extend(probs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        epoch_loss = total_loss / len(val_loader)
        epoch_acc = 100 * correct / total
        epoch_auc = roc_auc_score(all_labels, all_preds)
        
        return epoch_loss, epoch_acc, epoch_auc
    
    def train(self, X, y, amplitudes=None, latencies=None):
        """Full training pipeline"""
        print("Preparing data...")
        train_loader, val_loader = self.prepare_data(X, y, amplitudes, latencies)
        
        print(f"Training on device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        best_val_auc = 0
        patience = self.training_config['patience']
        patience_counter = 0
        
        for epoch in range(self.training_config['num_epochs']):
            print(f"\nEpoch {epoch+1}/{self.training_config['num_epochs']}")
            
            # Train
            train_loss, train_acc, train_auc = self.train_epoch(train_loader)
            
            # Validate
            val_loss, val_acc, val_auc = self.validate_epoch(val_loader)
            
            # Update scheduler
            self.scheduler.step()
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['train_auc'].append(train_auc)
            self.history['val_auc'].append(val_auc)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Train AUC: {train_auc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, Val AUC: {val_auc:.4f}")
            
            # Early stopping
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                patience_counter = 0
                torch.save(self.model.state_dict(), '/workspace/best_model.pth')
                print(f"New best model saved! Val AUC: {best_val_auc:.4f}")
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break
        
        # Load best model
        self.model.load_state_dict(torch.load('/workspace/best_model.pth'))
        print(f"Training completed. Best validation AUC: {best_val_auc:.4f}")
        
        return self.history
    
    def plot_training_history(self):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss
        axes[0, 0].plot(self.history['train_loss'], label='Train Loss', color='blue')
        axes[0, 0].plot(self.history['val_loss'], label='Validation Loss', color='red')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Accuracy
        axes[0, 1].plot(self.history['train_acc'], label='Train Accuracy', color='blue')
        axes[0, 1].plot(self.history['val_acc'], label='Validation Accuracy', color='red')
        axes[0, 1].set_title('Training and Validation Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # AUC
        axes[1, 0].plot(self.history['train_auc'], label='Train AUC', color='blue')
        axes[1, 0].plot(self.history['val_auc'], label='Validation AUC', color='red')
        axes[1, 0].set_title('Training and Validation AUC')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('AUC')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Learning rate
        axes[1, 1].plot([self.scheduler.get_last_lr()[0] for _ in range(len(self.history['train_loss']))])
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig('/workspace/training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def evaluate(self, X_test, y_test, amplitudes_test=None, latencies_test=None):
        """Evaluate model on test set"""
        # Preprocess test data
        X_test_processed = []
        for sample in X_test:
            processed = self.preprocessor.preprocess(torch.FloatTensor(sample))
            X_test_processed.append(processed.numpy())
        X_test_processed = np.array(X_test_processed)
        
        # Create test dataset
        test_dataset = EEGDataset(X_test_processed, y_test, amplitudes_test, latencies_test)
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.training_config['batch_size'],
            shuffle=False,
            num_workers=4
        )
        
        # Evaluate
        self.model.eval()
        all_preds = []
        all_probs = []
        all_labels = []
        
        with torch.no_grad():
            for batch in test_loader:
                data = batch['data'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs = self.model(data)
                probs = torch.softmax(outputs['logits'], dim=1)
                _, predicted = torch.max(outputs['logits'], 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        test_acc = 100 * np.mean(np.array(all_preds) == np.array(all_labels))
        test_auc = roc_auc_score(all_labels, np.array(all_probs)[:, 1])
        
        print(f"\nTest Results:")
        print(f"Test Accuracy: {test_acc:.2f}%")
        print(f"Test AUC: {test_auc:.4f}")
        print("\nClassification Report:")
        print(classification_report(all_labels, all_preds, 
                                  target_names=['Healthy Control', 'PTSD']))
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Healthy Control', 'PTSD'],
                   yticklabels=['Healthy Control', 'PTSD'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig('/workspace/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # ROC curve
        fpr, tpr, _ = roc_curve(all_labels, np.array(all_probs)[:, 1])
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {test_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(True)
        plt.savefig('/workspace/roc_curve.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return {
            'accuracy': test_acc,
            'auc': test_auc,
            'predictions': all_preds,
            'probabilities': all_probs,
            'labels': all_labels
        }


def run_experiment():
    """Run complete training experiment"""
    
    # Model configuration
    model_config = {
        'input_channels': 64,
        'num_classes': 2,
        'd_model': 256,
        'nhead': 8,
        'num_transformer_layers': 6,
        'enable_multitask': True
    }
    
    # Training configuration
    training_config = {
        'batch_size': 32,
        'learning_rate': 1e-4,
        'weight_decay': 1e-5,
        'num_epochs': 100,
        'patience': 15,
        'scheduler_t0': 10,
        'use_augmentation': True
    }
    
    # Generate synthetic data for demonstration
    np.random.seed(42)
    n_samples = 1000
    n_channels = 64
    n_timepoints = 512
    
    # Synthetic EEG data
    X = np.random.randn(n_samples, n_channels, n_timepoints)
    y = np.random.randint(0, 2, n_samples)
    
    # Synthetic P300 measurements
    amplitudes = np.random.uniform(5, 15, n_samples)  # µV
    latencies = np.random.uniform(250, 450, n_samples)  # ms
    
    # Add some signal patterns for PTSD vs HC
    for i in range(n_samples):
        if y[i] == 1:  # PTSD
            # Reduced P300 amplitude
            X[i, :, 300:320] += amplitudes[i] * 0.7 * np.random.randn(n_channels, 20)
            # Delayed P300 latency
            latencies[i] += 50
        else:  # Healthy Control
            # Normal P300 amplitude
            X[i, :, 280:300] += amplitudes[i] * np.random.randn(n_channels, 20)
    
    # Initialize trainer
    trainer = PTSDTrainer(model_config, training_config)
    
    # Train model
    print("Starting training...")
    history = trainer.train(X, y, amplitudes, latencies)
    
    # Plot training history
    trainer.plot_training_history()
    
    # Evaluate on test set (using same data for demonstration)
    results = trainer.evaluate(X[-200:], y[-200:], amplitudes[-200:], latencies[-200:])
    
    return trainer, history, results


if __name__ == "__main__":
    trainer, history, results = run_experiment()