import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import mne
from scipy import signal
from scipy.stats import zscore
from sklearn.preprocessing import RobustScaler
import warnings
warnings.filterwarnings('ignore')

class EEGPreprocessor:
    """
    EEG数据预处理器，专门针对P300和PTSD分类任务优化
    """
    def __init__(self, 
                 sampling_rate=250,
                 lowpass=30,
                 highpass=0.1,
                 notch_freq=50,
                 epoch_tmin=-0.2,
                 epoch_tmax=0.8,
                 baseline=(-0.2, 0),
                 artifact_threshold=100e-6):
        
        self.sampling_rate = sampling_rate
        self.lowpass = lowpass
        self.highpass = highpass
        self.notch_freq = notch_freq
        self.epoch_tmin = epoch_tmin
        self.epoch_tmax = epoch_tmax
        self.baseline = baseline
        self.artifact_threshold = artifact_threshold
        
        # P300相关的标准电极位置
        self.p300_channels = ['Fz', 'FCz', 'Cz', 'CPz', 'Pz', 'POz', 'Oz']
        self.central_channels = ['FC1', 'FC2', 'C1', 'C2', 'CP1', 'CP2']
        self.frontal_channels = ['Fp1', 'Fp2', 'F3', 'F4', 'F7', 'F8']
        
    def filter_data(self, raw_data):
        """应用滤波器"""
        # 带通滤波
        sos = signal.butter(4, [self.highpass, self.lowpass], 
                           btype='band', fs=self.sampling_rate, output='sos')
        filtered_data = signal.sosfilt(sos, raw_data, axis=-1)
        
        # 陷波滤波（去除工频干扰）
        if self.notch_freq:
            b_notch, a_notch = signal.iirnotch(self.notch_freq, 30, self.sampling_rate)
            filtered_data = signal.filtfilt(b_notch, a_notch, filtered_data, axis=-1)
        
        return filtered_data
    
    def remove_artifacts(self, data, channels):
        """移除伪迹"""
        # 计算每个通道的幅值
        channel_max = np.max(np.abs(data), axis=-1)
        
        # 标记超过阈值的通道
        bad_channels = channel_max > self.artifact_threshold
        
        # 插值修复坏通道
        if np.any(bad_channels):
            for ch_idx in np.where(bad_channels)[0]:
                # 使用邻近通道的平均值插值
                neighbor_indices = self._find_neighbor_channels(ch_idx, channels)
                if len(neighbor_indices) > 0:
                    data[ch_idx] = np.mean(data[neighbor_indices], axis=0)
        
        return data, bad_channels
    
    def _find_neighbor_channels(self, ch_idx, channels, max_neighbors=3):
        """寻找邻近通道"""
        # 简化的邻近通道查找，实际应用中可以使用电极位置信息
        channel_distances = np.abs(np.arange(len(channels)) - ch_idx)
        neighbor_indices = np.argsort(channel_distances)[1:max_neighbors+1]
        return neighbor_indices
    
    def apply_baseline_correction(self, data, baseline_samples):
        """基线校正"""
        baseline_mean = np.mean(data[..., baseline_samples], axis=-1, keepdims=True)
        return data - baseline_mean
    
    def extract_epochs(self, continuous_data, events, event_id):
        """提取事件相关电位时期"""
        n_channels, n_timepoints = continuous_data.shape
        epoch_samples = int((self.epoch_tmax - self.epoch_tmin) * self.sampling_rate)
        baseline_samples = slice(0, int(-self.epoch_tmin * self.sampling_rate))
        
        epochs = []
        labels = []
        
        for event_time, event_type in events:
            if event_type in event_id:
                start_sample = int(event_time + self.epoch_tmin * self.sampling_rate)
                end_sample = start_sample + epoch_samples
                
                if start_sample >= 0 and end_sample < n_timepoints:
                    epoch_data = continuous_data[:, start_sample:end_sample]
                    
                    # 基线校正
                    epoch_data = self.apply_baseline_correction(epoch_data, baseline_samples)
                    
                    epochs.append(epoch_data)
                    labels.append(event_id[event_type])
        
        return np.array(epochs), np.array(labels)
    
    def preprocess(self, raw_data, events, event_id, channels):
        """完整的预处理流水线"""
        # 1. 滤波
        filtered_data = self.filter_data(raw_data)
        
        # 2. 移除伪迹
        clean_data, bad_channels = self.remove_artifacts(filtered_data, channels)
        
        # 3. 提取时期
        epochs, labels = self.extract_epochs(clean_data, events, event_id)
        
        # 4. 标准化
        epochs = self.normalize_epochs(epochs)
        
        return epochs, labels, {'bad_channels': bad_channels}
    
    def normalize_epochs(self, epochs):
        """标准化时期数据"""
        # 使用robust scaling以降低异常值影响
        n_epochs, n_channels, n_timepoints = epochs.shape
        
        normalized_epochs = np.zeros_like(epochs)
        for ch in range(n_channels):
            channel_data = epochs[:, ch, :].reshape(-1)
            scaler = RobustScaler()
            scaled_data = scaler.fit_transform(channel_data.reshape(-1, 1)).flatten()
            normalized_epochs[:, ch, :] = scaled_data.reshape(n_epochs, n_timepoints)
        
        return normalized_epochs

class EEGAugmentor:
    """
    EEG数据增强器，用于提高模型的泛化能力
    """
    def __init__(self, augmentation_prob=0.5):
        self.augmentation_prob = augmentation_prob
    
    def time_shift(self, data, max_shift_ms=50, sampling_rate=250):
        """时间漂移增强"""
        max_shift_samples = int(max_shift_ms / 1000 * sampling_rate)
        shift = np.random.randint(-max_shift_samples, max_shift_samples)
        
        if shift > 0:
            augmented_data = np.pad(data, ((0, 0), (shift, 0)), mode='edge')[:, :-shift]
        elif shift < 0:
            augmented_data = np.pad(data, ((0, 0), (0, -shift)), mode='edge')[:, -shift:]
        else:
            augmented_data = data.copy()
        
        return augmented_data
    
    def amplitude_scaling(self, data, scale_range=(0.8, 1.2)):
        """幅值缩放增强"""
        scale_factor = np.random.uniform(scale_range[0], scale_range[1])
        return data * scale_factor
    
    def gaussian_noise(self, data, noise_level=0.05):
        """高斯噪声增强"""
        noise = np.random.normal(0, noise_level * np.std(data), data.shape)
        return data + noise
    
    def channel_dropout(self, data, dropout_prob=0.1):
        """通道dropout增强"""
        n_channels = data.shape[0]
        n_dropout = int(n_channels * dropout_prob)
        
        if n_dropout > 0:
            dropout_channels = np.random.choice(n_channels, n_dropout, replace=False)
            augmented_data = data.copy()
            augmented_data[dropout_channels] = 0
            return augmented_data
        
        return data
    
    def frequency_shift(self, data, sampling_rate=250, shift_range=(-2, 2)):
        """频率漂移增强"""
        shift_hz = np.random.uniform(shift_range[0], shift_range[1])
        
        # 简单的频率漂移实现
        t = np.arange(data.shape[-1]) / sampling_rate
        phase_shift = 2 * np.pi * shift_hz * t
        
        # 对每个通道应用相位漂移
        augmented_data = np.zeros_like(data)
        for ch in range(data.shape[0]):
            analytic_signal = signal.hilbert(data[ch])
            amplitude = np.abs(analytic_signal)
            phase = np.angle(analytic_signal) + phase_shift
            augmented_data[ch] = amplitude * np.cos(phase)
        
        return augmented_data
    
    def augment(self, data, augmentations=['time_shift', 'amplitude_scaling', 'gaussian_noise']):
        """应用随机增强"""
        augmented_data = data.copy()
        
        for aug_type in augmentations:
            if np.random.random() < self.augmentation_prob:
                if aug_type == 'time_shift':
                    augmented_data = self.time_shift(augmented_data)
                elif aug_type == 'amplitude_scaling':
                    augmented_data = self.amplitude_scaling(augmented_data)
                elif aug_type == 'gaussian_noise':
                    augmented_data = self.gaussian_noise(augmented_data)
                elif aug_type == 'channel_dropout':
                    augmented_data = self.channel_dropout(augmented_data)
                elif aug_type == 'frequency_shift':
                    augmented_data = self.frequency_shift(augmented_data)
        
        return augmented_data

class P300Dataset(Dataset):
    """
    P300数据集类，支持数据增强和PTSD分类
    """
    def __init__(self, 
                 epochs, 
                 labels, 
                 channels,
                 augmentor=None,
                 augment_training=True,
                 is_training=True):
        
        self.epochs = torch.FloatTensor(epochs)
        self.labels = torch.LongTensor(labels)
        self.channels = channels
        self.augmentor = augmentor
        self.augment_training = augment_training
        self.is_training = is_training
        
        # 计算类别权重用于平衡训练
        unique_labels, counts = np.unique(labels, return_counts=True)
        self.class_weights = torch.FloatTensor(len(labels) / (len(unique_labels) * counts))
    
    def __len__(self):
        return len(self.epochs)
    
    def __getitem__(self, idx):
        epoch = self.epochs[idx].numpy()
        label = self.labels[idx]
        
        # 训练时应用数据增强
        if (self.is_training and 
            self.augment_training and 
            self.augmentor is not None):
            epoch = self.augmentor.augment(epoch)
        
        return torch.FloatTensor(epoch), label

class PTSDDataProcessor:
    """
    PTSD特异性数据处理器
    """
    def __init__(self):
        self.preprocessor = EEGPreprocessor()
        self.augmentor = EEGAugmentor()
        
        # PTSD相关的特征配置
        self.ptsd_markers = {
            'hyperarousal_channels': ['F3', 'F4', 'FC1', 'FC2'],
            'attention_channels': ['Fz', 'Cz', 'Pz'],
            'memory_channels': ['T7', 'T8', 'P3', 'P4']
        }
    
    def extract_ptsd_features(self, epochs, channels):
        """提取PTSD特异性特征"""
        features = {}
        
        # P300峰值特征
        p300_window = slice(int(0.25 * 250), int(0.4 * 250))  # 250-400ms
        features['p300_amplitude'] = np.max(epochs[:, :, p300_window], axis=-1)
        features['p300_latency'] = np.argmax(epochs[:, :, p300_window], axis=-1)
        
        # 早期注意力特征
        n100_window = slice(int(0.08 * 250), int(0.15 * 250))  # 80-150ms
        features['n100_amplitude'] = np.min(epochs[:, :, n100_window], axis=-1)
        
        # 晚期认知特征
        lpP_window = slice(int(0.4 * 250), int(0.7 * 250))  # 400-700ms
        features['lpp_amplitude'] = np.mean(epochs[:, :, lpP_window], axis=-1)
        
        return features
    
    def create_dataloaders(self, 
                          epochs_train, labels_train,
                          epochs_val, labels_val,
                          epochs_test, labels_test,
                          channels,
                          batch_size=32,
                          num_workers=4):
        """创建数据加载器"""
        
        # 创建数据集
        train_dataset = P300Dataset(
            epochs_train, labels_train, channels,
            augmentor=self.augmentor,
            augment_training=True,
            is_training=True
        )
        
        val_dataset = P300Dataset(
            epochs_val, labels_val, channels,
            is_training=False
        )
        
        test_dataset = P300Dataset(
            epochs_test, labels_test, channels,
            is_training=False
        )
        
        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        
        return train_loader, val_loader, test_loader, train_dataset.class_weights

def load_sample_data():
    """生成示例数据用于测试"""
    np.random.seed(42)
    
    # 模拟EEG数据
    n_subjects = 100
    n_channels = 64
    n_timepoints = 250  # 1秒数据，250Hz采样率
    
    # 生成模拟数据
    epochs = []
    labels = []
    
    for subject in range(n_subjects):
        # PTSD组 (label=1) vs 对照组 (label=0)
        is_ptsd = subject < n_subjects // 2
        
        for trial in range(20):  # 每个被试20个试次
            # 基础EEG信号
            epoch = np.random.randn(n_channels, n_timepoints) * 10e-6
            
            if is_ptsd:
                # PTSD组：P300幅值降低，潜伏期延长
                p300_peak = int(0.35 * 250)  # 350ms峰值（延迟）
                p300_amplitude = 5e-6  # 较小幅值
            else:
                # 对照组：正常P300
                p300_peak = int(0.3 * 250)  # 300ms峰值
                p300_amplitude = 10e-6  # 正常幅值
            
            # 在中央和顶叶电极添加P300成分
            central_channels = [31, 32, 47, 48]  # 模拟Cz, Pz等
            for ch in central_channels:
                # 添加P300波形
                p300_wave = p300_amplitude * np.exp(-0.5 * ((np.arange(n_timepoints) - p300_peak) / 25) ** 2)
                epoch[ch] += p300_wave
            
            epochs.append(epoch)
            labels.append(int(is_ptsd))
    
    epochs = np.array(epochs)
    labels = np.array(labels)
    
    # 生成通道名称
    channels = [f'Ch{i:02d}' for i in range(n_channels)]
    
    return epochs, labels, channels