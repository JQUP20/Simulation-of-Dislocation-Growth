"""
Models for predicting mechanical properties from dislocation configurations
从位错配置预测力学性能的模型
"""

import torch
import torch.nn as nn
from .cnn_model import DislocationEncoder


class PropertyPredictor(nn.Module):
    """
    力学性能预测器
    Predicts mechanical properties (yield strength, hardness, etc.)
    from dislocation density maps
    """

    def __init__(
        self,
        input_channels: int = 2,
        num_properties: int = 4,
        use_attention: bool = True
    ):
        """
        Args:
            input_channels: 输入通道数
            num_properties: 预测的性能数量
            use_attention: 是否使用注意力机制
        """
        super(PropertyPredictor, self).__init__()

        self.use_attention = use_attention

        # 编码器
        self.encoder = DislocationEncoder(
            input_channels=input_channels,
            latent_dim=256
        )

        # 注意力层
        if use_attention:
            self.attention = SpatialAttention()

        # 性能预测头
        self.property_heads = nn.ModuleDict({
            'yield_strength': nn.Sequential(
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 1)
            ),
            'hardness': nn.Sequential(
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 1)
            ),
            'dislocation_density': nn.Sequential(
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 1)
            ),
            'strain_hardening': nn.Sequential(
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 1)
            )
        })

    def forward(self, x, return_features=False):
        """
        Args:
            x: (B, C, H, W) 输入图像
            return_features: 是否返回特征向量

        Returns:
            properties: 字典，包含各个性能的预测值
            features (optional): 特征向量
        """
        # 编码
        features = self.encoder(x)

        # 预测各个性能
        properties = {}
        for prop_name, head in self.property_heads.items():
            properties[prop_name] = head(features).squeeze(-1)

        if return_features:
            return properties, features
        else:
            return properties


class SpatialAttention(nn.Module):
    """
    空间注意力机制
    Spatial attention mechanism to focus on important regions
    """

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                             padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)

        Returns:
            (B, C, H, W) 注意力加权后的特征
        """
        # 计算通道维度的统计信息
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        # 拼接
        concat = torch.cat([avg_out, max_out], dim=1)

        # 生成注意力图
        attention = self.sigmoid(self.conv(concat))

        return x * attention


class MultiTaskPropertyPredictor(nn.Module):
    """
    多任务学习的性能预测器
    Multi-task learning for property prediction
    """

    def __init__(
        self,
        input_channels: int = 2,
        shared_layers: int = 3
    ):
        super(MultiTaskPropertyPredictor, self).__init__()

        # 共享的特征提取器
        layers = []
        channels = [input_channels, 32, 64, 128]

        for i in range(shared_layers):
            layers.extend([
                nn.Conv2d(channels[i], channels[i+1],
                         kernel_size=3, padding=1),
                nn.BatchNorm2d(channels[i+1]),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2)
            ])

        self.shared_encoder = nn.Sequential(*layers)

        # 自适应池化
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))

        # 任务特定的分支
        feature_dim = 128 * 4 * 4

        # 屈服强度分支
        self.yield_strength_branch = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        # 硬度分支
        self.hardness_branch = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        # 位错密度分支
        self.density_branch = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        # 应变硬化分支
        self.hardening_branch = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)

        Returns:
            dict: 各个性能的预测值
        """
        # 共享特征提取
        features = self.shared_encoder(x)
        features = self.avgpool(features)
        features = torch.flatten(features, 1)

        # 各个任务的预测
        predictions = {
            'yield_strength': self.yield_strength_branch(features).squeeze(-1),
            'hardness': self.hardness_branch(features).squeeze(-1),
            'dislocation_density': self.density_branch(features).squeeze(-1),
            'strain_hardening': self.hardening_branch(features).squeeze(-1)
        }

        return predictions
