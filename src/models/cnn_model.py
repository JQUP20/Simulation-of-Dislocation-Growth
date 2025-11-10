"""
CNN models for dislocation image analysis
CNN模型用于位错图像分析
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DislocationCNN(nn.Module):
    """
    基础CNN模型用于位错图像分析
    Basic CNN for dislocation image analysis

    用于从位错密度图提取特征
    """

    def __init__(
        self,
        input_channels: int = 2,
        output_dim: int = 4,
        hidden_dims: list = [32, 64, 128, 256]
    ):
        """
        Args:
            input_channels: 输入通道数 (1=density only, 2=density+stress)
            output_dim: 输出维度 (预测的力学性能数量)
            hidden_dims: 隐藏层维度
        """
        super(DislocationCNN, self).__init__()

        self.input_channels = input_channels
        self.output_dim = output_dim

        # 卷积层
        layers = []
        in_channels = input_channels

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2)
            ])
            in_channels = hidden_dim

        self.features = nn.Sequential(*layers)

        # 全连接层
        # 假设输入是100x100，经过4次pooling后是6x6
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dims[-1] * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, output_dim)
        )

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) 输入图像

        Returns:
            (B, output_dim) 预测的力学性能
        """
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


class ResidualBlock(nn.Module):
    """残差块"""

    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNetDislocation(nn.Module):
    """
    ResNet架构用于位错分析
    ResNet architecture for dislocation analysis

    更深的网络，适合复杂的位错模式识别
    """

    def __init__(
        self,
        input_channels: int = 2,
        output_dim: int = 4,
        num_blocks: list = [2, 2, 2, 2]
    ):
        """
        Args:
            input_channels: 输入通道数
            output_dim: 输出维度
            num_blocks: 每层的残差块数量
        """
        super(ResNetDislocation, self).__init__()

        self.in_channels = 64

        # 初始卷积层
        self.conv1 = nn.Conv2d(
            input_channels, 64,
            kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 残差层
        self.layer1 = self._make_layer(64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(512, num_blocks[3], stride=2)

        # 全局平均池化和分类器
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, output_dim)

    def _make_layer(self, out_channels, num_blocks, stride):
        """构建残差层"""
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []

        for stride in strides:
            layers.append(ResidualBlock(self.in_channels, out_channels, stride))
            self.in_channels = out_channels

        return nn.Sequential(*layers)

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) 输入图像

        Returns:
            (B, output_dim) 预测的力学性能
        """
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x


class DislocationEncoder(nn.Module):
    """
    位错图像编码器
    Encoder for dislocation images (for feature extraction)
    """

    def __init__(self, input_channels: int = 2, latent_dim: int = 128):
        """
        Args:
            input_channels: 输入通道数
            latent_dim: 潜在空间维度
        """
        super(DislocationEncoder, self).__init__()

        self.encoder = nn.Sequential(
            # 100x100 -> 50x50
            nn.Conv2d(input_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            # 50x50 -> 25x25
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # 25x25 -> 12x12
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # 12x12 -> 6x6
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.fc = nn.Linear(256 * 6 * 6, latent_dim)

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)

        Returns:
            (B, latent_dim) 特征向量
        """
        x = self.encoder(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x
