"""
LSTM models for temporal prediction of dislocation evolution
LSTM模型用于位错演化的时序预测
"""

import torch
import torch.nn as nn


class ConvLSTMCell(nn.Module):
    """
    卷积LSTM单元
    Convolutional LSTM cell for spatiotemporal prediction
    """

    def __init__(self, input_dim, hidden_dim, kernel_size, bias=True):
        """
        Args:
            input_dim: 输入通道数
            hidden_dim: 隐藏状态通道数
            kernel_size: 卷积核大小
            bias: 是否使用偏置
        """
        super(ConvLSTMCell, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        self.bias = bias

        # 输入门、遗忘门、输出门和候选记忆
        self.conv = nn.Conv2d(
            in_channels=self.input_dim + self.hidden_dim,
            out_channels=4 * self.hidden_dim,
            kernel_size=self.kernel_size,
            padding=self.padding,
            bias=self.bias
        )

    def forward(self, input_tensor, cur_state):
        """
        Args:
            input_tensor: (B, C, H, W)
            cur_state: (h_cur, c_cur) 当前隐藏状态和细胞状态

        Returns:
            h_next, c_next: 下一时刻的隐藏状态和细胞状态
        """
        h_cur, c_cur = cur_state

        # 拼接输入和隐藏状态
        combined = torch.cat([input_tensor, h_cur], dim=1)

        combined_conv = self.conv(combined)

        # 分离各个门
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)

        i = torch.sigmoid(cc_i)  # 输入门
        f = torch.sigmoid(cc_f)  # 遗忘门
        o = torch.sigmoid(cc_o)  # 输出门
        g = torch.tanh(cc_g)     # 候选记忆

        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)

        return h_next, c_next

    def init_hidden(self, batch_size, image_size):
        """初始化隐藏状态"""
        height, width = image_size
        return (
            torch.zeros(batch_size, self.hidden_dim, height, width,
                       device=self.conv.weight.device),
            torch.zeros(batch_size, self.hidden_dim, height, width,
                       device=self.conv.weight.device)
        )


class DislocationLSTM(nn.Module):
    """
    位错演化预测的ConvLSTM模型
    ConvLSTM model for predicting dislocation evolution

    输入: 位错密度图序列
    输出: 未来时间步的位错密度图
    """

    def __init__(
        self,
        input_dim: int = 1,
        hidden_dims: list = [64, 64, 64],
        kernel_size: int = 3,
        num_layers: int = 3,
        output_dim: int = 1
    ):
        """
        Args:
            input_dim: 输入通道数
            hidden_dims: 各层隐藏维度
            kernel_size: 卷积核大小
            num_layers: LSTM层数
            output_dim: 输出通道数
        """
        super(DislocationLSTM, self).__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.kernel_size = kernel_size
        self.num_layers = num_layers

        # 确保hidden_dims长度匹配层数
        if len(hidden_dims) != num_layers:
            hidden_dims = [hidden_dims[0]] * num_layers

        # 创建ConvLSTM层
        cell_list = []
        for i in range(num_layers):
            cur_input_dim = input_dim if i == 0 else hidden_dims[i - 1]
            cell_list.append(
                ConvLSTMCell(
                    input_dim=cur_input_dim,
                    hidden_dim=hidden_dims[i],
                    kernel_size=kernel_size
                )
            )

        self.cell_list = nn.ModuleList(cell_list)

        # 输出层
        self.output_conv = nn.Conv2d(
            hidden_dims[-1],
            output_dim,
            kernel_size=1,
            padding=0
        )

    def forward(self, input_tensor, future_steps=1):
        """
        Args:
            input_tensor: (B, T, C, H, W) 输入序列
            future_steps: 预测未来多少步

        Returns:
            outputs: (B, future_steps, C_out, H, W) 预测序列
        """
        batch_size, seq_len, _, height, width = input_tensor.size()

        # 初始化隐藏状态
        hidden_state = self._init_hidden(batch_size, (height, width))

        # 编码输入序列
        for t in range(seq_len):
            input_t = input_tensor[:, t, :, :, :]

            for layer_idx in range(self.num_layers):
                h, c = hidden_state[layer_idx]
                h, c = self.cell_list[layer_idx](input_t, (h, c))
                hidden_state[layer_idx] = (h, c)
                input_t = h

        # 预测未来序列
        outputs = []
        last_output = input_tensor[:, -1, :, :, :]

        for t in range(future_steps):
            input_t = last_output

            for layer_idx in range(self.num_layers):
                h, c = hidden_state[layer_idx]
                h, c = self.cell_list[layer_idx](input_t, (h, c))
                hidden_state[layer_idx] = (h, c)
                input_t = h

            # 生成输出
            output = self.output_conv(h)
            outputs.append(output)
            last_output = output

        outputs = torch.stack(outputs, dim=1)  # (B, future_steps, C_out, H, W)

        return outputs

    def _init_hidden(self, batch_size, image_size):
        """初始化所有层的隐藏状态"""
        hidden_state = []
        for i in range(self.num_layers):
            hidden_state.append(
                self.cell_list[i].init_hidden(batch_size, image_size)
            )
        return hidden_state


class DislocationDensityPredictor(nn.Module):
    """
    位错密度预测器
    Predicts future dislocation density (scalar) from image sequence
    """

    def __init__(
        self,
        input_channels: int = 1,
        hidden_size: int = 128,
        num_layers: int = 2,
        output_steps: int = 10
    ):
        """
        Args:
            input_channels: 输入图像通道数
            hidden_size: LSTM隐藏层大小
            num_layers: LSTM层数
            output_steps: 输出时间步数
        """
        super(DislocationDensityPredictor, self).__init__()

        # CNN编码器提取空间特征
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )

        # LSTM处理时序信息
        self.lstm = nn.LSTM(
            input_size=128 * 4 * 4,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        # 输出层
        self.fc = nn.Linear(hidden_size, output_steps)

    def forward(self, x):
        """
        Args:
            x: (B, T, C, H, W) 输入序列

        Returns:
            (B, output_steps) 预测的位错密度序列
        """
        batch_size, seq_len, c, h, w = x.size()

        # 编码每一帧
        features = []
        for t in range(seq_len):
            frame = x[:, t, :, :, :]
            feat = self.encoder(frame)
            feat = feat.view(batch_size, -1)
            features.append(feat)

        features = torch.stack(features, dim=1)  # (B, T, feature_dim)

        # LSTM处理
        lstm_out, _ = self.lstm(features)

        # 使用最后一个时间步的输出
        last_out = lstm_out[:, -1, :]

        # 预测未来密度
        density_pred = self.fc(last_out)

        return density_pred
