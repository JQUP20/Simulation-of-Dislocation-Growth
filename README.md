# Simulation of Dislocation Growth

## 位错生长的深度学习模拟系统

这个项目使用深度学习方法分析材料中的位错生长及其对材料力学性能的影响。

## 项目概述

位错是晶体材料中的线缺陷，对材料的力学性能有重要影响。本项目实现了：

1. **物理模拟引擎**：基于位错动力学理论模拟位错的产生、运动和相互作用
2. **深度学习模型**：
   - CNN模型用于位错图像识别和分类
   - LSTM模型用于位错生长动态预测
   - 力学性能预测模型
3. **数据生成**：自动生成包含不同位错配置的训练数据集
4. **可视化工具**：实时展示位错演化过程和力学性能变化

## 项目结构

```
Simulation-of-Dislocation-Growth/
├── src/
│   ├── __init__.py
│   ├── physics/              # 物理模拟模块
│   │   ├── __init__.py
│   │   ├── dislocation.py   # 位错类定义
│   │   ├── crystal.py       # 晶体结构
│   │   └── dynamics.py      # 位错动力学
│   ├── models/               # 深度学习模型
│   │   ├── __init__.py
│   │   ├── cnn_model.py     # CNN图像分析
│   │   ├── lstm_model.py    # LSTM时序预测
│   │   └── property_predictor.py
│   ├── data/                 # 数据处理
│   │   ├── __init__.py
│   │   ├── generator.py     # 数据生成器
│   │   └── dataset.py       # 数据集类
│   ├── utils/                # 工具函数
│   │   ├── __init__.py
│   │   ├── visualization.py
│   │   └── metrics.py
│   └── analysis/             # 分析工具
│       ├── __init__.py
│       └── mechanical_properties.py
├── examples/                 # 示例脚本
│   ├── train_model.py
│   ├── run_simulation.py
│   └── visualize_results.py
├── tests/                    # 测试文件
├── docs/                     # 文档
├── requirements.txt
└── README.md
```

## 安装

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 生成训练数据

```python
from src.data.generator import DislocationDataGenerator

generator = DislocationDataGenerator(
    num_samples=1000,
    crystal_size=(100, 100),
    max_dislocations=20
)
generator.generate_dataset('data/training')
```

### 2. 训练模型

```bash
python examples/train_model.py --data data/training --epochs 100
```

### 3. 运行模拟

```bash
python examples/run_simulation.py --steps 1000 --visualize
```

## 物理模型

### 位错动力学

位错运动遵循以下方程：

- **位错速度**: v = M × τ （M是迁移率，τ是应力）
- **位错相互作用**: 基于弹性理论计算位错间的作用力
- **位错增殖**: Frank-Read源机制

### 力学性能

- **屈服强度**: σ_y = σ_0 + α × G × b × √ρ (Taylor强化公式)
- **应变硬化**: 基于位错密度演化
- **断裂韧性**: 考虑位错堆积效应

## 深度学习模型

### CNN模型
- 用于识别位错图像中的特征
- 分类不同类型的位错配置
- 输出位错密度图

### LSTM模型
- 预测位错密度的时间演化
- 学习位错生长动力学
- 预测未来时间步的位错分布

### 力学性能预测器
- 基于位错配置预测材料强度
- 输入：位错分布图像
- 输出：屈服强度、硬度、断裂韧性等

## 可视化

项目提供多种可视化工具：
- 位错分布热图
- 应力场可视化
- 力学性能随时间变化曲线
- 动画展示位错演化过程

## 示例结果

模型可以预测：
- 不同应变率下的位错密度演化
- 温度对位错运动的影响
- 位错配置对屈服强度的贡献
- 疲劳载荷下的位错累积

## 引用

如果您使用本项目，请引用：
```
@software{dislocation_growth_simulation,
  title={Simulation of Dislocation Growth with Deep Learning},
  author={Your Name},
  year={2025}
}
```

## 许可证

MIT License

## 联系方式

如有问题或建议，请提交Issue。
