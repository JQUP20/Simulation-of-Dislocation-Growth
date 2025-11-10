# 使用指南 / Usage Guide

## 快速开始 / Quick Start

### 安装依赖

```bash
pip install -r requirements.txt
```

### 基本工作流程

```
1. 生成数据 → 2. 训练模型 → 3. 运行模拟 → 4. 可视化结果
```

## 详细教程

### 1. 生成训练数据

生成静态数据集（用于CNN训练）：

```bash
python examples/generate_data.py \
    --dataset_type static \
    --output_dir data/training \
    --num_samples 1000 \
    --crystal_size 100 \
    --max_dislocations 50 \
    --vary_parameters
```

生成时间序列数据（用于LSTM训练）：

```bash
python examples/generate_data.py \
    --dataset_type sequence \
    --output_dir data/sequences \
    --num_samples 500 \
    --sequence_length 20
```

**参数说明：**
- `--num_samples`: 生成样本数量
- `--crystal_size`: 晶体尺寸（像素）
- `--max_dislocations`: 最大位错数量
- `--vary_parameters`: 变化模拟参数（推荐）

### 2. 训练深度学习模型

训练CNN模型：

```bash
python examples/train_model.py \
    --data_dir data/training \
    --save_dir checkpoints \
    --model_type cnn \
    --use_stress \
    --batch_size 32 \
    --epochs 100 \
    --learning_rate 0.001
```

训练多任务模型：

```bash
python examples/train_model.py \
    --data_dir data/training \
    --model_type multitask \
    --use_stress \
    --epochs 150
```

**参数说明：**
- `--model_type`: 模型类型 (cnn, resnet, multitask)
- `--use_stress`: 使用应力场作为额外输入通道
- `--batch_size`: 批次大小
- `--epochs`: 训练轮数
- `--patience`: 早停耐心值

**训练监控：**
- 模型会自动保存最佳验证损失的检查点
- 使用学习率衰减策略
- 支持早停防止过拟合

### 3. 运行物理模拟

基本模拟：

```bash
python examples/run_simulation.py \
    --num_dislocations 20 \
    --num_sources 3 \
    --steps 1000 \
    --visualize \
    --save_data
```

高级模拟（含动画）：

```bash
python examples/run_simulation.py \
    --crystal_size 100 \
    --num_dislocations 30 \
    --num_sources 5 \
    --steps 2000 \
    --strain_rate 0.001 \
    --temperature 300 \
    --visualize \
    --create_animation \
    --output_dir simulation_output
```

**参数说明：**
- `--num_dislocations`: 初始位错数量
- `--num_sources`: Frank-Read源数量
- `--steps`: 模拟步数
- `--strain_rate`: 应变率 (s⁻¹)
- `--temperature`: 温度 (K)
- `--visualize`: 生成可视化图像
- `--create_animation`: 创建演化动画

**输出文件：**
- `final_dislocations.png`: 最终位错分布
- `final_density.png`: 位错密度图
- `final_stress.png`: 应力场
- `statistics_evolution.png`: 统计量演化
- `property_evolution.png`: 力学性能演化
- `evolution.gif`: 演化动画（可选）

### 4. 可视化结果

可视化模型预测：

```bash
python examples/visualize_results.py \
    --mode predictions \
    --model_path checkpoints/best_model.pth \
    --model_type cnn \
    --data_dir data/test \
    --use_stress \
    --num_samples 200 \
    --output_dir visualizations
```

可视化模拟数据：

```bash
python examples/visualize_results.py \
    --mode simulation \
    --data_path output/simulation_results.npz \
    --output_dir visualizations
```

**输出：**
- 预测 vs 真实值散点图
- 误差分布直方图
- 各性能的评估指标

## Python API 使用

### 使用物理引擎

```python
from src.physics.crystal import Crystal
from src.physics.dynamics import DislocationDynamics

# 创建晶体
crystal = Crystal(size=(100, 100))
crystal.initialize_random_dislocations(20)
crystal.initialize_sources(3)

# 创建模拟器
dynamics = DislocationDynamics(crystal, time_step=0.01)

# 运行模拟
for step in range(1000):
    dynamics.step(apply_strain_rate=1e-3)

# 获取结果
history = dynamics.history
snapshot = dynamics.get_snapshot()
```

### 使用深度学习模型

```python
import torch
from src.models.cnn_model import DislocationCNN

# 创建模型
model = DislocationCNN(input_channels=2, output_dim=4)

# 加载预训练权重
checkpoint = torch.load('checkpoints/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 预测
with torch.no_grad():
    output = model(input_image)
    yield_strength = output[0, 0].item()
```

### 分析力学性能

```python
from src.analysis.mechanical_properties import MechanicalPropertyAnalyzer

# 创建分析器
analyzer = MechanicalPropertyAnalyzer()

# 计算性能
dislocation_density = 1e14  # m^-2
yield_strength = analyzer.calculate_yield_strength(dislocation_density)
hardness = analyzer.calculate_hardness(yield_strength)

# 生成报告
report = analyzer.generate_property_report(
    dislocation_density,
    history=dynamics.history
)
```

### 可视化

```python
from src.utils.visualization import DislocationVisualizer

# 创建可视化器
visualizer = DislocationVisualizer()

# 绘制密度图
visualizer.plot_density_map(
    density_map,
    title='Dislocation Density',
    save_path='density.png'
)

# 绘制演化
visualizer.plot_statistics_evolution(
    history,
    save_path='evolution.png'
)
```

## 常见问题

### Q: 模拟运行太慢怎么办？

A: 可以：
1. 减少晶体尺寸 (`--crystal_size 50`)
2. 减少初始位错数量
3. 增加时间步长（注意稳定性）
4. 减少模拟步数

### Q: 如何调整模型以适应不同材料？

A: 修改材料参数：
```python
crystal = Crystal(
    shear_modulus=60.0,     # 铝：60 GPa
    lattice_constant=0.405  # 铝：0.405 nm
)

analyzer = MechanicalPropertyAnalyzer(
    shear_modulus=60.0,
    burgers_vector=0.405,
    taylor_constant=0.35
)
```

### Q: 如何提高模型预测精度？

A:
1. 增加训练数据量
2. 使用 `--use_stress` 添加应力场输入
3. 尝试不同模型架构（resnet, multitask）
4. 调整学习率和批次大小
5. 使用数据增强

### Q: 如何解释模型输出？

A: 模型输出四个力学性能：
- **yield_strength**: 屈服强度 (MPa) - 材料开始塑性变形的应力
- **hardness**: 硬度 (MPa) - 材料抵抗局部变形的能力
- **dislocation_density**: 位错密度 (m⁻²) - 单位面积的位错长度
- **strain_hardening**: 应变硬化率 (MPa) - 应力随应变增加的速率

## 高级功能

### 自定义位错配置

```python
from src.physics.dislocation import Dislocation

# 手动创建位错
dislocation1 = Dislocation(
    position=(50, 50),
    burgers_vector=(1.0, 0.0),
    character='edge'
)

crystal.add_dislocation(dislocation1)
```

### 批量处理

```python
import glob
from pathlib import Path

# 处理多个模拟
for sim_file in glob.glob('simulations/*.npz'):
    data = np.load(sim_file)
    # 分析数据...
```

### 结果导出

```python
# 导出为CSV
import pandas as pd

df = pd.DataFrame({
    'time': history['time'],
    'density': history['dislocation_density'],
    'stress': history['max_stress']
})
df.to_csv('results.csv', index=False)
```

## 性能优化建议

1. **GPU加速**：训练时自动使用GPU（如果可用）
2. **并行数据生成**：可以并行运行多个数据生成进程
3. **批处理**：使用DataLoader的多进程加载
4. **混合精度训练**：可以添加AMP支持加速训练

## 贡献

欢迎贡献代码、报告问题或提出建议！
