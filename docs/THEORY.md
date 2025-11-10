# 理论背景 / Theoretical Background

## 位错基础 / Dislocation Fundamentals

### 什么是位错？

位错（Dislocation）是晶体材料中的一种线缺陷，是材料塑性变形的主要载体。位错的运动和相互作用直接决定了材料的力学性能。

### 位错类型

1. **刃型位错（Edge Dislocation）**
   - 伯格斯矢量垂直于位错线
   - 应力场具有明显的各向异性

2. **螺型位错（Screw Dislocation）**
   - 伯格斯矢量平行于位错线
   - 应力场具有圆对称性

3. **混合位错（Mixed Dislocation）**
   - 介于刃型和螺型之间
   - 实际材料中最常见

## 位错动力学 / Dislocation Dynamics

### 运动方程

位错的速度与作用在其上的应力成正比：

```
v = M × τ
```

其中：
- `v`: 位错速度
- `M`: 位错迁移率（材料参数）
- `τ`: 有效应力

### 应力场

刃型位错在点 (x, y) 产生的应力场：

```
τ_xy = -G*b/(2π(1-ν)) × [y(x²-y²)/(x²+y²)²]
```

其中：
- `G`: 剪切模量
- `b`: 伯格斯矢量大小
- `ν`: 泊松比

### 位错相互作用

1. **同号位错**：相互排斥
2. **异号位错**：相互吸引，可能湮灭
3. **位错缠结**：高密度时形成复杂网络

### 位错增殖

**Frank-Read源**是重要的位错增殖机制：
- 当应力超过临界值时激活
- 产生位错环，增加位错密度
- 导致应变硬化

## 力学性能关系 / Mechanical Property Relations

### Taylor强化定律

位错密度 ρ 与屈服强度 σ_y 的关系：

```
σ_y = σ_0 + α × G × b × √ρ
```

其中：
- `σ_0`: 基础屈服强度（晶格摩擦应力）
- `α`: Taylor常数（通常 0.2-0.5）
- `G`: 剪切模量
- `b`: 伯格斯矢量大小
- `ρ`: 位错密度 (m⁻²)

### 硬度关系

经验关系（Tabor关系）：

```
H ≈ 3 × σ_y
```

其中 H 是硬度，σ_y 是屈服强度。

### 应变硬化

应变硬化率 θ：

```
θ = dσ/dε ∝ G × b × √ρ
```

位错密度随塑性应变增加而增加，导致材料变硬。

### 断裂韧性

位错对断裂韧性的影响：
- 适量位错：阻碍裂纹扩展，提高韧性
- 过多位错：形成裂纹源，降低韧性

## 深度学习在位错分析中的应用

### 1. CNN用于图像识别

- **输入**：位错密度图、应力场
- **输出**：位错特征、力学性能
- **优势**：捕捉空间模式，识别复杂位错结构

### 2. LSTM用于时序预测

- **输入**：历史位错分布序列
- **输出**：未来位错演化
- **优势**：学习动力学规律，预测长期行为

### 3. 多任务学习

同时预测多个力学性能：
- 屈服强度
- 硬度
- 断裂韧性
- 应变硬化率

利用任务间的相关性提高预测精度。

## 模拟方法

### 离散位错动力学（DDD）

本项目采用的简化DDD方法：
1. 将每个位错视为点缺陷
2. 计算位错间相互作用
3. 更新位错位置
4. 处理位错湮灭和增殖

### 时间积分

使用显式欧拉法：

```
x(t+Δt) = x(t) + v(t) × Δt
```

### 边界条件

- **周期性边界**：模拟无限大晶体
- **固定边界**：位错到达边界即消失
- **自由表面**：考虑镜像力

## 参考文献

1. Hirth, J. P., & Lothe, J. (1982). *Theory of Dislocations*. Wiley.

2. Hull, D., & Bacon, D. J. (2011). *Introduction to Dislocations*. Butterworth-Heinemann.

3. Bulatov, V. V., & Cai, W. (2006). *Computer Simulations of Dislocations*. Oxford University Press.

4. Taylor, G. I. (1934). The mechanism of plastic deformation of crystals. *Proceedings of the Royal Society of London*.

5. Frank, F. C., & Read, W. T. (1950). Multiplication processes for slow moving dislocations. *Physical Review*.
