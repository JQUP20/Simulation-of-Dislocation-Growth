"""
Dislocation class definitions and properties
位错类定义和属性
"""

import numpy as np
from typing import Tuple, Optional


class Dislocation:
    """
    单个位错的表示
    Represents a single dislocation in the crystal

    Attributes:
        position: (x, y) 位错位置
        burgers_vector: 伯格斯矢量
        line_direction: 位错线方向 (对于3D，默认为z方向)
        character: 位错类型 ('edge', 'screw', 'mixed')
        velocity: 位错速度
        stress: 作用在位错上的应力
    """

    def __init__(
        self,
        position: Tuple[float, float],
        burgers_vector: Tuple[float, float] = (1.0, 0.0),
        character: str = 'edge'
    ):
        self.position = np.array(position, dtype=float)
        self.burgers_vector = np.array(burgers_vector, dtype=float)
        self.character = character  # 'edge', 'screw', or 'mixed'
        self.velocity = np.zeros(2)
        self.stress = 0.0
        self.active = True  # 位错是否活跃

    def update_position(self, dt: float, mobility: float = 1.0):
        """
        更新位错位置
        Update dislocation position based on velocity

        Args:
            dt: 时间步长
            mobility: 位错迁移率
        """
        if self.active:
            self.velocity = mobility * self.stress * np.array([1.0, 0.0])
            self.position += self.velocity * dt

    def calculate_stress_at(self, point: np.ndarray, shear_modulus: float = 1.0) -> float:
        """
        计算位错在某点产生的应力
        Calculate stress field at a given point due to this dislocation

        Args:
            point: 计算应力的点坐标
            shear_modulus: 剪切模量 (GPa)

        Returns:
            应力值
        """
        r = point - self.position
        distance = np.linalg.norm(r)

        if distance < 1e-6:  # 避免除零
            return 0.0

        # 简化的弹性应力场（刃型位错）
        # τ = G*b/(2π(1-ν)) * (y(x²-y²)/(x²+y²)²)
        b = np.linalg.norm(self.burgers_vector)
        poisson = 0.3

        x, y = r[0], r[1]
        r_sq = x**2 + y**2

        if self.character == 'edge':
            # 刃型位错应力场
            stress = (shear_modulus * b / (2 * np.pi * (1 - poisson))) * \
                     (y * (x**2 - y**2) / (r_sq**2))
        elif self.character == 'screw':
            # 螺型位错应力场
            stress = (shear_modulus * b / (2 * np.pi)) * (y / r_sq)
        else:
            # 混合位错
            stress = (shear_modulus * b / (2 * np.pi)) * (y / r_sq)

        return stress

    def __repr__(self):
        return f"Dislocation(pos={self.position}, b={self.burgers_vector}, type={self.character})"


class DislocationLine:
    """
    位错线的表示（用于更复杂的3D模拟）
    Represents a dislocation line (for more complex 3D simulations)
    """

    def __init__(self, points: np.ndarray, burgers_vector: np.ndarray):
        """
        Args:
            points: 位错线上的点 (N, 3)
            burgers_vector: 伯格斯矢量
        """
        self.points = np.array(points)
        self.burgers_vector = np.array(burgers_vector)
        self.num_segments = len(points) - 1

    def get_length(self) -> float:
        """计算位错线总长度"""
        segments = np.diff(self.points, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        return np.sum(lengths)

    def discretize(self, segment_length: float):
        """
        重新离散化位错线
        Re-discretize the dislocation line with specified segment length
        """
        total_length = self.get_length()
        num_points = int(total_length / segment_length) + 1

        # 使用线性插值重新采样
        old_points = self.points
        new_points = []

        current_pos = old_points[0]
        new_points.append(current_pos)

        for i in range(1, len(old_points)):
            direction = old_points[i] - old_points[i-1]
            segment_len = np.linalg.norm(direction)
            direction = direction / segment_len

            remaining = segment_len
            while remaining > segment_length:
                current_pos = current_pos + direction * segment_length
                new_points.append(current_pos.copy())
                remaining -= segment_length

        self.points = np.array(new_points)
        self.num_segments = len(self.points) - 1


class DislocationSource:
    """
    位错源 (Frank-Read源)
    Dislocation source (Frank-Read source)
    """

    def __init__(self, position: Tuple[float, float], critical_stress: float = 1.0):
        """
        Args:
            position: 位错源位置
            critical_stress: 激活位错源所需的临界应力
        """
        self.position = np.array(position)
        self.critical_stress = critical_stress
        self.active = True
        self.activation_count = 0

    def can_activate(self, applied_stress: float) -> bool:
        """
        判断位错源是否可以激活
        Check if the source can be activated under given stress
        """
        return self.active and abs(applied_stress) > self.critical_stress

    def generate_dislocation(self) -> Dislocation:
        """
        生成新的位错
        Generate a new dislocation from this source
        """
        if self.active:
            self.activation_count += 1
            # 在源附近生成位错
            offset = np.random.randn(2) * 0.5
            new_pos = self.position + offset
            return Dislocation(new_pos, burgers_vector=(1.0, 0.0))
        return None
