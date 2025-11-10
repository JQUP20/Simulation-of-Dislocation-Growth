"""
Crystal structure and properties
晶体结构和性质
"""

import numpy as np
from typing import Tuple, List
from .dislocation import Dislocation, DislocationSource


class Crystal:
    """
    晶体结构类
    Represents a crystal lattice with dislocations

    Attributes:
        size: (width, height) 晶体尺寸 (nm)
        lattice_constant: 晶格常数 (nm)
        shear_modulus: 剪切模量 (GPa)
        poisson_ratio: 泊松比
        dislocations: 位错列表
        sources: 位错源列表
    """

    def __init__(
        self,
        size: Tuple[int, int] = (100, 100),
        lattice_constant: float = 0.25,  # nm (典型的金属)
        shear_modulus: float = 80.0,     # GPa
        poisson_ratio: float = 0.3
    ):
        self.size = size
        self.lattice_constant = lattice_constant
        self.shear_modulus = shear_modulus
        self.poisson_ratio = poisson_ratio

        self.dislocations: List[Dislocation] = []
        self.sources: List[DislocationSource] = []

        # 应力场和应变场
        self.stress_field = np.zeros(size)
        self.strain_field = np.zeros(size)

        # 位错密度 (m^-2)
        self.dislocation_density = 0.0

    def add_dislocation(self, dislocation: Dislocation):
        """添加位错到晶体"""
        self.dislocations.append(dislocation)
        self.update_dislocation_density()

    def add_dislocation_source(self, source: DislocationSource):
        """添加位错源"""
        self.sources.append(source)

    def remove_inactive_dislocations(self):
        """移除不活跃的位错"""
        self.dislocations = [d for d in self.dislocations if d.active]
        self.update_dislocation_density()

    def update_dislocation_density(self):
        """
        更新位错密度
        ρ = N / A (单位: m^-2)
        """
        area = (self.size[0] * self.lattice_constant * 1e-9) * \
               (self.size[1] * self.lattice_constant * 1e-9)  # m^2
        self.dislocation_density = len(self.dislocations) / area

    def calculate_stress_field(self):
        """
        计算总应力场
        Calculate total stress field from all dislocations
        """
        self.stress_field = np.zeros(self.size)

        # 创建网格点
        x = np.arange(self.size[0])
        y = np.arange(self.size[1])
        X, Y = np.meshgrid(x, y)
        points = np.stack([X, Y], axis=-1)

        # 叠加所有位错的应力场
        for dislocation in self.dislocations:
            if dislocation.active:
                for i in range(self.size[0]):
                    for j in range(self.size[1]):
                        point = np.array([i, j])
                        stress = dislocation.calculate_stress_at(
                            point,
                            self.shear_modulus
                        )
                        self.stress_field[j, i] += stress

        return self.stress_field

    def apply_external_stress(self, stress: float):
        """
        施加外部应力
        Apply external stress to the crystal

        Args:
            stress: 外部应力值 (GPa)
        """
        self.stress_field += stress

    def get_dislocation_density_map(self) -> np.ndarray:
        """
        获取位错密度分布图
        Get spatial distribution of dislocation density
        """
        density_map = np.zeros(self.size)

        for dislocation in self.dislocations:
            if dislocation.active:
                x, y = dislocation.position.astype(int)
                # 确保在边界内
                if 0 <= x < self.size[0] and 0 <= y < self.size[1]:
                    # 使用高斯核平滑
                    sigma = 2.0
                    for i in range(max(0, x-3), min(self.size[0], x+4)):
                        for j in range(max(0, y-3), min(self.size[1], y+4)):
                            r_sq = (i - x)**2 + (j - y)**2
                            density_map[j, i] += np.exp(-r_sq / (2 * sigma**2))

        return density_map

    def check_boundary_conditions(self):
        """
        检查边界条件，移除超出边界的位错
        Check boundary conditions and remove dislocations outside the crystal
        """
        for dislocation in self.dislocations:
            x, y = dislocation.position
            if x < 0 or x >= self.size[0] or y < 0 or y >= self.size[1]:
                dislocation.active = False

    def get_statistics(self) -> dict:
        """
        获取晶体统计信息
        Get statistical information about the crystal
        """
        active_dislocations = [d for d in self.dislocations if d.active]

        stats = {
            'num_dislocations': len(active_dislocations),
            'dislocation_density': self.dislocation_density,
            'avg_stress': np.mean(np.abs(self.stress_field)),
            'max_stress': np.max(np.abs(self.stress_field)),
            'num_sources': len([s for s in self.sources if s.active]),
        }

        return stats

    def initialize_random_dislocations(self, num_dislocations: int):
        """
        随机初始化位错
        Initialize random dislocations in the crystal

        Args:
            num_dislocations: 初始位错数量
        """
        for _ in range(num_dislocations):
            x = np.random.uniform(0, self.size[0])
            y = np.random.uniform(0, self.size[1])

            # 随机伯格斯矢量方向
            angle = np.random.uniform(0, 2 * np.pi)
            b = np.array([np.cos(angle), np.sin(angle)])

            # 随机位错类型
            character = np.random.choice(['edge', 'screw', 'mixed'])

            dislocation = Dislocation((x, y), b, character)
            self.add_dislocation(dislocation)

    def initialize_sources(self, num_sources: int, critical_stress: float = 1.0):
        """
        初始化位错源
        Initialize dislocation sources

        Args:
            num_sources: 位错源数量
            critical_stress: 临界激活应力
        """
        for _ in range(num_sources):
            x = np.random.uniform(0, self.size[0])
            y = np.random.uniform(0, self.size[1])

            source = DislocationSource((x, y), critical_stress)
            self.add_dislocation_source(source)
