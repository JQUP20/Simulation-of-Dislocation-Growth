"""
Dislocation dynamics simulation engine
位错动力学模拟引擎
"""

import numpy as np
from typing import List, Optional, Tuple
from .crystal import Crystal
from .dislocation import Dislocation


class DislocationDynamics:
    """
    位错动力学模拟器
    Dislocation dynamics simulator

    实现位错的运动、相互作用和增殖
    """

    def __init__(
        self,
        crystal: Crystal,
        mobility: float = 1.0,
        time_step: float = 0.01,
        temperature: float = 300.0  # K
    ):
        """
        Args:
            crystal: 晶体对象
            mobility: 位错迁移率
            time_step: 时间步长
            temperature: 温度 (K)
        """
        self.crystal = crystal
        self.mobility = mobility
        self.dt = time_step
        self.temperature = temperature
        self.time = 0.0

        # 物理常数
        self.boltzmann = 1.380649e-23  # J/K

        # 历史记录
        self.history = {
            'time': [],
            'num_dislocations': [],
            'dislocation_density': [],
            'avg_stress': [],
            'max_stress': []
        }

    def calculate_dislocation_interactions(self):
        """
        计算位错之间的相互作用
        Calculate interactions between dislocations
        """
        dislocations = self.crystal.dislocations
        n = len(dislocations)

        # 重置应力
        for d in dislocations:
            d.stress = 0.0

        # 计算两两之间的相互作用
        for i in range(n):
            if not dislocations[i].active:
                continue

            for j in range(i + 1, n):
                if not dislocations[j].active:
                    continue

                # 计算位错i对位错j的作用力
                stress_ij = dislocations[i].calculate_stress_at(
                    dislocations[j].position,
                    self.crystal.shear_modulus
                )
                dislocations[j].stress += stress_ij

                # 计算位错j对位错i的作用力
                stress_ji = dislocations[j].calculate_stress_at(
                    dislocations[i].position,
                    self.crystal.shear_modulus
                )
                dislocations[i].stress += stress_ji

                # 检查是否发生湮灭
                distance = np.linalg.norm(
                    dislocations[i].position - dislocations[j].position
                )
                if distance < 1.0:  # 湮灭距离
                    # 检查伯格斯矢量是否相反
                    b_dot = np.dot(
                        dislocations[i].burgers_vector,
                        dislocations[j].burgers_vector
                    )
                    if b_dot < -0.9:  # 相反方向
                        dislocations[i].active = False
                        dislocations[j].active = False

    def apply_external_load(self, strain_rate: float):
        """
        施加外部载荷
        Apply external loading (strain rate control)

        Args:
            strain_rate: 应变率 (s^-1)
        """
        # 应力增量 = 弹性模量 × 应变增量
        elastic_modulus = self.crystal.shear_modulus
        stress_increment = elastic_modulus * strain_rate * self.dt

        self.crystal.apply_external_stress(stress_increment)

        # 将外部应力添加到每个位错上
        for dislocation in self.crystal.dislocations:
            if dislocation.active:
                dislocation.stress += stress_increment

    def activate_sources(self):
        """
        激活位错源，生成新位错
        Activate dislocation sources to generate new dislocations
        """
        for source in self.crystal.sources:
            # 计算源位置的局部应力
            local_stress = 0.0
            for dislocation in self.crystal.dislocations:
                if dislocation.active:
                    local_stress += dislocation.calculate_stress_at(
                        source.position,
                        self.crystal.shear_modulus
                    )

            # 检查是否激活
            if source.can_activate(local_stress):
                # 有一定概率生成位错
                activation_probability = min(
                    abs(local_stress) / source.critical_stress * self.dt,
                    1.0
                )

                if np.random.random() < activation_probability:
                    new_dislocation = source.generate_dislocation()
                    if new_dislocation is not None:
                        self.crystal.add_dislocation(new_dislocation)

    def update_positions(self):
        """
        更新所有位错的位置
        Update positions of all dislocations
        """
        for dislocation in self.crystal.dislocations:
            if dislocation.active:
                # 考虑热激活
                thermal_stress = self._thermal_activation()
                total_stress = dislocation.stress + thermal_stress

                # 临时设置总应力
                original_stress = dislocation.stress
                dislocation.stress = total_stress

                # 更新位置
                dislocation.update_position(self.dt, self.mobility)

                # 恢复原始应力
                dislocation.stress = original_stress

    def _thermal_activation(self) -> float:
        """
        计算热激活贡献
        Calculate thermal activation contribution
        """
        # 简化的热激活模型
        thermal_energy = self.boltzmann * self.temperature
        # 归一化到应力单位
        thermal_stress = np.random.normal(0, thermal_energy * 1e-9)
        return thermal_stress

    def step(self, apply_strain_rate: Optional[float] = None):
        """
        执行一个时间步的模拟
        Execute one simulation time step

        Args:
            apply_strain_rate: 可选的应变率
        """
        # 1. 施加外部载荷
        if apply_strain_rate is not None:
            self.apply_external_load(apply_strain_rate)

        # 2. 计算位错相互作用
        self.calculate_dislocation_interactions()

        # 3. 激活位错源
        self.activate_sources()

        # 4. 更新位错位置
        self.update_positions()

        # 5. 检查边界条件
        self.crystal.check_boundary_conditions()

        # 6. 移除不活跃的位错
        self.crystal.remove_inactive_dislocations()

        # 7. 更新应力场
        self.crystal.calculate_stress_field()

        # 8. 更新时间
        self.time += self.dt

        # 9. 记录历史
        self._record_history()

    def _record_history(self):
        """记录模拟历史"""
        stats = self.crystal.get_statistics()

        self.history['time'].append(self.time)
        self.history['num_dislocations'].append(stats['num_dislocations'])
        self.history['dislocation_density'].append(stats['dislocation_density'])
        self.history['avg_stress'].append(stats['avg_stress'])
        self.history['max_stress'].append(stats['max_stress'])

    def run(
        self,
        num_steps: int,
        strain_rate: Optional[float] = None,
        record_interval: int = 1
    ) -> dict:
        """
        运行模拟
        Run the simulation

        Args:
            num_steps: 模拟步数
            strain_rate: 应变率
            record_interval: 记录间隔

        Returns:
            模拟历史数据
        """
        for step in range(num_steps):
            self.step(strain_rate)

            if step % record_interval == 0:
                print(f"Step {step}/{num_steps}, "
                      f"Dislocations: {len(self.crystal.dislocations)}, "
                      f"Density: {self.crystal.dislocation_density:.2e} m^-2")

        return self.history

    def get_snapshot(self) -> dict:
        """
        获取当前状态快照
        Get current state snapshot for analysis

        Returns:
            包含位错位置、应力场等的字典
        """
        snapshot = {
            'time': self.time,
            'dislocation_positions': np.array([
                d.position for d in self.crystal.dislocations if d.active
            ]),
            'dislocation_burgers': np.array([
                d.burgers_vector for d in self.crystal.dislocations if d.active
            ]),
            'stress_field': self.crystal.stress_field.copy(),
            'density_map': self.crystal.get_dislocation_density_map(),
            'statistics': self.crystal.get_statistics()
        }

        return snapshot
