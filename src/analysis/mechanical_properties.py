"""
Mechanical property analysis and prediction
力学性能分析和预测
"""

import numpy as np
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt


class MechanicalPropertyAnalyzer:
    """
    力学性能分析器
    Analyzes and predicts mechanical properties from dislocation data

    基于位错密度和分布计算材料的力学性能
    """

    def __init__(
        self,
        shear_modulus: float = 80.0,  # GPa
        burgers_vector: float = 0.25,  # nm
        taylor_constant: float = 0.3,
        base_strength: float = 100.0   # MPa
    ):
        """
        Args:
            shear_modulus: 剪切模量 (GPa)
            burgers_vector: 伯格斯矢量大小 (nm)
            taylor_constant: Taylor常数 α
            base_strength: 基础屈服强度 (MPa)
        """
        self.G = shear_modulus * 1000  # 转换为 MPa
        self.b = burgers_vector * 1e-9  # 转换为 m
        self.alpha = taylor_constant
        self.sigma_0 = base_strength

    def calculate_yield_strength(self, dislocation_density: float) -> float:
        """
        计算屈服强度
        Calculate yield strength using Taylor strengthening

        σ_y = σ_0 + α * G * b * √ρ

        Args:
            dislocation_density: 位错密度 (m^-2)

        Returns:
            屈服强度 (MPa)
        """
        if dislocation_density < 0:
            dislocation_density = 0

        taylor_contribution = self.alpha * self.G * self.b * np.sqrt(dislocation_density)
        yield_strength = self.sigma_0 + taylor_contribution

        return yield_strength

    def calculate_hardness(self, yield_strength: float) -> float:
        """
        计算硬度
        Calculate hardness from yield strength

        经验关系: H ≈ 3 * σ_y

        Args:
            yield_strength: 屈服强度 (MPa)

        Returns:
            硬度 (MPa)
        """
        return yield_strength / 3.0

    def calculate_strain_hardening_rate(
        self,
        density_history: List[float],
        time_steps: List[float]
    ) -> float:
        """
        计算应变硬化率
        Calculate strain hardening rate from dislocation density evolution

        θ = dσ/dε ≈ α * G * b * (dρ/dε) / (2√ρ)

        Args:
            density_history: 位错密度历史
            time_steps: 时间步列表

        Returns:
            应变硬化率 (MPa)
        """
        if len(density_history) < 2:
            return 0.0

        densities = np.array(density_history)
        times = np.array(time_steps)

        # 计算密度变化率
        d_rho_dt = np.gradient(densities, times)

        # 平均应变硬化率
        avg_density = np.mean(densities[densities > 0])
        if avg_density > 0:
            hardening_rate = self.alpha * self.G * self.b * \
                           np.mean(d_rho_dt) / (2 * np.sqrt(avg_density))
        else:
            hardening_rate = 0.0

        return hardening_rate

    def calculate_fracture_toughness(
        self,
        dislocation_density: float,
        grain_size: float = 10.0  # μm
    ) -> float:
        """
        估算断裂韧性
        Estimate fracture toughness

        简化模型: K_IC ∝ √(E * γ)
        其中 γ 是表面能，受位错影响

        Args:
            dislocation_density: 位错密度 (m^-2)
            grain_size: 晶粒尺寸 (μm)

        Returns:
            断裂韧性 (MPa√m)
        """
        # 简化的经验公式
        # 位错密度越高，韧性可能降低
        E = self.G * 2.6  # 杨氏模量估计
        gamma = 1.0  # J/m^2, 表面能

        # 位错密度的影响（简化）
        density_factor = 1.0 / (1.0 + np.sqrt(dislocation_density) * 1e-7)

        K_IC = np.sqrt(E * gamma) * density_factor

        return K_IC

    def analyze_stress_strain_curve(
        self,
        history: Dict[str, List],
        strain_rate: float = 1e-3
    ) -> Dict[str, np.ndarray]:
        """
        分析应力-应变曲线
        Analyze stress-strain curve from simulation history

        Args:
            history: 模拟历史数据
            strain_rate: 应变率 (s^-1)

        Returns:
            包含应变、应力等的字典
        """
        times = np.array(history['time'])
        densities = np.array(history['dislocation_density'])
        stresses = np.array(history['max_stress'])

        # 计算应变
        strains = strain_rate * times

        # 计算基于位错密度的流动应力
        flow_stress = np.array([
            self.calculate_yield_strength(rho) for rho in densities
        ])

        result = {
            'strain': strains,
            'stress': flow_stress,
            'measured_stress': stresses,
            'dislocation_density': densities
        }

        return result

    def predict_fatigue_life(
        self,
        initial_density: float,
        stress_amplitude: float,
        mean_stress: float
    ) -> float:
        """
        预测疲劳寿命
        Predict fatigue life using simplified model

        基于Coffin-Manson关系的简化模型

        Args:
            initial_density: 初始位错密度 (m^-2)
            stress_amplitude: 应力幅值 (MPa)
            mean_stress: 平均应力 (MPa)

        Returns:
            预测的疲劳循环次数
        """
        # Basquin方程的简化形式
        # N_f = C * (Δσ)^(-b)

        C = 1e10  # 常数
        b = 5.0   # 指数

        delta_sigma = 2 * stress_amplitude

        # 位错密度的影响
        density_factor = 1.0 + np.sqrt(initial_density) * 1e-7

        N_f = C * (delta_sigma / density_factor) ** (-b)

        return N_f

    def calculate_ductility(
        self,
        dislocation_density: float,
        mobile_fraction: float = 0.5
    ) -> float:
        """
        估算延展性
        Estimate ductility based on mobile dislocation fraction

        Args:
            dislocation_density: 总位错密度 (m^-2)
            mobile_fraction: 可移动位错的比例

        Returns:
            延展性指标（应变百分比）
        """
        # 简化模型：可移动位错越多，延展性越好
        mobile_density = dislocation_density * mobile_fraction

        # 经验关系
        if mobile_density > 0:
            ductility = 0.5 / np.sqrt(mobile_density * 1e-14)
        else:
            ductility = 1.0

        # 限制在合理范围
        ductility = np.clip(ductility, 0.01, 1.0)

        return ductility

    def generate_property_report(
        self,
        dislocation_density: float,
        history: Dict[str, List] = None
    ) -> Dict[str, float]:
        """
        生成完整的力学性能报告
        Generate comprehensive mechanical property report

        Args:
            dislocation_density: 当前位错密度
            history: 可选的历史数据

        Returns:
            性能参数字典
        """
        report = {}

        # 基本性能
        yield_strength = self.calculate_yield_strength(dislocation_density)
        report['yield_strength_MPa'] = yield_strength
        report['hardness_MPa'] = self.calculate_hardness(yield_strength)
        report['fracture_toughness_MPa_sqrt_m'] = self.calculate_fracture_toughness(
            dislocation_density
        )
        report['ductility_percent'] = self.calculate_ductility(dislocation_density) * 100

        # 如果有历史数据，计算额外的性能
        if history is not None:
            report['strain_hardening_rate_MPa'] = self.calculate_strain_hardening_rate(
                history['dislocation_density'],
                history['time']
            )

            # 疲劳寿命（假设应力幅值为屈服强度的50%）
            stress_amp = yield_strength * 0.5
            report['fatigue_life_cycles'] = self.predict_fatigue_life(
                dislocation_density,
                stress_amp,
                stress_amp
            )

        report['dislocation_density_m2'] = dislocation_density

        return report

    def plot_property_evolution(
        self,
        history: Dict[str, List],
        save_path: str = None
    ):
        """
        绘制性能演化图
        Plot mechanical property evolution

        Args:
            history: 模拟历史
            save_path: 保存路径
        """
        times = np.array(history['time'])
        densities = np.array(history['dislocation_density'])

        # 计算各个性能随时间的变化
        yield_strengths = [self.calculate_yield_strength(rho) for rho in densities]
        hardnesses = [self.calculate_hardness(ys) for ys in yield_strengths]

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # 位错密度
        axes[0, 0].plot(times, densities, 'b-', linewidth=2)
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Dislocation Density (m$^{-2}$)')
        axes[0, 0].set_title('Dislocation Density Evolution')
        axes[0, 0].grid(True, alpha=0.3)

        # 屈服强度
        axes[0, 1].plot(times, yield_strengths, 'r-', linewidth=2)
        axes[0, 1].set_xlabel('Time')
        axes[0, 1].set_ylabel('Yield Strength (MPa)')
        axes[0, 1].set_title('Yield Strength Evolution')
        axes[0, 1].grid(True, alpha=0.3)

        # 硬度
        axes[1, 0].plot(times, hardnesses, 'g-', linewidth=2)
        axes[1, 0].set_xlabel('Time')
        axes[1, 0].set_ylabel('Hardness (MPa)')
        axes[1, 0].set_title('Hardness Evolution')
        axes[1, 0].grid(True, alpha=0.3)

        # 应力
        if 'max_stress' in history:
            axes[1, 1].plot(times, history['max_stress'], 'm-', linewidth=2)
            axes[1, 1].set_xlabel('Time')
            axes[1, 1].set_ylabel('Max Stress (GPa)')
            axes[1, 1].set_title('Maximum Stress Evolution')
            axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        else:
            plt.show()

        plt.close()
