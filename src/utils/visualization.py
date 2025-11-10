"""
Visualization tools for dislocation simulations
位错模拟的可视化工具
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from typing import List, Optional, Tuple


class DislocationVisualizer:
    """
    位错可视化工具
    Visualization tools for dislocation simulations
    """

    def __init__(self, figsize: Tuple[int, int] = (10, 8)):
        """
        Args:
            figsize: 图像尺寸
        """
        self.figsize = figsize
        self.cmap = 'viridis'

        # 设置样式
        sns.set_style("whitegrid")
        plt.rcParams['font.size'] = 10

    def plot_dislocation_distribution(
        self,
        positions: np.ndarray,
        crystal_size: Tuple[int, int],
        burgers_vectors: Optional[np.ndarray] = None,
        save_path: Optional[str] = None
    ):
        """
        绘制位错分布图
        Plot dislocation distribution

        Args:
            positions: (N, 2) 位错位置
            crystal_size: 晶体尺寸
            burgers_vectors: (N, 2) 伯格斯矢量
            save_path: 保存路径
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        if len(positions) == 0:
            ax.text(0.5, 0.5, 'No dislocations',
                   ha='center', va='center', transform=ax.transAxes)
        else:
            # 绘制位错位置
            ax.scatter(positions[:, 0], positions[:, 1],
                      c='red', s=50, alpha=0.6, marker='o',
                      label='Dislocations')

            # 如果有伯格斯矢量，绘制箭头
            if burgers_vectors is not None:
                scale = 5.0
                ax.quiver(positions[:, 0], positions[:, 1],
                         burgers_vectors[:, 0], burgers_vectors[:, 1],
                         scale=scale, alpha=0.5, width=0.003,
                         label='Burgers vectors')

        ax.set_xlim(0, crystal_size[0])
        ax.set_ylim(0, crystal_size[1])
        ax.set_xlabel('X (lattice units)')
        ax.set_ylabel('Y (lattice units)')
        ax.set_title('Dislocation Distribution')
        ax.legend()
        ax.set_aspect('equal')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved to {save_path}")
        else:
            plt.show()

        plt.close()

    def plot_density_map(
        self,
        density_map: np.ndarray,
        title: str = 'Dislocation Density Map',
        save_path: Optional[str] = None
    ):
        """
        绘制位错密度图
        Plot dislocation density map

        Args:
            density_map: (H, W) 密度图
            title: 标题
            save_path: 保存路径
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        im = ax.imshow(density_map, cmap=self.cmap, origin='lower',
                      interpolation='bilinear')

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Dislocation Density')

        ax.set_xlabel('X (lattice units)')
        ax.set_ylabel('Y (lattice units)')
        ax.set_title(title)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    def plot_stress_field(
        self,
        stress_field: np.ndarray,
        title: str = 'Stress Field',
        save_path: Optional[str] = None
    ):
        """
        绘制应力场
        Plot stress field

        Args:
            stress_field: (H, W) 应力场
            title: 标题
            save_path: 保存路径
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        # 使用发散colormap以突出正负应力
        im = ax.imshow(stress_field, cmap='RdBu_r', origin='lower',
                      interpolation='bilinear')

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Stress (GPa)')

        ax.set_xlabel('X (lattice units)')
        ax.set_ylabel('Y (lattice units)')
        ax.set_title(title)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    def plot_combined_view(
        self,
        density_map: np.ndarray,
        stress_field: np.ndarray,
        positions: np.ndarray,
        crystal_size: Tuple[int, int],
        save_path: Optional[str] = None
    ):
        """
        绘制组合视图
        Plot combined view of density, stress, and positions

        Args:
            density_map: 密度图
            stress_field: 应力场
            positions: 位错位置
            crystal_size: 晶体尺寸
            save_path: 保存路径
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # 密度图
        im1 = axes[0].imshow(density_map, cmap='viridis', origin='lower')
        axes[0].set_title('Dislocation Density')
        axes[0].set_xlabel('X')
        axes[0].set_ylabel('Y')
        plt.colorbar(im1, ax=axes[0])

        # 应力场
        im2 = axes[1].imshow(stress_field, cmap='RdBu_r', origin='lower')
        axes[1].set_title('Stress Field')
        axes[1].set_xlabel('X')
        axes[1].set_ylabel('Y')
        plt.colorbar(im2, ax=axes[1])

        # 位错分布
        if len(positions) > 0:
            axes[2].scatter(positions[:, 0], positions[:, 1],
                          c='red', s=30, alpha=0.6)
        axes[2].set_xlim(0, crystal_size[0])
        axes[2].set_ylim(0, crystal_size[1])
        axes[2].set_title('Dislocation Positions')
        axes[2].set_xlabel('X')
        axes[2].set_ylabel('Y')
        axes[2].set_aspect('equal')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    def create_evolution_animation(
        self,
        snapshots: List[dict],
        save_path: str,
        fps: int = 10,
        field_type: str = 'density'
    ):
        """
        创建演化动画
        Create animation of dislocation evolution

        Args:
            snapshots: 快照列表
            save_path: 保存路径 (.mp4 or .gif)
            fps: 帧率
            field_type: 'density' or 'stress'
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        # 初始化
        if field_type == 'density':
            data = snapshots[0]['density_map']
            title_prefix = 'Dislocation Density'
            cmap = 'viridis'
        else:
            data = snapshots[0]['stress_field']
            title_prefix = 'Stress Field'
            cmap = 'RdBu_r'

        im = ax.imshow(data, cmap=cmap, origin='lower', animated=True)
        cbar = plt.colorbar(im, ax=ax)
        title = ax.set_title(f'{title_prefix} - t=0.0')

        def update(frame):
            """更新函数"""
            snapshot = snapshots[frame]

            if field_type == 'density':
                data = snapshot['density_map']
            else:
                data = snapshot['stress_field']

            im.set_array(data)
            title.set_text(f'{title_prefix} - t={snapshot["time"]:.2f}')

            return [im, title]

        anim = animation.FuncAnimation(
            fig, update,
            frames=len(snapshots),
            interval=1000/fps,
            blit=True
        )

        # 保存动画
        if save_path.endswith('.mp4'):
            writer = animation.FFMpegWriter(fps=fps)
            anim.save(save_path, writer=writer)
        elif save_path.endswith('.gif'):
            writer = animation.PillowWriter(fps=fps)
            anim.save(save_path, writer=writer)
        else:
            print("Unsupported format. Use .mp4 or .gif")

        plt.close()
        print(f"Animation saved to {save_path}")

    def plot_statistics_evolution(
        self,
        history: dict,
        save_path: Optional[str] = None
    ):
        """
        绘制统计量演化
        Plot evolution of statistical quantities

        Args:
            history: 历史数据字典
            save_path: 保存路径
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        times = history['time']

        # 位错数量
        axes[0, 0].plot(times, history['num_dislocations'], 'b-', linewidth=2)
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Number of Dislocations')
        axes[0, 0].set_title('Dislocation Count Evolution')
        axes[0, 0].grid(True, alpha=0.3)

        # 位错密度
        axes[0, 1].plot(times, history['dislocation_density'], 'r-', linewidth=2)
        axes[0, 1].set_xlabel('Time')
        axes[0, 1].set_ylabel('Dislocation Density (m$^{-2}$)')
        axes[0, 1].set_title('Dislocation Density Evolution')
        axes[0, 1].grid(True, alpha=0.3)

        # 平均应力
        axes[1, 0].plot(times, history['avg_stress'], 'g-', linewidth=2)
        axes[1, 0].set_xlabel('Time')
        axes[1, 0].set_ylabel('Average Stress (GPa)')
        axes[1, 0].set_title('Average Stress Evolution')
        axes[1, 0].grid(True, alpha=0.3)

        # 最大应力
        axes[1, 1].plot(times, history['max_stress'], 'm-', linewidth=2)
        axes[1, 1].set_xlabel('Time')
        axes[1, 1].set_ylabel('Maximum Stress (GPa)')
        axes[1, 1].set_title('Maximum Stress Evolution')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    def plot_prediction_comparison(
        self,
        true_values: np.ndarray,
        predicted_values: np.ndarray,
        property_name: str = 'Property',
        save_path: Optional[str] = None
    ):
        """
        绘制预测与真实值对比
        Plot comparison between predicted and true values

        Args:
            true_values: 真实值
            predicted_values: 预测值
            property_name: 性能名称
            save_path: 保存路径
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 散点图
        axes[0].scatter(true_values, predicted_values, alpha=0.5)
        axes[0].plot([true_values.min(), true_values.max()],
                    [true_values.min(), true_values.max()],
                    'r--', linewidth=2, label='Perfect prediction')
        axes[0].set_xlabel(f'True {property_name}')
        axes[0].set_ylabel(f'Predicted {property_name}')
        axes[0].set_title(f'{property_name} Prediction')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 误差分布
        errors = predicted_values - true_values
        axes[1].hist(errors, bins=30, edgecolor='black', alpha=0.7)
        axes[1].axvline(0, color='r', linestyle='--', linewidth=2)
        axes[1].set_xlabel('Prediction Error')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Error Distribution')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()
