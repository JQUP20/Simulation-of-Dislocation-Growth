"""
Run dislocation dynamics simulation
运行位错动力学模拟
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import argparse
from pathlib import Path

from src.physics.crystal import Crystal
from src.physics.dynamics import DislocationDynamics
from src.analysis.mechanical_properties import MechanicalPropertyAnalyzer
from src.utils.visualization import DislocationVisualizer


def main(args):
    """主模拟函数"""
    print("="*60)
    print("Dislocation Dynamics Simulation")
    print("="*60)

    # 创建晶体
    print(f"\nCreating crystal of size {args.crystal_size}x{args.crystal_size}...")
    crystal = Crystal(
        size=(args.crystal_size, args.crystal_size),
        lattice_constant=0.25,
        shear_modulus=args.shear_modulus
    )

    # 初始化位错
    print(f"Initializing {args.num_dislocations} dislocations...")
    crystal.initialize_random_dislocations(args.num_dislocations)

    # 初始化位错源
    print(f"Initializing {args.num_sources} dislocation sources...")
    crystal.initialize_sources(args.num_sources, critical_stress=1.0)

    # 创建动力学模拟器
    print("\nCreating dynamics simulator...")
    dynamics = DislocationDynamics(
        crystal,
        mobility=args.mobility,
        time_step=args.time_step,
        temperature=args.temperature
    )

    # 运行模拟
    print(f"\nRunning simulation for {args.steps} steps...")
    print(f"Strain rate: {args.strain_rate} s^-1")
    print("-" * 60)

    snapshots = []
    snapshot_interval = max(1, args.steps // 20)  # 保存20个快照

    for step in range(args.steps):
        dynamics.step(apply_strain_rate=args.strain_rate)

        if step % snapshot_interval == 0:
            snapshot = dynamics.get_snapshot()
            snapshots.append(snapshot)

            stats = snapshot['statistics']
            print(f"Step {step}/{args.steps}: "
                  f"Dislocations={stats['num_dislocations']}, "
                  f"Density={stats['dislocation_density']:.2e} m^-2")

    print("\n" + "="*60)
    print("Simulation completed!")
    print("="*60)

    # 分析结果
    print("\nAnalyzing mechanical properties...")
    analyzer = MechanicalPropertyAnalyzer(
        shear_modulus=args.shear_modulus
    )

    final_density = dynamics.history['dislocation_density'][-1]
    property_report = analyzer.generate_property_report(
        final_density,
        dynamics.history
    )

    print("\nMechanical Properties:")
    print("-" * 60)
    for key, value in property_report.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")

    # 可视化
    if args.visualize:
        print("\nGenerating visualizations...")
        visualizer = DislocationVisualizer()

        # 创建输出目录
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 绘制最终状态
        final_snapshot = snapshots[-1]

        # 位错分布
        visualizer.plot_dislocation_distribution(
            final_snapshot['dislocation_positions'],
            crystal.size,
            final_snapshot['dislocation_burgers'],
            save_path=output_dir / 'final_dislocations.png'
        )

        # 密度图
        visualizer.plot_density_map(
            final_snapshot['density_map'],
            title='Final Dislocation Density',
            save_path=output_dir / 'final_density.png'
        )

        # 应力场
        visualizer.plot_stress_field(
            final_snapshot['stress_field'],
            title='Final Stress Field',
            save_path=output_dir / 'final_stress.png'
        )

        # 组合视图
        visualizer.plot_combined_view(
            final_snapshot['density_map'],
            final_snapshot['stress_field'],
            final_snapshot['dislocation_positions'],
            crystal.size,
            save_path=output_dir / 'combined_view.png'
        )

        # 统计量演化
        visualizer.plot_statistics_evolution(
            dynamics.history,
            save_path=output_dir / 'statistics_evolution.png'
        )

        # 力学性能演化
        analyzer.plot_property_evolution(
            dynamics.history,
            save_path=output_dir / 'property_evolution.png'
        )

        print(f"\nVisualization saved to {output_dir}")

        # 创建动画（如果需要）
        if args.create_animation and len(snapshots) > 1:
            print("\nCreating animation...")
            visualizer.create_evolution_animation(
                snapshots,
                save_path=output_dir / 'evolution.gif',
                fps=5,
                field_type='density'
            )

    # 保存数据
    if args.save_data:
        print(f"\nSaving simulation data to {args.output_dir}...")
        np.savez(
            output_dir / 'simulation_results.npz',
            history=dynamics.history,
            final_snapshot=final_snapshot,
            properties=property_report
        )

    print("\nDone!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Run dislocation dynamics simulation'
    )

    # 晶体参数
    parser.add_argument('--crystal_size', type=int, default=100,
                       help='Crystal size (square)')
    parser.add_argument('--shear_modulus', type=float, default=80.0,
                       help='Shear modulus (GPa)')

    # 初始条件
    parser.add_argument('--num_dislocations', type=int, default=20,
                       help='Initial number of dislocations')
    parser.add_argument('--num_sources', type=int, default=3,
                       help='Number of dislocation sources')

    # 模拟参数
    parser.add_argument('--steps', type=int, default=1000,
                       help='Number of simulation steps')
    parser.add_argument('--time_step', type=float, default=0.01,
                       help='Time step')
    parser.add_argument('--strain_rate', type=float, default=1e-3,
                       help='Applied strain rate (s^-1)')
    parser.add_argument('--mobility', type=float, default=1.0,
                       help='Dislocation mobility')
    parser.add_argument('--temperature', type=float, default=300.0,
                       help='Temperature (K)')

    # 输出选项
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualizations')
    parser.add_argument('--create_animation', action='store_true',
                       help='Create evolution animation')
    parser.add_argument('--save_data', action='store_true',
                       help='Save simulation data')
    parser.add_argument('--output_dir', type=str, default='output',
                       help='Output directory')

    args = parser.parse_args()
    main(args)
