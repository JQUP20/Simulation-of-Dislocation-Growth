"""
Visualize simulation and model results
可视化模拟和模型结果
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
import argparse
from pathlib import Path

from src.models.cnn_model import DislocationCNN
from src.models.property_predictor import MultiTaskPropertyPredictor
from src.data.dataset import DislocationDataset
from src.utils.visualization import DislocationVisualizer
from src.utils.metrics import ModelEvaluator, calculate_metrics


def load_model(checkpoint_path, model_type='cnn', input_channels=2):
    """加载训练好的模型"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    if model_type == 'multitask':
        model = MultiTaskPropertyPredictor(input_channels=input_channels)
    else:
        model = DislocationCNN(input_channels=input_channels, output_dim=4)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    return model


def visualize_predictions(args):
    """可视化模型预测"""
    print("="*60)
    print("Visualizing Model Predictions")
    print("="*60)

    # 加载数据
    print(f"\nLoading dataset from {args.data_dir}...")
    dataset = DislocationDataset(
        data_dir=args.data_dir,
        use_stress_field=args.use_stress
    )

    # 加载模型
    print(f"Loading model from {args.model_path}...")
    input_channels = 2 if args.use_stress else 1
    model = load_model(args.model_path, args.model_type, input_channels)

    # 创建可视化器
    visualizer = DislocationVisualizer()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 收集预测和真实值
    all_predictions = {
        'yield_strength': [],
        'hardness': [],
        'dislocation_density': [],
        'strain_hardening': []
    }
    all_targets = {
        'yield_strength': [],
        'hardness': [],
        'dislocation_density': [],
        'strain_hardening': []
    }

    print("\nMaking predictions...")
    with torch.no_grad():
        for i in range(min(len(dataset), args.num_samples)):
            image, properties = dataset[i]
            image = image.unsqueeze(0)  # 添加批次维度

            # 预测
            outputs = model(image)

            if isinstance(outputs, dict):
                # 多任务模型
                for j, key in enumerate(['yield_strength', 'hardness',
                                        'dislocation_density', 'strain_hardening']):
                    if key in outputs:
                        all_predictions[key].append(outputs[key].item())
                        all_targets[key].append(properties[j].item())
            else:
                # 单任务模型
                pred = outputs.squeeze().numpy()
                target = properties.numpy()

                keys = ['yield_strength', 'hardness',
                       'dislocation_density', 'strain_hardening']
                for j, key in enumerate(keys):
                    all_predictions[key].append(pred[j])
                    all_targets[key].append(target[j])

    # 转换为numpy数组
    for key in all_predictions:
        all_predictions[key] = np.array(all_predictions[key])
        all_targets[key] = np.array(all_targets[key])

    # 计算并打印指标
    print("\nEvaluation Metrics:")
    print("-" * 60)

    for property_name in ['yield_strength', 'hardness',
                         'dislocation_density', 'strain_hardening']:
        if len(all_predictions[property_name]) > 0:
            metrics = calculate_metrics(
                all_targets[property_name],
                all_predictions[property_name]
            )

            print(f"\n{property_name}:")
            for metric_name, value in metrics.items():
                print(f"  {metric_name}: {value:.4f}")

            # 可视化预测对比
            visualizer.plot_prediction_comparison(
                all_targets[property_name],
                all_predictions[property_name],
                property_name=property_name.replace('_', ' ').title(),
                save_path=output_dir / f'{property_name}_comparison.png'
            )

    print(f"\nVisualizations saved to {output_dir}")


def visualize_simulation_data(args):
    """可视化模拟数据"""
    print("="*60)
    print("Visualizing Simulation Data")
    print("="*60)

    # 加载模拟数据
    print(f"\nLoading simulation data from {args.data_path}...")
    data = np.load(args.data_path, allow_pickle=True)

    history = data['history'].item()
    final_snapshot = data['final_snapshot'].item()
    properties = data['properties'].item()

    # 创建可视化器
    visualizer = DislocationVisualizer()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 绘制各种图
    print("\nGenerating visualizations...")

    # 统计量演化
    visualizer.plot_statistics_evolution(
        history,
        save_path=output_dir / 'statistics.png'
    )

    # 最终密度图
    visualizer.plot_density_map(
        final_snapshot['density_map'],
        title='Final Dislocation Density',
        save_path=output_dir / 'density.png'
    )

    # 最终应力场
    visualizer.plot_stress_field(
        final_snapshot['stress_field'],
        title='Final Stress Field',
        save_path=output_dir / 'stress.png'
    )

    # 位错分布
    if 'dislocation_positions' in final_snapshot:
        visualizer.plot_dislocation_distribution(
            final_snapshot['dislocation_positions'],
            (100, 100),  # 假设晶体尺寸
            save_path=output_dir / 'positions.png'
        )

    # 打印力学性能
    print("\nMechanical Properties:")
    print("-" * 60)
    for key, value in properties.items():
        print(f"  {key}: {value:.4f}")

    print(f"\nVisualizations saved to {output_dir}")


def main(args):
    """主函数"""
    if args.mode == 'predictions':
        visualize_predictions(args)
    elif args.mode == 'simulation':
        visualize_simulation_data(args)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Visualize simulation and model results'
    )

    parser.add_argument('--mode', type=str, required=True,
                       choices=['predictions', 'simulation'],
                       help='Visualization mode')

    # 模型预测可视化参数
    parser.add_argument('--model_path', type=str,
                       help='Path to trained model checkpoint')
    parser.add_argument('--model_type', type=str, default='cnn',
                       choices=['cnn', 'multitask'],
                       help='Type of model')
    parser.add_argument('--data_dir', type=str,
                       help='Path to test data directory')
    parser.add_argument('--use_stress', action='store_true',
                       help='Use stress field as input')
    parser.add_argument('--num_samples', type=int, default=100,
                       help='Number of samples to visualize')

    # 模拟数据可视化参数
    parser.add_argument('--data_path', type=str,
                       help='Path to simulation data (.npz)')

    # 通用参数
    parser.add_argument('--output_dir', type=str, default='visualizations',
                       help='Output directory for visualizations')

    args = parser.parse_args()
    main(args)
