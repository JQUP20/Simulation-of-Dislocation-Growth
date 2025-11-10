"""
Generate training data for deep learning models
生成训练数据
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import argparse
from src.data.generator import DislocationDataGenerator


def main(args):
    """主函数"""
    print("="*60)
    print("Generating Training Data")
    print("="*60)

    # 创建数据生成器
    generator = DislocationDataGenerator(
        num_samples=args.num_samples,
        crystal_size=(args.crystal_size, args.crystal_size),
        max_dislocations=args.max_dislocations,
        simulation_steps=args.simulation_steps,
        save_interval=args.save_interval
    )

    # 生成数据集
    if args.dataset_type == 'static':
        print("\nGenerating static dataset for CNN training...")
        generator.generate_dataset(
            output_dir=args.output_dir,
            vary_parameters=args.vary_parameters
        )
    elif args.dataset_type == 'sequence':
        print("\nGenerating time series dataset for LSTM training...")
        generator.generate_time_series_dataset(
            output_dir=args.output_dir,
            sequence_length=args.sequence_length
        )
    else:
        raise ValueError(f"Unknown dataset type: {args.dataset_type}")

    print("\nData generation completed!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Generate training data for deep learning models'
    )

    parser.add_argument('--dataset_type', type=str, required=True,
                       choices=['static', 'sequence'],
                       help='Type of dataset to generate')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for generated data')
    parser.add_argument('--num_samples', type=int, default=1000,
                       help='Number of samples to generate')
    parser.add_argument('--crystal_size', type=int, default=100,
                       help='Crystal size (square)')
    parser.add_argument('--max_dislocations', type=int, default=50,
                       help='Maximum number of dislocations')
    parser.add_argument('--simulation_steps', type=int, default=100,
                       help='Number of simulation steps per sample')
    parser.add_argument('--save_interval', type=int, default=10,
                       help='Interval for saving snapshots')
    parser.add_argument('--vary_parameters', action='store_true',
                       help='Vary simulation parameters across samples')
    parser.add_argument('--sequence_length', type=int, default=20,
                       help='Length of time sequences (for LSTM)')

    args = parser.parse_args()
    main(args)
