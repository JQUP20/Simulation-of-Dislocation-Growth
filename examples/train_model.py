"""
Training script for dislocation analysis models
位错分析模型训练脚本
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import argparse
from pathlib import Path

from src.models.cnn_model import DislocationCNN, ResNetDislocation
from src.models.property_predictor import MultiTaskPropertyPredictor
from src.data.dataset import DislocationDataset
from src.utils.metrics import ModelEvaluator, calculate_metrics
import numpy as np


def train_epoch(model, dataloader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for images, properties in dataloader:
        images = images.to(device)
        properties = properties.to(device)

        # 前向传播
        optimizer.zero_grad()
        outputs = model(images)

        # 计算损失
        if isinstance(outputs, dict):
            # 多任务学习
            loss = 0
            for i, key in enumerate(['yield_strength', 'hardness',
                                    'dislocation_density', 'strain_hardening']):
                if key in outputs:
                    loss += criterion(outputs[key], properties[:, i])
        else:
            loss = criterion(outputs, properties)

        # 反向传播
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


def validate(model, dataloader, criterion, device):
    """验证"""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for images, properties in dataloader:
            images = images.to(device)
            properties = properties.to(device)

            outputs = model(images)

            # 计算损失
            if isinstance(outputs, dict):
                loss = 0
                for i, key in enumerate(['yield_strength', 'hardness',
                                        'dislocation_density', 'strain_hardening']):
                    if key in outputs:
                        loss += criterion(outputs[key], properties[:, i])

                # 收集预测值（取第一个任务作为示例）
                first_key = list(outputs.keys())[0]
                all_predictions.append(outputs[first_key].cpu().numpy())
                all_targets.append(properties[:, 0].cpu().numpy())
            else:
                loss = criterion(outputs, properties)
                all_predictions.append(outputs.cpu().numpy())
                all_targets.append(properties.cpu().numpy())

            total_loss += loss.item()
            num_batches += 1

    avg_loss = total_loss / num_batches

    return avg_loss


def main(args):
    """主训练函数"""
    print("="*60)
    print("Training Dislocation Analysis Model")
    print("="*60)

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 加载数据集
    print(f"\nLoading dataset from {args.data_dir}...")
    dataset = DislocationDataset(
        data_dir=args.data_dir,
        use_stress_field=args.use_stress
    )

    # 划分训练集和验证集
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    print(f"Training samples: {train_size}")
    print(f"Validation samples: {val_size}")

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    # 创建模型
    print(f"\nCreating model: {args.model_type}")

    input_channels = 2 if args.use_stress else 1
    output_dim = 4  # yield_strength, hardness, density, hardening

    if args.model_type == 'cnn':
        model = DislocationCNN(
            input_channels=input_channels,
            output_dim=output_dim
        )
    elif args.model_type == 'resnet':
        model = ResNetDislocation(
            input_channels=input_channels,
            output_dim=output_dim
        )
    elif args.model_type == 'multitask':
        model = MultiTaskPropertyPredictor(
            input_channels=input_channels
        )
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")

    model = model.to(device)

    # 打印模型信息
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of parameters: {num_params:,}")

    # 损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )

    # 训练循环
    print(f"\nTraining for {args.epochs} epochs...")
    print("-" * 60)

    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(args.epochs):
        # 训练
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)

        # 验证
        val_loss = validate(model, val_loader, criterion, device)

        # 学习率调整
        scheduler.step(val_loss)

        print(f"Epoch {epoch+1}/{args.epochs} - "
              f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0

            save_path = Path(args.save_dir) / 'best_model.pth'
            save_path.parent.mkdir(parents=True, exist_ok=True)

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'args': vars(args)
            }, save_path)

            print(f"  -> Saved best model (val_loss: {val_loss:.4f})")
        else:
            patience_counter += 1

        # 早停
        if patience_counter >= args.patience:
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            break

    print("\n" + "="*60)
    print("Training completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved to: {args.save_dir}/best_model.pth")
    print("="*60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train dislocation analysis models'
    )

    parser.add_argument('--data_dir', type=str, required=True,
                       help='Path to training data directory')
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                       help='Directory to save models')
    parser.add_argument('--model_type', type=str, default='cnn',
                       choices=['cnn', 'resnet', 'multitask'],
                       help='Type of model to train')
    parser.add_argument('--use_stress', action='store_true',
                       help='Use stress field as additional input')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--patience', type=int, default=20,
                       help='Patience for early stopping')

    args = parser.parse_args()
    main(args)
