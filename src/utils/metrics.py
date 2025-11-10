"""
Metrics and evaluation tools
评估指标和工具
"""

import numpy as np
import torch
from typing import Dict, List, Tuple
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """
    计算回归指标
    Calculate regression metrics

    Args:
        y_true: 真实值
        y_pred: 预测值

    Returns:
        包含各种指标的字典
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    # 平均绝对百分比误差
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100

    metrics = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'MAPE': mape
    }

    return metrics


def calculate_image_metrics(
    true_images: np.ndarray,
    pred_images: np.ndarray
) -> Dict[str, float]:
    """
    计算图像预测指标
    Calculate image prediction metrics

    Args:
        true_images: 真实图像 (N, H, W)
        pred_images: 预测图像 (N, H, W)

    Returns:
        指标字典
    """
    # MSE
    mse = np.mean((true_images - pred_images) ** 2)

    # PSNR
    max_pixel = true_images.max()
    psnr = 10 * np.log10(max_pixel ** 2 / mse)

    # SSIM (简化版本)
    ssim = calculate_ssim(true_images, pred_images)

    metrics = {
        'MSE': mse,
        'PSNR': psnr,
        'SSIM': ssim
    }

    return metrics


def calculate_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    计算结构相似性指数 (简化版)
    Calculate Structural Similarity Index (simplified)
    """
    # 简化的SSIM计算
    mu1 = np.mean(img1)
    mu2 = np.mean(img2)

    sigma1_sq = np.var(img1)
    sigma2_sq = np.var(img2)
    sigma12 = np.mean((img1 - mu1) * (img2 - mu2))

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
           ((mu1**2 + mu2**2 + C1) * (sigma1_sq + sigma2_sq + C2))

    return ssim


class ModelEvaluator:
    """
    模型评估器
    Comprehensive model evaluator
    """

    def __init__(self, device: str = 'cpu'):
        """
        Args:
            device: 计算设备
        """
        self.device = device
        self.results = {}

    def evaluate_property_predictor(
        self,
        model: torch.nn.Module,
        dataloader: torch.utils.data.DataLoader,
        property_names: List[str]
    ) -> Dict[str, Dict[str, float]]:
        """
        评估力学性能预测模型
        Evaluate mechanical property prediction model

        Args:
            model: PyTorch模型
            dataloader: 数据加载器
            property_names: 性能名称列表

        Returns:
            每个性能的指标字典
        """
        model.eval()
        model.to(self.device)

        all_predictions = {name: [] for name in property_names}
        all_targets = {name: [] for name in property_names}

        with torch.no_grad():
            for images, targets in dataloader:
                images = images.to(self.device)
                targets = targets.to(self.device)

                # 前向传播
                outputs = model(images)

                # 如果是字典输出
                if isinstance(outputs, dict):
                    for i, name in enumerate(property_names):
                        if name in outputs:
                            all_predictions[name].append(
                                outputs[name].cpu().numpy()
                            )
                            all_targets[name].append(
                                targets[:, i].cpu().numpy()
                            )
                else:
                    # 如果是张量输出
                    outputs_np = outputs.cpu().numpy()
                    targets_np = targets.cpu().numpy()

                    for i, name in enumerate(property_names):
                        all_predictions[name].append(outputs_np[:, i])
                        all_targets[name].append(targets_np[:, i])

        # 计算每个性能的指标
        metrics_per_property = {}

        for name in property_names:
            if len(all_predictions[name]) > 0:
                pred = np.concatenate(all_predictions[name])
                true = np.concatenate(all_targets[name])

                metrics = calculate_metrics(true, pred)
                metrics_per_property[name] = metrics

        self.results['property_prediction'] = metrics_per_property

        return metrics_per_property

    def evaluate_lstm_predictor(
        self,
        model: torch.nn.Module,
        dataloader: torch.utils.data.DataLoader
    ) -> Dict[str, float]:
        """
        评估LSTM时序预测模型
        Evaluate LSTM sequence prediction model

        Args:
            model: LSTM模型
            dataloader: 数据加载器

        Returns:
            评估指标
        """
        model.eval()
        model.to(self.device)

        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for input_seq, target_seq in dataloader:
                input_seq = input_seq.to(self.device)
                target_seq = target_seq.to(self.device)

                # 预测
                outputs = model(input_seq, future_steps=target_seq.size(1))

                all_predictions.append(outputs.cpu().numpy())
                all_targets.append(target_seq.cpu().numpy())

        # 合并所有批次
        predictions = np.concatenate(all_predictions, axis=0)
        targets = np.concatenate(all_targets, axis=0)

        # 计算图像指标
        metrics = calculate_image_metrics(targets, predictions)

        self.results['lstm_prediction'] = metrics

        return metrics

    def print_results(self):
        """
        打印评估结果
        Print evaluation results
        """
        print("\n" + "="*60)
        print("Model Evaluation Results")
        print("="*60)

        for task_name, task_results in self.results.items():
            print(f"\n{task_name.upper()}")
            print("-" * 60)

            if isinstance(task_results, dict):
                for property_name, metrics in task_results.items():
                    if isinstance(metrics, dict):
                        print(f"\n  {property_name}:")
                        for metric_name, value in metrics.items():
                            print(f"    {metric_name}: {value:.4f}")
                    else:
                        print(f"  {property_name}: {metrics:.4f}")

        print("\n" + "="*60)

    def save_results(self, save_path: str):
        """
        保存评估结果
        Save evaluation results to file
        """
        import json

        with open(save_path, 'w') as f:
            json.dump(self.results, f, indent=2)

        print(f"Results saved to {save_path}")


def compute_physics_consistency(
    predicted_density: np.ndarray,
    predicted_strength: np.ndarray,
    alpha: float = 0.3,
    G: float = 80000.0,  # MPa
    b: float = 0.25e-9   # m
) -> float:
    """
    计算物理一致性
    Compute physics consistency between predictions

    检查预测的位错密度和强度是否符合Taylor关系

    Args:
        predicted_density: 预测的位错密度
        predicted_strength: 预测的屈服强度
        alpha, G, b: Taylor关系参数

    Returns:
        一致性分数 (0-1)
    """
    # 从密度计算理论强度
    theoretical_strength = alpha * G * b * np.sqrt(predicted_density)

    # 计算相对误差
    relative_error = np.abs(
        (predicted_strength - theoretical_strength) / (theoretical_strength + 1e-8)
    )

    # 一致性分数
    consistency = np.exp(-relative_error.mean())

    return consistency
