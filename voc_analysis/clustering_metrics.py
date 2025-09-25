#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
聚类指标计算工具类

该模块提供静态方法来计算各种聚类评估指标：
- Zipf定律符合度
- 轮廓系数（Silhouette Score）
- Calinski-Harabasz指数
- Davies-Bouldin指数

所有方法都是静态的，可以直接通过类名调用，无需实例化。
"""

import numpy as np
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from scipy import stats
import logging
from typing import Optional

# 设置日志
logger = logging.getLogger(__name__)


class ClusteringMetrics:
    """
    聚类指标计算工具类
    
    包含计算各种聚类评估指标的静态方法。
    """
    
    @staticmethod
    def calculate_zipf_deviation(labels: np.ndarray) -> float:
        """
        计算Zipf定律符合度（|α - 1.0|）
        
        参数:
            labels: 聚类标签数组
            
        返回:
            与理想Zipf定律的偏差值，值越小表示越符合Zipf定律
        """
        try:
            # 计算聚类大小
            unique_labels, counts = np.unique(labels, return_counts=True)
            
            if len(counts) < 2:
                logger.warning("聚类数量少于2个，无法计算Zipf偏差")
                return float('inf')
            
            # 按大小排序（降序）
            counts_sorted = np.sort(counts)[::-1]
            ranks = np.arange(1, len(counts_sorted) + 1)
            
            # 计算对数-对数关系
            log_ranks = np.log(ranks)
            log_counts = np.log(counts_sorted)
            
            # 在对数-对数空间中进行线性回归
            # log(count) = α * log(rank) + β
            # 在Zipf定律中：count ∝ rank^(-α)，所以斜率是 -α
            slope, intercept, r_value, p_value, std_err = stats.linregress(log_ranks, log_counts)
            
            # 提取Zipf指数α
            alpha = -slope
            
            # 计算与理想Zipf定律的偏差（理想值α=1.0）
            zipf_deviation = abs(alpha - 1.0)
            
            return zipf_deviation
            
        except Exception as e:
            logger.error(f"计算Zipf偏差时发生错误: {e}")
            return float('inf')
    
    @staticmethod
    def calculate_silhouette_score(data: np.ndarray, labels: np.ndarray, 
                                 sample_size: Optional[int] = None) -> float:
        """
        计算轮廓系数（Silhouette Score）
        
        参数:
            data: 原始数据矩阵，形状为 (n_samples, n_features)
            labels: 聚类标签数组
            sample_size: 为了加速计算而使用的样本大小，None表示使用全部数据
            
        返回:
            轮廓系数，范围[-1, 1]，值越高表示聚类质量越好
        """
        try:
            # 检查聚类的有效性
            unique_labels = np.unique(labels)
            if len(unique_labels) <= 1 or len(unique_labels) >= len(labels):
                logger.warning("无效聚类：聚类数量为1或等于样本数量")
                return -1.0
            
            # 为了加速计算，可以对数据进行采样
            if sample_size is not None and len(data) > sample_size:
                sample_indices = np.random.choice(len(data), sample_size, replace=False)
                sample_data = data[sample_indices]
                sample_labels = labels[sample_indices]
            else:
                sample_data = data
                sample_labels = labels
            
            # 计算轮廓系数
            silhouette_avg = silhouette_score(sample_data, sample_labels)
            
            return silhouette_avg
            
        except Exception as e:
            logger.error(f"计算轮廓系数时发生错误: {e}")
            return -1.0
    
    @staticmethod
    def calculate_calinski_harabasz_score(data: np.ndarray, labels: np.ndarray,
                                        sample_size: Optional[int] = None) -> float:
        """
        计算Calinski-Harabasz指数（聚类分离度）
        
        参数:
            data: 原始数据矩阵，形状为 (n_samples, n_features)
            labels: 聚类标签数组
            sample_size: 为了加速计算而使用的样本大小，None表示使用全部数据
            
        返回:
            Calinski-Harabasz指数，值越高表示聚类分离度越好
        """
        try:
            # 检查聚类的有效性
            unique_labels = np.unique(labels)
            if len(unique_labels) <= 1:
                logger.warning("无效聚类：聚类数量少于等于1")
                return 0.0
            
            # 为了加速计算，可以对数据进行采样
            if sample_size is not None and len(data) > sample_size:
                sample_indices = np.random.choice(len(data), sample_size, replace=False)
                sample_data = data[sample_indices]
                sample_labels = labels[sample_indices]
            else:
                sample_data = data
                sample_labels = labels
            
            # 计算Calinski-Harabasz指数
            ch_score = calinski_harabasz_score(sample_data, sample_labels)
            
            return ch_score
            
        except Exception as e:
            logger.error(f"计算Calinski-Harabasz指数时发生错误: {e}")
            return 0.0
    
    @staticmethod
    def calculate_davies_bouldin_score(data: np.ndarray, labels: np.ndarray,
                                     sample_size: Optional[int] = None) -> float:
        """
        计算Davies-Bouldin指数（聚类紧凑度）
        
        参数:
            data: 原始数据矩阵，形状为 (n_samples, n_features)
            labels: 聚类标签数组
            sample_size: 为了加速计算而使用的样本大小，None表示使用全部数据
            
        返回:
            Davies-Bouldin指数，值越低表示聚类紧凑度越好
        """
        try:
            # 检查聚类的有效性
            unique_labels = np.unique(labels)
            if len(unique_labels) <= 1:
                logger.warning("无效聚类：聚类数量少于等于1")
                return float('inf')
            
            # 为了加速计算，可以对数据进行采样
            if sample_size is not None and len(data) > sample_size:
                sample_indices = np.random.choice(len(data), sample_size, replace=False)
                sample_data = data[sample_indices]
                sample_labels = labels[sample_indices]
            else:
                sample_data = data
                sample_labels = labels
            
            # 计算Davies-Bouldin指数
            db_score = davies_bouldin_score(sample_data, sample_labels)
            
            return db_score
            
        except Exception as e:
            logger.error(f"计算Davies-Bouldin指数时发生错误: {e}")
            return float('inf')
    
    @staticmethod
    def calculate_all_metrics(data: np.ndarray, labels: np.ndarray,
                            sample_size: Optional[int] = 10000) -> dict:
        """
        计算所有四个聚类指标
        
        参数:
            data: 原始数据矩阵，形状为 (n_samples, n_features)
            labels: 聚类标签数组
            sample_size: 为了加速计算而使用的样本大小，None表示使用全部数据
            
        返回:
            包含所有指标的字典
        """
        try:
            # 计算所有四个指标
            metrics = {
                'zipf_deviation': ClusteringMetrics.calculate_zipf_deviation(labels),
                'silhouette_score': ClusteringMetrics.calculate_silhouette_score(
                    data, labels, sample_size),
                'calinski_harabasz_score': ClusteringMetrics.calculate_calinski_harabasz_score(
                    data, labels, sample_size),
                'davies_bouldin_score': ClusteringMetrics.calculate_davies_bouldin_score(
                    data, labels, sample_size)
            }
            
            return metrics
            
        except Exception as e:
            logger.error(f"计算所有指标时发生错误: {e}")
            return {
                'zipf_deviation': float('inf'),
                'silhouette_score': -1.0,
                'calinski_harabasz_score': 0.0,
                'davies_bouldin_score': float('inf')
            }
    
    @staticmethod
    def validate_inputs(data: np.ndarray, labels: np.ndarray) -> bool:
        """
        验证输入数据的有效性
        
        参数:
            data: 原始数据矩阵
            labels: 聚类标签数组
            
        返回:
            True如果输入有效，否则False
        """
        try:
            # 检查数据类型
            if not isinstance(data, np.ndarray) or not isinstance(labels, np.ndarray):
                logger.error("数据和标签必须是numpy数组")
                return False
            
            # 检查数据维度
            if data.ndim != 2:
                logger.error("数据必须是二维数组 (n_samples, n_features)")
                return False
            
            if labels.ndim != 1:
                logger.error("标签必须是一维数组")
                return False
            
            # 检查数据长度
            if len(data) != len(labels):
                logger.error("数据和标签的长度必须相同")
                return False
            
            # 检查数据是否为空
            if len(data) == 0:
                logger.error("数据不能为空")
                return False
            
            # 检查是否包含NaN或无穷大的值
            if np.any(np.isnan(data)) or np.any(np.isinf(data)):
                logger.error("数据包含NaN或无穷大的值")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"验证输入时发生错误: {e}")
            return False
    
    @staticmethod
    def get_metric_info() -> dict:
        """
        获取各指标的基本信息
        
        返回:
            包含各指标信息的字典
        """
        return {
            'zipf_deviation': {
                'name': 'Zipf定律符合度',
                'description': '衡量聚类大小分布是否符合Zipf定律',
                'better': 'lower',  # 值越低越好
                'range': '[0, +∞)',
                'ideal_value': 0.0
            },
            'silhouette_score': {
                'name': '轮廓系数',
                'description': '衡量样本与其所属聚类的相似程度',
                'better': 'higher',  # 值越高越好
                'range': '[-1, 1]',
                'ideal_value': 1.0
            },
            'calinski_harabasz_score': {
                'name': 'Calinski-Harabasz指数',
                'description': '衡量聚类间的分离度（类间散布与类内散布的比值）',
                'better': 'higher',  # 值越高越好
                'range': '[0, +∞)',
                'ideal_value': '无上限，越高越好'
            },
            'davies_bouldin_score': {
                'name': 'Davies-Bouldin指数',
                'description': '衡量聚类的紧凑度（平均聚类内散布与聚类间距离的比值）',
                'better': 'lower',  # 值越低越好
                'range': '[0, +∞)',
                'ideal_value': 0.0
            }
        }


def main():
    """
    演示如何使用聚类指标计算工具
    """
    # 设置随机种子
    np.random.seed(42)
    
    # 生成示例数据
    n_samples = 1000
    n_features = 10
    n_clusters = 5
    
    # 创建示例数据和标签
    data = np.random.randn(n_samples, n_features)
    labels = np.random.randint(0, n_clusters, n_samples)
    
    print("聚类指标计算演示")
    print("=" * 50)
    
    # 验证输入
    if not ClusteringMetrics.validate_inputs(data, labels):
        print("输入数据无效")
        return
    
    print(f"数据形状: {data.shape}")
    print(f"聚类数量: {len(np.unique(labels))}")
    print(f"样本数量: {len(data)}")
    print()
    
    # 计算各个指标
    print("计算各个指标...")
    
    # 单独计算每个指标
    zipf_dev = ClusteringMetrics.calculate_zipf_deviation(labels)
    sil_score = ClusteringMetrics.calculate_silhouette_score(data, labels)
    ch_score = ClusteringMetrics.calculate_calinski_harabasz_score(data, labels)
    db_score = ClusteringMetrics.calculate_davies_bouldin_score(data, labels)
    
    print("\n单独计算结果:")
    print(f"Zipf定律偏差: {zipf_dev:.4f}")
    print(f"轮廓系数: {sil_score:.4f}")
    print(f"Calinski-Harabasz指数: {ch_score:.4f}")
    print(f"Davies-Bouldin指数: {db_score:.4f}")
    
    # 一次性计算所有指标
    all_metrics = ClusteringMetrics.calculate_all_metrics(data, labels)
    
    print("\n一次性计算结果:")
    for metric_name, value in all_metrics.items():
        print(f"{metric_name}: {value:.4f}")
    
    # 显示指标信息
    print("\n指标信息:")
    metric_info = ClusteringMetrics.get_metric_info()
    for metric_key, info in metric_info.items():
        print(f"\n{info['name']}:")
        print(f"  描述: {info['description']}")
        print(f"  优化方向: {info['better']}")
        print(f"  取值范围: {info['range']}")
        print(f"  理想值: {info['ideal_value']}")


if __name__ == "__main__":
    main()