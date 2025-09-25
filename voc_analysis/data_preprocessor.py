#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
数据预处理器模块

该模块提供聚类分析前的数据预处理功能，包括：
- 数据加载和重塑
- 数据采样
- 数据合并
- 内存优化
- 模型加载和预测

从vocabulary目录的多个文件中提取并整理的数据预处理逻辑。
"""

import os
import glob
import numpy as np
import pickle
import logging
import gc
from tqdm import tqdm
from typing import Tuple, List, Dict, Optional, Union
import warnings

# 设置日志
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    数据预处理器类
    
    负责在聚类分析之前对数据进行预处理，包括加载、采样、合并等操作。
    """
    
    def __init__(self, 
                 sample_size_per_dataset: int = 5000,
                 max_total_samples: int = 100000,
                 random_seed: int = 42):
        """
        初始化数据预处理器
        
        参数:
            sample_size_per_dataset: 每个数据集的采样数量
            max_total_samples: 合并后数据的最大样本数（超过则会二次采样）
            random_seed: 随机种子，用于确保结果可重现
        """
        self.sample_size_per_dataset = sample_size_per_dataset
        self.max_total_samples = max_total_samples
        self.random_seed = random_seed
        
        # 设置随机种子
        np.random.seed(random_seed)
        
        logger.info(f"数据预处理器初始化完成")
        logger.info(f"  每个数据集采样数量: {sample_size_per_dataset}")
        logger.info(f"  最大总样本数: {max_total_samples}")
        logger.info(f"  随机种子: {random_seed}")
    
    def load_and_reshape_data(self, file_path: str) -> np.ndarray:
        """
        加载单个数据文件并重塑为2D格式
        
        参数:
            file_path: 数据文件路径（.npy格式）
            
        返回:
            重塑后的2D数据数组，形状为 (n_samples, n_features)
        """
        try:
            # 加载数据
            data = np.load(file_path)
            original_shape = data.shape
            
            logger.debug(f"加载数据文件: {os.path.basename(file_path)}")
            logger.debug(f"  原始形状: {original_shape}")
            
            # 重塑为2D格式用于聚类
            # data.reshape(data.shape[0], -1) 将数据重塑为 (样本数, 特征数) 格式
            data_2d = data.reshape(data.shape[0], -1)
            
            logger.debug(f"  重塑后形状: {data_2d.shape}")
            
            return data_2d
            
        except Exception as e:
            logger.error(f"加载文件 {file_path} 时发生错误: {e}")
            raise
    
    def sample_data(self, data: np.ndarray, sample_size: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        对数据进行随机采样
        
        参数:
            data: 输入数据，形状为 (n_samples, n_features)
            sample_size: 目标采样数量
            
        返回:
            采样后的数据和对应的索引
        """
        try:
            n_total_samples = data.shape[0]
            
            # 确保采样数量不超过总样本数
            n_samples = min(sample_size, n_total_samples)
            
            if n_samples < sample_size:
                logger.warning(f"数据样本数 ({n_total_samples}) 少于目标采样数 ({sample_size})")
            
            # 随机选择采样索引
            indices = np.random.choice(n_total_samples, n_samples, replace=False)
            sampled_data = data[indices]
            
            logger.debug(f"采样完成: {n_total_samples} -> {n_samples} 样本")
            
            return sampled_data, indices
            
        except Exception as e:
            logger.error(f"数据采样时发生错误: {e}")
            raise
    
    def process_single_dataset(self, file_path: str) -> Tuple[np.ndarray, str]:
        """
        处理单个数据集文件
        
        参数:
            file_path: 数据集文件路径
            
        返回:
            处理后的数据和数据集名称
        """
        try:
            # 步骤1: 加载并重塑数据
            data_2d = self.load_and_reshape_data(file_path)
            
            # 步骤2: 对数据进行采样
            sampled_data, _ = self.sample_data(data_2d, self.sample_size_per_dataset)
            
            # 获取数据集名称
            dataset_name = os.path.basename(file_path)
            
            logger.info(f"处理数据集 {dataset_name}: {data_2d.shape} -> {sampled_data.shape}")
            
            # 清理内存
            del data_2d
            gc.collect()
            
            return sampled_data, dataset_name
            
        except Exception as e:
            logger.error(f"处理数据集 {file_path} 时发生错误: {e}")
            raise
    
    def load_datasets_from_directory(self, dataset_dir: str) -> Tuple[np.ndarray, List[str]]:
        """
        从目录中加载多个数据集并合并
        
        参数:
            dataset_dir: 包含.npy文件的数据集目录
            
        返回:
            合并后的数据和数据集名称列表
        """
        try:
            # 检查目录是否存在
            if not os.path.exists(dataset_dir):
                raise FileNotFoundError(f"数据集目录 {dataset_dir} 不存在")
            
            # 获取所有.npy文件并排序
            files = glob.glob(os.path.join(dataset_dir, "*.npy"))
            files.sort()
            
            if not files:
                raise ValueError(f"在目录 {dataset_dir} 中未找到.npy文件")
            
            logger.info(f"在 {dataset_dir} 中找到 {len(files)} 个数据集文件")
            
            # 存储所有采样数据
            combined_data = []
            dataset_names = []
            total_samples = 0
            
            # 处理每个数据文件
            for file_path in tqdm(files, desc="处理数据集"):
                try:
                    sampled_data, dataset_name = self.process_single_dataset(file_path)
                    
                    combined_data.append(sampled_data)
                    dataset_names.extend([dataset_name] * len(sampled_data))
                    total_samples += len(sampled_data)
                    
                except Exception as e:
                    logger.error(f"跳过文件 {file_path}: {e}")
                    continue
            
            if not combined_data:
                raise ValueError(f"未能从 {dataset_dir} 加载任何数据")
            
            # 合并所有数据
            combined_data = np.vstack(combined_data)
            
            logger.info(f"数据合并完成")
            logger.info(f"  合并后形状: {combined_data.shape}")
            logger.info(f"  总样本数: {total_samples}")
            logger.info(f"  数据集数量: {len(files)}")
            
            return combined_data, dataset_names
            
        except Exception as e:
            logger.error(f"从目录加载数据集时发生错误: {e}")
            raise
    
    def apply_memory_optimization(self, data: np.ndarray) -> np.ndarray:
        """
        应用内存优化策略
        
        如果数据样本数超过设定的最大值，则进行二次采样以控制内存使用
        
        参数:
            data: 输入数据
            
        返回:
            优化后的数据
        """
        try:
            original_samples = data.shape[0]
            
            if original_samples > self.max_total_samples:
                logger.info(f"数据集较大 ({original_samples:,} 样本)，进行内存优化采样...")
                
                # 进行二次采样
                optimized_data, _ = self.sample_data(data, self.max_total_samples)
                
                logger.info(f"内存优化完成: {original_samples:,} -> {optimized_data.shape[0]:,} 样本")
                
                # 清理原数据
                del data
                gc.collect()
                
                return optimized_data
            else:
                logger.info(f"数据集大小合适 ({original_samples:,} 样本)，无需内存优化")
                return data
                
        except Exception as e:
            logger.error(f"内存优化时发生错误: {e}")
            raise
    
    def load_patch_datasets(self, patch_size: int, 
                          base_dirs: Optional[List[str]] = None) -> Tuple[np.ndarray, List[str]]:
        """
        加载指定patch大小的数据集
        
        参数:
            patch_size: patch大小（如16, 32, 64, 128, 256）
            base_dirs: 搜索数据集的基础目录列表，None则使用默认路径
            
        返回:
            处理后的数据和数据集名称列表
        """
        try:
            # 默认搜索路径
            if base_dirs is None:
                base_dirs = ["../", "./"]
            
            dataset_dir = None
            
            # 在多个路径中搜索数据集目录
            for base_dir in base_dirs:
                potential_dir = os.path.join(base_dir, f"patched_datasets_{patch_size}")
                if os.path.exists(potential_dir):
                    dataset_dir = potential_dir
                    break
            
            if dataset_dir is None:
                raise FileNotFoundError(f"未找到patch大小为 {patch_size} 的数据集目录")
            
            logger.info(f"开始处理patch大小为 {patch_size} 的数据集")
            logger.info(f"数据集目录: {dataset_dir}")
            
            # 加载并合并数据集
            combined_data, dataset_names = self.load_datasets_from_directory(dataset_dir)
            
            # 应用内存优化
            optimized_data = self.apply_memory_optimization(combined_data)
            
            return optimized_data, dataset_names
            
        except Exception as e:
            logger.error(f"加载patch数据集时发生错误: {e}")
            raise
    
    def load_kmeans_models(self, patch_size: int, 
                          base_dirs: Optional[List[str]] = None) -> Dict[int, object]:
        """
        加载指定patch大小的K-means模型
        
        参数:
            patch_size: patch大小
            base_dirs: 搜索模型的基础目录列表，None则使用默认路径
            
        返回:
            K值到模型对象的字典映射
        """
        try:
            # 默认搜索路径
            if base_dirs is None:
                base_dirs = ["../", "./"]
            
            models_dir = None
            
            # 在多个路径中搜索模型目录
            for base_dir in base_dirs:
                potential_dir = os.path.join(base_dir, f"kmeans_models_{patch_size}")
                if os.path.exists(potential_dir):
                    models_dir = potential_dir
                    break
            
            if models_dir is None:
                raise FileNotFoundError(f"未找到patch大小为 {patch_size} 的模型目录")
            
            # 获取所有模型文件
            model_files = glob.glob(os.path.join(models_dir, "kmeans_k*.pkl"))
            
            if not model_files:
                raise ValueError(f"在目录 {models_dir} 中未找到模型文件")
            
            logger.info(f"从 {models_dir} 加载K-means模型...")
            
            models = {}
            
            for model_file in tqdm(model_files, desc="加载模型"):
                try:
                    # 从文件名中提取K值
                    filename = os.path.basename(model_file)
                    k_value = int(filename.split('_k')[1].split('.')[0])
                    
                    # 加载模型
                    with open(model_file, 'rb') as f:
                        model = pickle.load(f)
                    
                    models[k_value] = model
                    
                except Exception as e:
                    logger.error(f"加载模型文件 {model_file} 时发生错误: {e}")
                    continue
            
            logger.info(f"成功加载 {len(models)} 个模型")
            logger.info(f"K值范围: {sorted(models.keys())}")
            
            return models
            
        except Exception as e:
            logger.error(f"加载K-means模型时发生错误: {e}")
            raise
    
    def predict_with_models(self, data: np.ndarray, 
                           models: Dict[int, object]) -> Dict[int, np.ndarray]:
        """
        使用多个K-means模型对数据进行预测
        
        参数:
            data: 输入数据
            models: K值到模型对象的字典
            
        返回:
            K值到预测标签的字典
        """
        try:
            predictions = {}
            
            logger.info(f"使用 {len(models)} 个模型进行预测...")
            
            for k_value in tqdm(sorted(models.keys()), desc="模型预测"):
                try:
                    model = models[k_value]
                    labels = model.predict(data)
                    predictions[k_value] = labels
                    
                except Exception as e:
                    logger.error(f"使用K={k_value}的模型预测时发生错误: {e}")
                    continue
            
            logger.info(f"预测完成，成功预测 {len(predictions)} 个K值")
            
            return predictions
            
        except Exception as e:
            logger.error(f"模型预测时发生错误: {e}")
            raise
    
    
    def get_processing_summary(self) -> Dict[str, Union[int, float, str]]:
        """
        获取预处理器的配置摘要
        
        返回:
            包含配置信息的字典
        """
        return {
            'sample_size_per_dataset': self.sample_size_per_dataset,
            'max_total_samples': self.max_total_samples,
            'random_seed': self.random_seed,
            'version': '1.0.0',
            'description': '从vocabulary目录提取的数据预处理逻辑（已删除第三次采样）'
        }


def main():
    """
    演示数据预处理器的使用方法
    """
    # 设置日志级别
    logging.basicConfig(level=logging.INFO)
    
    # 初始化预处理器
    preprocessor = DataPreprocessor(
        sample_size_per_dataset=3000,
        max_total_samples=50000,
        random_seed=42
    )
    
    print("数据预处理器演示")
    print("=" * 50)
    
    # 显示配置摘要
    summary = preprocessor.get_processing_summary()
    print("配置摘要:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print()
    
    try:
        # 演示patch数据集加载
        patch_size = 16
        print(f"尝试加载patch大小为 {patch_size} 的数据集...")
        
        # 注意：这里只是演示，实际运行需要相应的数据文件
        # data, dataset_names = preprocessor.load_patch_datasets(patch_size)
        # print(f"数据形状: {data.shape}")
        # print(f"数据集数量: {len(set(dataset_names))}")
        
        print("演示完成！（需要实际数据文件才能完整运行）")
        
    except Exception as e:
        print(f"演示过程中发生错误（这是正常的，因为没有实际数据文件）: {e}")


if __name__ == "__main__":
    main()