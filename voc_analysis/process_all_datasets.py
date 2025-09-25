#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
K-means聚类模型训练脚本

这个脚本的主要功能是对不同窗口大小的时间序列数据进行K-means聚类分析，
为每种窗口大小的数据集训练多个聚类模型（不同K值），并将模型保存供后续使用。

核心功能：
- 从多个数据集中采样数据以平衡数据分布
- 对不同窗口大小的数据分别进行处理
- 训练多个K值的K-means聚类模型
- 内存优化处理大数据集
- 模型序列化保存供后续使用

处理流程：
1. 遍历指定的窗口大小数据集文件夹
2. 从每个数据集中随机采样指定数量的数据
3. 合并所有采样数据形成训练集
4. 对一系列K值训练K-means模型
5. 保存训练好的模型到磁盘
"""

import numpy as np  # 数值计算库
import os  # 操作系统接口
import glob  # 文件路径匹配
from sklearn.cluster import KMeans  # 机器学习库中的K-means算法
import pickle  # Python对象序列化
from tqdm import tqdm  # 进度条显示
import random  # 随机数生成
import gc  # 垃圾回收

# 设置随机种子以确保结果可重现
np.random.seed(42)
random.seed(42)


def process_dataset_folder(dataset_dir, max_samples_per_dataset=3000):
    """
    处理单个数据集文件夹，从每个数据集中采样数据并进行K-means聚类
    
    这个函数会：
    1. 读取指定文件夹中的所有.npy数据文件
    2. 从每个文件中随机采样指定数量的数据点
    3. 合并所有采样的数据形成训练集
    4. 对一系列K值训练K-means模型
    5. 保存训练好的模型到磁盘
    
    参数:
    dataset_dir: 数据集文件夹路径，例如 "patched_datasets_16"
    max_samples_per_dataset: 每个数据集最大采样数量，默认为3000
    """
    # 从文件夹名提取patch大小（窗口大小）
    # 例如从 "patched_datasets_16" 中提取数字 16
    patch_size = int(dataset_dir.split('_')[-1])
    
    # 创建保存聚类器的目录，命名规则为 "kmeans_models_{patch_size}"
    output_dir = f"../kmeans_models_{patch_size}"
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取所有数据集并随机选择数据
    print(f"Loading datasets from {dataset_dir} and sampling data...")
    # 存储所有采样数据的列表
    combined_data = []
    
    # 获取文件夹中所有.npy文件并按名称排序
    files = glob.glob(os.path.join(dataset_dir, "*.npy"))
    files.sort()
    
    # 统计总样本数
    total_samples = 0
    
    # 遍历所有数据文件
    for file in tqdm(files):
        try:
            # 加载.npy格式的数据文件
            data = np.load(file)
            
            # 确保数据是二维的 (样本数, 特征数)
            # 通过reshape将数据展平为二维数组，-1表示自动计算该维度大小
            data = data.reshape(data.shape[0], -1)
            
            # 随机选择数据（如果数据集少于指定数量，则选择所有数据）
            # 确保不超出数据集实际大小
            n_samples = min(max_samples_per_dataset, data.shape[0])
            # 随机选择索引
            indices = np.random.choice(data.shape[0], n_samples, replace=False)
            # 根据索引获取采样数据
            sampled_data = data[indices]
            
            # 添加到合并的数据集中
            combined_data.append(sampled_data)
            total_samples += n_samples
            
            print(f"  {os.path.basename(file)}: {data.shape[0]} samples -> {n_samples} sampled")
            
            # 释放内存，删除不再使用的变量
            del data, sampled_data
            # 显式调用垃圾回收
            gc.collect()
        except Exception as e:
            # 处理文件加载过程中的异常
            print(f"  Error processing {file}: {e}")
    
    # 合并所有数据
    if combined_data:
        # 垂直堆叠所有采样数据，形成一个大的训练数据集
        combined_data = np.vstack(combined_data)
        print(f"\nCombined dataset shape: {combined_data.shape}")
        
        # 内存优化：如果数据太大，进行降维处理
        # 当样本数超过10万时，进一步随机采样以控制内存使用
        if combined_data.shape[0] > 100000:  # 如果样本数超过10万
            print("Dataset is large, performing random sampling to reduce memory usage...")
            # 随机选择最多10万个样本
            sample_indices = np.random.choice(combined_data.shape[0], 100000, replace=False)
            combined_data = combined_data[sample_indices]
            print(f"Reduced dataset shape: {combined_data.shape}")
        
        # 对不同的K值进行K-means聚类
        # K值从16开始，以16为步长递增，最大为512（固定范围）
        k_values = list(range(16, 513, 16))  # K值固定范围：16, 32, 48, ..., 512
        print(f"\nPerforming K-means clustering for K values: {k_values}")
        
        # 遍历所有K值进行聚类训练
        for k in tqdm(k_values, desc=f"Training K-means models for {dataset_dir}"):
            try:
                # 检查K值是否合理（不能超过样本数）
                if k > combined_data.shape[0]:
                    print(f"  Skipping K={k} as it's greater than the number of samples ({combined_data.shape[0]})")
                    continue
                    
                # 创建K-means模型
                # n_clusters: 聚类数量
                # random_state: 随机种子，确保结果可重现
                # n_init: 运行算法的次数，返回最佳结果
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                
                # 训练模型
                kmeans.fit(combined_data)
                
                # 保存模型到磁盘
                model_filename = os.path.join(output_dir, f"kmeans_k{k}.pkl")
                with open(model_filename, 'wb') as f:
                    # 使用pickle序列化保存模型
                    pickle.dump(kmeans, f)
                
                print(f"  Saved K-means model with K={k} to {model_filename}")
                
                # 释放内存
                del kmeans
                # 显式调用垃圾回收
                gc.collect()
            except Exception as e:
                # 处理模型训练过程中的异常
                print(f"  Error creating K-means model with K={k}: {e}")
        
        # 释放内存
        del combined_data
        gc.collect()
        
        print(f"\nAll K-means models for {dataset_dir} have been trained and saved.")
    else:
        # 如果没有加载到任何数据
        print(f"No data loaded from {dataset_dir}")


def main():
    """
    主函数，程序入口点
    
    定义需要处理的数据集文件夹列表，并依次处理每个文件夹中的数据。
    """
    # 定义所有需要处理的数据集文件夹
    # 这些文件夹应该包含之前处理好的.npy格式数据文件
    dataset_dirs = [
        "../patched_datasets_16",   # 窗口大小为16的数据集
        "../patched_datasets_32",   # 窗口大小为32的数据集
        "../patched_datasets_64",   # 窗口大小为64的数据集
        "../patched_datasets_128",  # 窗口大小为128的数据集
        "../patched_datasets_256"   # 窗口大小为256的数据集
    ]
    
    # 处理每个数据集文件夹
    for dataset_dir in dataset_dirs:
        # 检查文件夹是否存在
        if os.path.exists(dataset_dir):
            print(f"\n{'='*50}")
            print(f"Processing {dataset_dir}")
            print(f"{'='*50}")
            # 调用处理函数
            process_dataset_folder(dataset_dir)
        else:
            # 如果文件夹不存在，跳过并提示
            print(f"Directory {dataset_dir} not found, skipping...")


# 程序入口点
if __name__ == "__main__":
    main()