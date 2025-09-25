#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
基于现有聚类结果生成聚类模式分析图

直接使用现有的clustering_results.pkl文件生成聚类模式可视化，
避免重新运行采样分析
"""

import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os
from tqdm import tqdm
import gc
import pandas as pd

def load_existing_clustering_results(results_path="clustering_results.pkl"):
    """
    加载现有的聚类结果

    参数:
        results_path: 聚类结果文件路径

    返回:
        cluster_labels: 聚类标签
        dataset_info: 数据集信息
        total_samples: 总样本数
    """
    print(f"加载现有聚类结果: {results_path}")

    if not os.path.exists(results_path):
        raise FileNotFoundError(f"聚类结果文件不存在: {results_path}")

    with open(results_path, 'rb') as f:
        results = pickle.load(f)

    analysis_results = results['analysis_results']
    dataset_info = results['dataset_info']

    # 从分析结果中提取聚类标签
    # 由于聚类标签没有被直接保存，我们需要重新计算
    print("聚类结果加载成功")
    print(f"  总样本数: {analysis_results['total_samples']:,}")
    print(f"  数据集数量: {len(dataset_info)}")
    print(f"  使用的聚类数: {analysis_results['n_clusters_used']}")

    return analysis_results, dataset_info

def load_data_for_cluster_analysis(data_dir="../patched_datasets_32_reshaped", max_samples_per_dataset=50000):
    """
    加载数据用于聚类分析

    参数:
        data_dir: 数据目录
        max_samples_per_dataset: 每个数据集最多采样的样本数

    返回:
        combined_data: 汇聚的数据
        dataset_mapping: 数据集映射信息
    """
    print(f"从 {data_dir} 加载数据...")

    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"数据目录不存在: {data_dir}")

    # 获取所有.npy文件
    npy_files = [f for f in os.listdir(data_dir) if f.endswith('.npy')]
    npy_files.sort()

    print(f"找到 {len(npy_files)} 个数据集文件")

    all_data = []
    dataset_mapping = []
    total_samples = 0
    np.random.seed(42)  # 固定随机种子确保可重现

    for file_path in tqdm(npy_files, desc="加载数据"):
        try:
            data = np.load(os.path.join(data_dir, file_path))
            original_samples = data.shape[0]

            # 如果数据集太大，进行采样
            if original_samples > max_samples_per_dataset:
                indices = np.random.choice(original_samples, max_samples_per_dataset, replace=False)
                data = data[indices]
                samples = len(data)
            else:
                samples = original_samples

            # 重塑数据为 (samples, 32) 格式
            if data.ndim == 3:  # (samples, 32, 1)
                data = data.reshape(samples, -1)
            elif data.ndim == 2 and data.shape[1] == 32:  # 已经是正确格式
                pass
            else:
                print(f"  跳过 {file_path}: 不支持的形状 {data.shape}")
                continue

            all_data.append(data)

            dataset_mapping.append({
                'filename': file_path,
                'dataset_name': file_path.replace('.npy', ''),
                'original_samples': original_samples,
                'samples': samples,
                'start_index': total_samples,
                'end_index': total_samples + samples - 1
            })

            total_samples += samples

        except Exception as e:
            print(f"加载 {file_path} 失败: {e}")
            continue

    if not all_data:
        raise ValueError("没有成功加载任何数据")

    # 汇聚所有数据
    combined_data = np.concatenate(all_data, axis=0)

    print(f"数据汇聚完成:")
    print(f"  总样本数: {combined_data.shape[0]:,}")
    print(f"  特征维度: {combined_data.shape[1]}")
    print(f"  数据大小: {combined_data.nbytes / (1024**3):.2f} GB")

    return combined_data, dataset_mapping

def perform_clustering_and_analysis(data, n_clusters=32):
    """
    执行聚类分析和统计计算

    参数:
        data: 输入数据
        n_clusters: 聚类数量

    返回:
        cluster_stats: 聚类统计信息
        cluster_labels: 聚类标签
    """
    print("执行聚类分析...")

    # 加载K-means模型
    model_path = "../kmeans_models_32/kmeans_k32.pkl"
    with open(model_path, 'rb') as f:
        kmeans_model = pickle.load(f)

    print(f"加载K-means模型: {kmeans_model.n_clusters} 个聚类中心")

    # 批处理进行聚类预测
    batch_size = 50000
    n_samples = data.shape[0]
    cluster_labels = np.zeros(n_samples, dtype=int)

    n_batches = (n_samples + batch_size - 1) // batch_size
    print(f"分 {n_batches} 批处理，每批 {batch_size} 个样本")

    for i in tqdm(range(n_batches), desc="聚类预测"):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, n_samples)
        batch_data = data[start_idx:end_idx]
        batch_labels = kmeans_model.predict(batch_data)
        cluster_labels[start_idx:end_idx] = batch_labels

    print(f"聚类预测完成")
    print(f"  聚类标签范围: {cluster_labels.min()} - {cluster_labels.max()}")

    # 计算聚类统计信息
    print("计算聚类统计信息...")
    cluster_stats = {}

    for cluster_id in tqdm(range(n_clusters), desc="计算聚类统计"):
        cluster_mask = cluster_labels == cluster_id
        cluster_samples = data[cluster_mask]

        if len(cluster_samples) > 0:
            mean_curve = np.mean(cluster_samples, axis=0)
            std_curve = np.std(cluster_samples, axis=0)

            cluster_stats[cluster_id] = {
                'count': len(cluster_samples),
                'mean': mean_curve,
                'std': std_curve,
                'upper': mean_curve + std_curve,
                'lower': mean_curve - std_curve
            }
        else:
            cluster_stats[cluster_id] = {
                'count': 0,
                'mean': np.zeros(32),
                'std': np.zeros(32),
                'upper': np.zeros(32),
                'lower': np.zeros(32)
            }

    return cluster_stats, cluster_labels

def create_cluster_pattern_visualization(cluster_stats, save_path="cluster_pattern_analysis_sampled.png"):
    """
    创建聚类模式可视化图（8x4布局）

    参数:
        cluster_stats: 聚类统计信息
        save_path: 保存路径
    """
    print("创建聚类模式可视化...")

    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # 过滤掉空聚类
    non_empty_clusters = {k: v for k, v in cluster_stats.items() if v['count'] > 0}
    n_clusters = len(non_empty_clusters)

    print(f"非空聚类数: {n_clusters}")

    # 计算8x4子图布局
    cols = 8
    rows = 4
    total_subplots = rows * cols

    fig, axes = plt.subplots(rows, cols, figsize=(24, 12))

    # 颜色映射
    colors = plt.cm.tab20(np.linspace(0, 1, 20))

    # 计算总样本数用于百分比计算
    total_samples = sum(stats['count'] for stats in cluster_stats.values() if stats['count'] > 0)

    # 按聚类ID排序
    sorted_clusters = sorted(non_empty_clusters.items(), key=lambda x: x[0])

    for i in range(total_subplots):
        row = i // cols
        col = i % cols
        ax = axes[row, col]

        if i < len(sorted_clusters):
            cluster_id, stats = sorted_clusters[i]

            # 时间步长
            time_steps = np.arange(len(stats['mean']))

            # 绘制均值曲线
            color = colors[cluster_id % len(colors)]
            ax.plot(time_steps, stats['mean'], color=color, linewidth=2.5, label='Mean')

            # 绘制置信区间 (均值 ± 标准差)
            ax.fill_between(time_steps, stats['lower'], stats['upper'],
                           color=color, alpha=0.3, label='±1 Std')

            # 计算频率百分比
            frequency_pct = (stats['count'] / total_samples) * 100
            rank = cluster_id + 1  # 按聚类ID排序

            # 设置标题和标签
            ax.set_title(f'Cluster {cluster_id}\n({stats["count"]} samples, {frequency_pct:.1f}%)\nRank: {rank}',
                       fontsize=11, fontweight='bold')
            ax.set_xlabel('Time Steps', fontsize=9)
            ax.set_ylabel('Value', fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

            # 设置y轴范围
            if i == 0:  # 第一个子图，计算全局范围
                all_means = np.array([stats['mean'] for _, stats in sorted_clusters])
                all_stds = np.array([stats['std'] for _, stats in sorted_clusters])
                global_min = np.min(all_means - all_stds)
                global_max = np.max(all_means + all_stds)
                y_padding = (global_max - global_min) * 0.1
                ax.set_ylim(global_min - y_padding, global_max + y_padding)
            else:
                ax.set_ylim(global_min - y_padding, global_max + y_padding)

        else:
            # 隐藏空的子图
            ax.set_visible(False)

    # 添加总标题
    fig.suptitle('Cluster Pattern Analysis (Sampled Data - 50k per dataset)',
                fontsize=18, fontweight='bold', y=0.98)

    plt.tight_layout()

    if save_path:
        # 保存PNG版本
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"PNG可视化保存到: {save_path}")

        # 保存PDF版本
        pdf_path = str(save_path).replace('.png', '.pdf')
        plt.savefig(pdf_path, bbox_inches='tight', format='pdf')
        print(f"PDF可视化保存到: {pdf_path}")

        # 保存统计信息
        stats_path = str(save_path).replace('.png', '_stats.pkl')
        with open(stats_path, 'wb') as f:
            pickle.dump(cluster_stats, f)
        print(f"统计信息保存到: {stats_path}")

    plt.show()
    return fig

def main():
    """主函数"""
    print("=== 基于采样数据的聚类模式分析（简化版本） ===")

    try:
        # 1. 加载数据
        print("\n步骤1: 加载数据")
        combined_data, dataset_mapping = load_data_for_cluster_analysis()

        # 2. 执行聚类分析
        print("\n步骤2: 执行聚类分析")
        cluster_stats, cluster_labels = perform_clustering_and_analysis(combined_data)

        # 3. 创建聚类模式可视化
        print("\n步骤3: 创建聚类模式可视化")
        create_cluster_pattern_visualization(cluster_stats, "cluster_pattern_analysis_sampled.png")

        # 清理内存
        del combined_data
        gc.collect()

        print("\n=== 分析完成 ===")
        print("输出文件:")
        print("  - cluster_pattern_analysis_sampled.png")
        print("  - cluster_pattern_analysis_sampled.pdf")
        print("  - cluster_pattern_analysis_sampled_stats.pkl")

    except Exception as e:
        print(f"分析过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()