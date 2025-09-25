#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
基于采样数据的聚类模式分析

使用aggregate_and_cluster.py生成的采样数据进行聚类模式分析，
生成类似于grammar/cluster_pattern_analysis.pdf的可视化结果
"""

import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os
from tqdm import tqdm
import gc

def load_sampled_clustering_results(results_path="case_study/clustering_results_sampled.pkl"):
    """
    加载采样聚类结果

    参数:
        results_path: 聚类结果文件路径

    返回:
        cluster_labels: 聚类标签
        dataset_info: 数据集信息
        kmeans_model: K-means模型
    """
    print(f"加载采样聚类结果: {results_path}")

    if not os.path.exists(results_path):
        raise FileNotFoundError(f"聚类结果文件不存在: {results_path}")

    with open(results_path, 'rb') as f:
        results = pickle.load(f)

    # 从聚类结果中提取必要信息
    analysis_results = results['analysis_results']
    dataset_info = results['dataset_info']

    # 加载K-means模型
    model_path = "../kmeans_models_32/kmeans_k32.pkl"
    with open(model_path, 'rb') as f:
        kmeans_model = pickle.load(f)

    print(f"加载成功:")
    print(f"  总样本数: {analysis_results['total_samples']:,}")
    print(f"  数据集数量: {len(dataset_info)}")
    print(f"  聚类数: {kmeans_model.n_clusters}")

    return analysis_results, dataset_info, kmeans_model

def load_sampled_data_for_analysis(data_dir="../patched_datasets_32_reshaped", max_samples_per_dataset=50000):
    """
    加载采样数据用于聚类模式分析

    参数:
        data_dir: 数据目录
        max_samples_per_dataset: 每个数据集最多采样的样本数

    返回:
        combined_data: 汇聚的数据
        dataset_mapping: 数据集映射信息
    """
    print(f"从 {data_dir} 加载采样数据...")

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

    for file_path in tqdm(npy_files, desc="加载采样数据"):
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

def calculate_cluster_statistics_from_samples(data, cluster_labels, n_clusters=32):
    """
    基于采样数据计算聚类统计信息

    参数:
        data: 原始数据 (samples, features)
        cluster_labels: 聚类标签
        n_clusters: 聚类数量

    返回:
        cluster_stats: 聚类统计信息
    """
    print("计算聚类统计信息...")

    cluster_stats = {}

    for cluster_id in tqdm(range(n_clusters), desc="计算聚类统计"):
        # 获取属于当前聚类的所有样本
        cluster_mask = cluster_labels == cluster_id
        cluster_samples = data[cluster_mask]

        if len(cluster_samples) > 0:
            # 重塑回 (n_samples, 32) 形状用于分析
            if cluster_samples.ndim == 2:
                cluster_samples_2d = cluster_samples
            else:
                cluster_samples_2d = cluster_samples.reshape(len(cluster_samples), -1)

            # 计算均值和标准差
            mean_curve = np.mean(cluster_samples_2d, axis=0)
            std_curve = np.std(cluster_samples_2d, axis=0)

            cluster_stats[cluster_id] = {
                'count': len(cluster_samples),
                'mean': mean_curve,
                'std': std_curve,
                'upper': mean_curve + std_curve,
                'lower': mean_curve - std_curve
            }
        else:
            # 空聚类
            cluster_stats[cluster_id] = {
                'count': 0,
                'mean': np.zeros(32),  # 提供零值用于显示
                'std': np.zeros(32),
                'upper': np.zeros(32),
                'lower': np.zeros(32)
            }

    return cluster_stats

def create_cluster_pattern_visualization(cluster_stats, save_path="case_study/sampled_cluster_pattern_analysis.png"):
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

    # 按样本数量排序
    sorted_clusters = sorted(non_empty_clusters.items(), key=lambda x: x[1]['count'], reverse=True)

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

            # 计算频率百分比和排名
            frequency_pct = (stats['count'] / total_samples) * 100
            rank = i + 1  # 按样本数量排序的排名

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

def create_analysis_summary(cluster_stats, save_path="case_study/sampled_cluster_analysis_summary.txt"):
    """
    创建聚类分析摘要报告

    参数:
        cluster_stats: 聚类统计信息
        save_path: 保存路径
    """
    print("创建分析摘要...")

    non_empty_clusters = {k: v for k, v in cluster_stats.items() if v['count'] > 0}

    # 基本统计
    total_samples = sum(stats['count'] for stats in non_empty_clusters.values())
    avg_samples_per_cluster = total_samples / len(non_empty_clusters)

    # 按样本数量排序
    sorted_clusters = sorted(non_empty_clusters.items(), key=lambda x: x[1]['count'], reverse=True)

    # 计算熵
    frequencies = [stats['count'] / total_samples for _, stats in non_empty_clusters.items()]
    entropy = -sum(f * np.log2(f) for f in frequencies if f > 0)
    max_entropy = np.log2(len(non_empty_clusters))
    normalized_entropy = entropy / max_entropy

    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("=== 采样数据聚类模式分析摘要 ===\n\n")
        f.write(f"分析时间: {pd.Timestamp.now().isoformat()}\n\n")

        f.write("基本统计:\n")
        f.write(f"  总样本数: {total_samples:,}\n")
        f.write(f"  非空聚类数: {len(non_empty_clusters)}\n")
        f.write(f"  平均每个聚类样本数: {avg_samples_per_cluster:.1f}\n")
        f.write(f"  聚类熵: {entropy:.3f} (标准化: {normalized_entropy:.3f})\n\n")

        f.write("前10个最大聚类:\n")
        for i, (cluster_id, stats) in enumerate(sorted_clusters[:10]):
            frequency_pct = (stats['count'] / total_samples) * 100
            f.write(f"  {i+1}. 聚类 {cluster_id}: {stats['count']:,} 样本 ({frequency_pct:.2f}%)\n")

        f.write(f"\n采样说明:\n")
        f.write(f"  每个数据集最多采样: 50,000 条\n")
        f.write(f"  总数据集数量: {len(non_empty_clusters)}\n")

    print(f"分析摘要保存到: {save_path}")

def main():
    """主函数"""
    print("=== 基于采样数据的聚类模式分析 ===")

    try:
        # 1. 加载采样聚类结果
        print("\n步骤1: 加载采样聚类结果")
        analysis_results, dataset_info, kmeans_model = load_sampled_clustering_results()

        # 2. 加载采样数据用于详细分析
        print("\n步骤2: 加载采样数据")
        combined_data, dataset_mapping = load_sampled_data_for_analysis()

        # 3. 重新进行聚类预测以确保数据一致性
        print("\n步骤3: 重新进行聚类预测")
        cluster_labels = kmeans_model.predict(combined_data)
        print(f"聚类预测完成，标签范围: {cluster_labels.min()} - {cluster_labels.max()}")

        # 4. 计算聚类统计信息
        print("\n步骤4: 计算聚类统计信息")
        cluster_stats = calculate_cluster_statistics_from_samples(combined_data, cluster_labels, kmeans_model.n_clusters)

        # 5. 创建聚类模式可视化
        print("\n步骤5: 创建聚类模式可视化")
        create_cluster_pattern_visualization(cluster_stats, "case_study/sampled_cluster_pattern_analysis.png")

        # 6. 创建分析摘要
        print("\n步骤6: 创建分析摘要")
        create_analysis_summary(cluster_stats, "case_study/sampled_cluster_analysis_summary.txt")

        # 清理内存
        del combined_data
        gc.collect()

        print("\n=== 分析完成 ===")
        print("输出文件:")
        print("  - case_study/sampled_cluster_pattern_analysis.png")
        print("  - case_study/sampled_cluster_pattern_analysis.pdf")
        print("  - case_study/sampled_cluster_pattern_analysis_stats.pkl")
        print("  - case_study/sampled_cluster_analysis_summary.txt")

    except Exception as e:
        print(f"分析过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    import pandas as pd
    main()