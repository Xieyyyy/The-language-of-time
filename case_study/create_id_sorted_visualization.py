#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
按聚类ID排序的聚类模式分析

基于采样数据生成按聚类ID排序的聚类模式可视化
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

def create_rank_sorted_visualization(cluster_stats, save_path="cluster_pattern_analysis_rank_sorted.png"):
    """
    创建按样本数量排序的聚类模式可视化图（8x4布局）

    参数:
        cluster_stats: 聚类统计信息
        save_path: 保存路径
    """
    print("创建按样本数量排序的聚类模式可视化...")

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

    # 按样本数量排序（从多到少）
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

            # 计算频率百分比
            frequency_pct = (stats['count'] / total_samples) * 100

            # 计算rank（从1开始）
            rank = i + 1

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
    fig.suptitle('Cluster Pattern Analysis by Sample Count Rank (Sampled Data - 50k per dataset)',
                fontsize=18, fontweight='bold', y=0.98)

    plt.tight_layout()

    # 保存文件
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"PNG可视化保存到: {save_path}")

    # 保存PDF版本
    pdf_path = str(save_path).replace('.png', '.pdf')
    plt.savefig(pdf_path, bbox_inches='tight', format='pdf')
    print(f"PDF可视化保存到: {pdf_path}")

    # 关闭图形以释放内存
    plt.close(fig)

def main():
    """主函数"""
    print("=== 按样本数量排序的聚类模式分析 ===")

    try:
        # 检查是否存在已有的统计信息文件
        stats_path = "cluster_pattern_analysis_sampled_stats.pkl"
        if os.path.exists(stats_path):
            print(f"加载现有统计信息: {stats_path}")
            with open(stats_path, 'rb') as f:
                cluster_stats = pickle.load(f)

            # 直接创建可视化
            print("\n创建按样本数量排序的聚类模式可视化")
            create_rank_sorted_visualization(cluster_stats, "cluster_pattern_analysis_rank_sorted.png")

        else:
            print("未找到统计信息文件，需要重新计算...")
            # 这里可以添加完整的数据处理流程
            print("请先运行 create_cluster_pattern_from_existing.py 生成统计信息")

        print("\n=== 分析完成 ===")
        print("输出文件:")
        print("  - cluster_pattern_analysis_rank_sorted.png")
        print("  - cluster_pattern_analysis_rank_sorted.pdf")

    except Exception as e:
        print(f"分析过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()