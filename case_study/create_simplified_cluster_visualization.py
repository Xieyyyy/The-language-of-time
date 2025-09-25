#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
简化聚类模式可视化分析

直接基于case_study的聚类结果，重新计算聚类中心的均值模式，
无需保留原有的均值和方差数据
"""

import os
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
from tqdm import tqdm
from collections import Counter
import gc

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_reshaped_data_and_cluster_labels(data_dir="patched_datasets_32_reshaped", results_path="case_study/clustering_results.pkl"):
    """
    加载重塑数据和对应的聚类标签
    """
    logger.info("加载重塑数据和聚类标签...")
    
    # 加载聚类结果
    with open(results_path, 'rb') as f:
        results = pickle.load(f)
    
    cluster_labels = results['analysis_results']['cluster_labels']
    dataset_info = results['dataset_info']
    
    logger.info(f"聚类标签总数: {len(cluster_labels):,}")
    logger.info(f"数据集总数: {len(dataset_info)}")
    
    return cluster_labels, dataset_info

def compute_cluster_centers_from_data(data_dir="patched_datasets_32_reshaped", 
                                     cluster_labels=None, 
                                     max_samples_per_cluster=5000):
    """
    直接从重塑数据计算每个聚类的中心模式
    
    参数:
        data_dir: 数据目录
        cluster_labels: 聚类标签
        max_samples_per_cluster: 每个聚类最多采样的样本数
    """
    logger.info("从重塑数据计算聚类中心...")
    
    # 为每个聚类创建采样索引
    cluster_sample_indices = {}
    for cluster_id in range(32):
        indices = np.where(cluster_labels == cluster_id)[0]
        if len(indices) > max_samples_per_cluster:
            # 随机采样
            np.random.seed(42)  # 保证可重现
            sampled_indices = np.random.choice(indices, max_samples_per_cluster, replace=False)
        else:
            sampled_indices = indices
        cluster_sample_indices[cluster_id] = sampled_indices
        logger.info(f"聚类 {cluster_id}: {len(indices):,} 总样本, 采样 {len(sampled_indices):,} 个")
    
    # 初始化聚类数据收集器
    cluster_data_collector = {i: [] for i in range(32)}
    
    # 逐文件处理数据
    import glob
    npy_files = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
    
    current_start_idx = 0
    
    for file_path in tqdm(npy_files, desc="处理数据文件"):
        # 加载数据
        data = np.load(file_path)
        current_end_idx = current_start_idx + len(data)
        
        # 检查哪些聚类的采样索引在当前数据文件范围内
        for cluster_id in range(32):
            sample_indices = cluster_sample_indices[cluster_id]
            # 找到属于当前文件的索引
            file_indices = sample_indices[(sample_indices >= current_start_idx) & 
                                        (sample_indices < current_end_idx)]
            
            if len(file_indices) > 0:
                # 转换为文件内的相对索引
                relative_indices = file_indices - current_start_idx
                # 提取对应的数据
                sampled_data = data[relative_indices]
                cluster_data_collector[cluster_id].append(sampled_data)
        
        current_start_idx = current_end_idx
        del data
        gc.collect()
    
    # 合并每个聚类的数据并计算统计量
    cluster_centers = {}
    
    for cluster_id in range(32):
        if cluster_data_collector[cluster_id]:
            # 合并数据
            cluster_data = np.concatenate(cluster_data_collector[cluster_id], axis=0)
            
            # 计算统计量
            mean_pattern = np.mean(cluster_data, axis=0)
            std_pattern = np.std(cluster_data, axis=0)
            median_pattern = np.median(cluster_data, axis=0)
            q25_pattern = np.percentile(cluster_data, 25, axis=0)
            q75_pattern = np.percentile(cluster_data, 75, axis=0)
            
            cluster_centers[cluster_id] = {
                'mean': mean_pattern,
                'std': std_pattern,
                'median': median_pattern,
                'q25': q25_pattern,
                'q75': q75_pattern,
                'sample_count': len(cluster_data),
                'upper': mean_pattern + std_pattern,
                'lower': mean_pattern - std_pattern
            }
            
            logger.info(f"聚类 {cluster_id}: 计算完成，{len(cluster_data)} 个样本")
            
        else:
            # 空聚类
            logger.warning(f"聚类 {cluster_id}: 无数据")
            cluster_centers[cluster_id] = {
                'mean': np.zeros(32),
                'std': np.zeros(32),
                'median': np.zeros(32),
                'q25': np.zeros(32),
                'q75': np.zeros(32),
                'sample_count': 0,
                'upper': np.zeros(32),
                'lower': np.zeros(32)
            }
        
        del cluster_data_collector[cluster_id]
        gc.collect()
    
    return cluster_centers

def create_cluster_pattern_visualization(cluster_centers, cluster_frequency, save_path=None):
    """
    创建32个聚类的模式可视化图
    """
    logger.info("创建聚类模式可视化图...")
    
    # 创建8x4子图布局
    fig, axes = plt.subplots(4, 8, figsize=(24, 14))
    fig.suptitle('Time Series Cluster Pattern Analysis (32 Clusters)', 
                 fontsize=20, fontweight='bold', y=0.98)
    
    # 设置字体和样式
    plt.rcParams['font.size'] = 8
    plt.rcParams['axes.titlesize'] = 10
    plt.rcParams['axes.labelsize'] = 8
    
    # 颜色方案
    colors = plt.cm.tab20(np.linspace(0, 1, 20))
    
    # 按频率排序获取排名
    sorted_clusters = sorted(cluster_frequency.items(), key=lambda x: x[1]['count'], reverse=True)
    cluster_ranks = {cluster_id: rank+1 for rank, (cluster_id, _) in enumerate(sorted_clusters)}
    
    # 绘制每个聚类
    for i in range(32):
        row = i // 8
        col = i % 8
        ax = axes[row, col]
        
        cluster_id = i
        stats = cluster_centers[cluster_id]
        freq_info = cluster_frequency[cluster_id]
        
        if stats['sample_count'] > 0:
            # 时间步
            time_steps = np.arange(32)
            
            # 选择颜色
            color = colors[cluster_id % len(colors)]
            
            # 绘制主要曲线
            ax.plot(time_steps, stats['mean'], color=color, linewidth=2.5, 
                   label='Mean', alpha=0.9)
            
            # 绘制置信区间 - 按置信度设置透明度
            # IQR (50%置信度) - 更深的颜色，更高的置信度
            ax.fill_between(time_steps, stats['q25'], stats['q75'], 
                          color=color, alpha=0.35, label='IQR (50% confidence)')
            
            # ±1 STD (68%置信度) - 较浅的颜色，包含更多数据但置信度相对较低
            ax.fill_between(time_steps, stats['lower'], stats['upper'], 
                          color=color, alpha=0.20, label='±1 STD (68% coverage)')
            
            # 绘制中位数
            ax.plot(time_steps, stats['median'], color='red', linewidth=1.2,
                   linestyle='--', alpha=0.8, label='Median')
            
            # 获取排名
            rank = cluster_ranks[cluster_id]
            
            # 设置标题
            ax.set_title(f'Cluster {cluster_id}\n{freq_info["count"]:,} samples ({freq_info["percentage"]:.1f}%)\nRank: {rank}',
                        fontsize=9, fontweight='bold', pad=8)
            
            # 设置坐标轴
            ax.set_xlim(0, 31)
            ax.grid(True, alpha=0.3, linewidth=0.5)
            ax.tick_params(labelsize=7)
            
            # 坐标轴标签
            if col == 0:
                ax.set_ylabel('Value', fontsize=8)
            if row == 3:
                ax.set_xlabel('Time Steps', fontsize=8)
        
        else:
            # 空聚类处理
            ax.text(0.5, 0.5, f'Cluster {cluster_id}\nNo Data Available', 
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic', color='gray',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgray', alpha=0.3))
            ax.set_xlim(0, 31)
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
    
    # 调整布局，为整体图例留出空间
    plt.tight_layout(rect=[0, 0.08, 1, 0.96])
    
    # 创建整体图例
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    
    # 定义图例元素 - 按置信度排序，深色=高置信度
    legend_elements = [
        Line2D([0], [0], color='black', linewidth=2.5, label='Mean'),
        Line2D([0], [0], color='red', linewidth=1.2, linestyle='--', label='Median'),
        Patch(facecolor='gray', alpha=0.35, label='IQR (50% confidence, higher certainty)'),
        Patch(facecolor='gray', alpha=0.20, label='±1 STD (68% coverage, lower certainty)')
    ]
    
    # 添加整体图例在底部中央
    fig.legend(handles=legend_elements, 
              loc='lower center', 
              ncol=4, 
              fontsize=12,
              frameon=True,
              fancybox=True,
              shadow=True,
              bbox_to_anchor=(0.5, 0.02))
    
    # 添加总体信息
    total_samples = sum(info['count'] for info in cluster_frequency.values())
    fig.text(0.02, 0.06, f'Total Samples: {total_samples:,} | Window Size: 32 | Non-empty Clusters: {sum(1 for stats in cluster_centers.values() if stats["sample_count"] > 0)}', 
             fontsize=12, ha='left', fontweight='bold')
    
    # 保存
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
        logger.info(f"聚类模式图已保存: {save_path}")
    
    plt.show()
    return fig

def create_cluster_summary_statistics(cluster_centers, cluster_frequency, save_path=None):
    """
    创建聚类统计摘要
    """
    logger.info("创建聚类统计摘要...")
    
    # 准备统计数据
    stats_data = []
    for cluster_id in range(32):
        center = cluster_centers[cluster_id]
        freq = cluster_frequency[cluster_id]
        
        if center['sample_count'] > 0:
            mean_pattern = center['mean']
            
            # 计算模式特征
            volatility = np.mean(center['std'])  # 平均波动性
            trend = mean_pattern[-1] - mean_pattern[0]  # 整体趋势
            range_val = np.max(mean_pattern) - np.min(mean_pattern)  # 值域
            peak_to_peak = np.max(mean_pattern) - np.min(mean_pattern)  # 峰峰值
            
            stats_data.append({
                'cluster_id': cluster_id,
                'sample_count': freq['count'],
                'percentage': freq['percentage'],
                'volatility': volatility,
                'trend': trend,
                'range': range_val,
                'peak_to_peak': peak_to_peak,
                'mean_level': np.mean(mean_pattern)
            })
    
    df = pd.DataFrame(stats_data)
    
    # 创建6子图统计分析
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Cluster Statistics Summary', fontsize=16, fontweight='bold')
    
    # 1. 样本数量分布
    ax = axes[0, 0]
    bars = ax.bar(df['cluster_id'], df['sample_count'], color='steelblue', alpha=0.7)
    ax.set_title('Sample Count Distribution')
    ax.set_xlabel('Cluster ID')
    ax.set_ylabel('Sample Count')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3)
    
    # 2. 百分比分布
    ax = axes[0, 1]
    ax.bar(df['cluster_id'], df['percentage'], color='lightcoral', alpha=0.7)
    ax.set_title('Percentage Distribution')
    ax.set_xlabel('Cluster ID')
    ax.set_ylabel('Percentage (%)')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3)
    
    # 3. 波动性分析
    ax = axes[0, 2]
    ax.bar(df['cluster_id'], df['volatility'], color='lightgreen', alpha=0.7)
    ax.set_title('Average Volatility')
    ax.set_xlabel('Cluster ID')
    ax.set_ylabel('Standard Deviation')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3)
    
    # 4. 趋势分析
    ax = axes[1, 0]
    colors_trend = ['red' if x < 0 else 'blue' for x in df['trend']]
    ax.bar(df['cluster_id'], df['trend'], color=colors_trend, alpha=0.7)
    ax.set_title('Overall Trend (End - Start)')
    ax.set_xlabel('Cluster ID')
    ax.set_ylabel('Trend Value')
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3)
    
    # 5. 值域分析
    ax = axes[1, 1]
    ax.bar(df['cluster_id'], df['range'], color='orange', alpha=0.7)
    ax.set_title('Value Range')
    ax.set_xlabel('Cluster ID')
    ax.set_ylabel('Range (Max - Min)')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3)
    
    # 6. 波动性 vs 样本数 散点图
    ax = axes[1, 2]
    scatter = ax.scatter(df['volatility'], df['sample_count'], 
                        c=df['percentage'], cmap='viridis', s=80, alpha=0.7)
    ax.set_xlabel('Volatility')
    ax.set_ylabel('Sample Count')
    ax.set_title('Volatility vs Sample Count')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    # 添加颜色条
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Percentage (%)')
    
    # 标注聚类ID
    for _, row in df.iterrows():
        ax.annotate(f'{int(row.cluster_id)}', 
                   (row.volatility, row.sample_count),
                   xytext=(5, 5), textcoords='offset points',
                   fontsize=8, alpha=0.8)
    
    plt.tight_layout()
    
    # 保存
    if save_path:
        stats_path = save_path.replace('.png', '_summary_stats.png')
        plt.savefig(stats_path, dpi=300, bbox_inches='tight')
        plt.savefig(stats_path.replace('.png', '.pdf'), bbox_inches='tight')
        logger.info(f"统计摘要图已保存: {stats_path}")
    
    plt.show()
    return fig

def main():
    """主函数"""
    logger.info("=== 简化聚类模式可视化分析 ===")
    
    np.random.seed(42)  # 设置随机种子
    
    try:
        # 1. 加载聚类结果
        logger.info("步骤1: 加载聚类结果")
        cluster_labels, dataset_info = load_reshaped_data_and_cluster_labels()
        
        # 加载聚类频率信息
        with open("case_study/clustering_results.pkl", 'rb') as f:
            results = pickle.load(f)
        cluster_frequency = results['analysis_results']['cluster_stats']
        
        # 2. 直接从数据计算聚类中心
        logger.info("步骤2: 从数据计算聚类中心")
        cluster_centers = compute_cluster_centers_from_data(
            cluster_labels=cluster_labels, 
            max_samples_per_cluster=5000
        )
        
        # 3. 创建聚类模式可视化
        logger.info("步骤3: 创建聚类模式可视化")
        pattern_save_path = "case_study/simplified_cluster_pattern_analysis.png"
        create_cluster_pattern_visualization(cluster_centers, cluster_frequency, pattern_save_path)
        
        # 4. 创建统计摘要
        logger.info("步骤4: 创建统计摘要")
        create_cluster_summary_statistics(cluster_centers, cluster_frequency, pattern_save_path)
        
        # 5. 保存计算结果
        logger.info("步骤5: 保存计算结果")
        results_save_path = "case_study/simplified_cluster_centers.pkl"
        with open(results_save_path, 'wb') as f:
            pickle.dump({
                'cluster_centers': cluster_centers,
                'cluster_frequency': cluster_frequency,
                'computation_info': {
                    'max_samples_per_cluster': 5000,
                    'total_clusters': 32,
                    'data_source': 'patched_datasets_32_reshaped'
                }
            }, f)
        logger.info(f"计算结果已保存: {results_save_path}")
        
        logger.info("=== 简化可视化分析完成 ===")
        
    except Exception as e:
        logger.error(f"分析过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())