#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
聚类模式可视化分析

基于汇聚数据的聚类结果，创建类似于 grammar/cluster_pattern_analysis.pdf 的可视化图表
展示32个聚类的平均模式和统计信息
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

def load_clustering_results(results_path="case_study/clustering_results.pkl"):
    """加载聚类分析结果"""
    logger.info(f"加载聚类结果: {results_path}")
    
    with open(results_path, 'rb') as f:
        results = pickle.load(f)
    
    return results

def load_combined_data_for_analysis(data_dir="patched_datasets_32_reshaped", max_samples_per_cluster=3000):
    """
    重新加载部分数据用于计算聚类中心的均值曲线
    为了内存效率，每个聚类最多采样3000个样本
    """
    logger.info(f"重新加载数据用于聚类模式分析...")
    
    # 加载聚类结果以获得标签
    results = load_clustering_results()
    cluster_labels = results['analysis_results']['cluster_labels']
    dataset_info = results['dataset_info']
    
    # 为每个聚类创建采样索引
    cluster_indices = {}
    for cluster_id in range(32):
        indices = np.where(cluster_labels == cluster_id)[0]
        if len(indices) > max_samples_per_cluster:
            # 随机采样
            sampled_indices = np.random.choice(indices, max_samples_per_cluster, replace=False)
        else:
            sampled_indices = indices
        cluster_indices[cluster_id] = sampled_indices
        logger.info(f"聚类 {cluster_id}: {len(indices)} 总样本, 采样 {len(sampled_indices)} 个")
    
    # 重新加载数据并提取采样的样本
    import glob
    npy_files = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
    
    cluster_samples = {i: [] for i in range(32)}
    current_start = 0
    
    for file_path in tqdm(npy_files, desc="提取聚类样本"):
        data = np.load(file_path)
        current_end = current_start + len(data)
        
        # 检查这个数据集的样本是否被任何聚类采样
        for cluster_id, indices in cluster_indices.items():
            # 找到属于当前数据集的采样索引
            dataset_indices = indices[(indices >= current_start) & (indices < current_end)]
            if len(dataset_indices) > 0:
                # 转换为数据集内的相对索引
                relative_indices = dataset_indices - current_start
                sampled_data = data[relative_indices]
                cluster_samples[cluster_id].append(sampled_data)
        
        current_start = current_end
        del data
        gc.collect()
    
    # 合并每个聚类的样本
    cluster_data = {}
    for cluster_id in range(32):
        if cluster_samples[cluster_id]:
            cluster_data[cluster_id] = np.concatenate(cluster_samples[cluster_id], axis=0)
            logger.info(f"聚类 {cluster_id} 最终数据形状: {cluster_data[cluster_id].shape}")
        else:
            logger.warning(f"聚类 {cluster_id} 没有采样到数据")
            cluster_data[cluster_id] = np.array([]).reshape(0, 32)
    
    return cluster_data

def calculate_cluster_statistics(cluster_data):
    """计算每个聚类的统计信息"""
    logger.info("计算聚类统计信息...")
    
    cluster_stats = {}
    
    for cluster_id in range(32):
        data = cluster_data[cluster_id]
        
        if len(data) > 0:
            # 计算统计量
            mean_curve = np.mean(data, axis=0)
            std_curve = np.std(data, axis=0)
            median_curve = np.median(data, axis=0)
            q25_curve = np.percentile(data, 25, axis=0)
            q75_curve = np.percentile(data, 75, axis=0)
            
            cluster_stats[cluster_id] = {
                'count': len(data),
                'mean': mean_curve,
                'std': std_curve,
                'median': median_curve,
                'q25': q25_curve,
                'q75': q75_curve,
                'upper': mean_curve + std_curve,
                'lower': mean_curve - std_curve
            }
        else:
            # 空聚类
            cluster_stats[cluster_id] = {
                'count': 0,
                'mean': np.zeros(32),
                'std': np.zeros(32),
                'median': np.zeros(32),
                'q25': np.zeros(32),
                'q75': np.zeros(32),
                'upper': np.zeros(32),
                'lower': np.zeros(32)
            }
    
    return cluster_stats

def create_cluster_pattern_analysis_plot(cluster_stats, clustering_results, save_path=None):
    """
    创建类似于 grammar/cluster_pattern_analysis.pdf 的聚类模式分析图
    """
    logger.info("创建聚类模式分析图...")
    
    # 获取聚类频率信息
    cluster_frequency = clustering_results['analysis_results']['cluster_stats']
    total_samples = clustering_results['analysis_results']['total_samples']
    
    # 创建8x4的子图布局 (32个聚类)
    fig, axes = plt.subplots(4, 8, figsize=(24, 14))
    fig.suptitle('Cluster Pattern Analysis - 32 Time Series Clusters', fontsize=20, fontweight='bold', y=0.98)
    
    # 设置字体
    plt.rcParams['font.size'] = 8
    plt.rcParams['axes.titlesize'] = 10
    plt.rcParams['axes.labelsize'] = 8
    
    # 颜色方案
    colors = plt.cm.tab20(np.linspace(0, 1, 20))
    
    # 按频率排序聚类，但保持ID顺序显示
    sorted_clusters = sorted(cluster_frequency.items(), key=lambda x: x[1]['count'], reverse=True)
    cluster_ranks = {cluster_id: rank+1 for rank, (cluster_id, _) in enumerate(sorted_clusters)}
    
    for i in range(32):
        row = i // 8
        col = i % 8
        ax = axes[row, col]
        
        cluster_id = i
        stats = cluster_stats[cluster_id]
        
        if stats['count'] > 0:
            # 时间步
            time_steps = np.arange(32)
            
            # 选择颜色
            color = colors[cluster_id % len(colors)]
            
            # 绘制均值曲线
            ax.plot(time_steps, stats['mean'], color=color, linewidth=2.5, label='Mean', alpha=0.9)
            
            # 绘制置信区间 (±1std)
            ax.fill_between(time_steps, stats['lower'], stats['upper'], 
                          color=color, alpha=0.25, label='±1 STD')
            
            # 绘制四分位数范围
            ax.fill_between(time_steps, stats['q25'], stats['q75'], 
                          color=color, alpha=0.15, label='IQR')
            
            # 绘制中位数线
            ax.plot(time_steps, stats['median'], color='red', linewidth=1, 
                   linestyle='--', alpha=0.7, label='Median')
            
            # 获取频率和排名信息
            frequency = cluster_frequency[cluster_id]['count']
            percentage = cluster_frequency[cluster_id]['percentage']
            rank = cluster_ranks[cluster_id]
            
            # 设置标题 - 包含聚类ID、样本数、频率和排名
            ax.set_title(f'Cluster {cluster_id}\n{frequency:,} samples ({percentage:.1f}%)\nRank: {rank}',
                        fontsize=9, fontweight='bold', pad=8)
            
            # 设置坐标轴
            ax.set_xlim(0, 31)
            ax.grid(True, alpha=0.3, linewidth=0.5)
            ax.tick_params(labelsize=7)
            
            # 只在最左列显示y标签
            if col == 0:
                ax.set_ylabel('Value', fontsize=8)
            
            # 只在最底行显示x标签
            if row == 3:
                ax.set_xlabel('Time Steps', fontsize=8)
            
            # 添加一个小的图例 (只在第一个子图)
            if i == 0:
                ax.legend(loc='upper right', fontsize=6, framealpha=0.8)
        
        else:
            # 空聚类
            ax.text(0.5, 0.5, f'Cluster {cluster_id}\nNo data', 
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic', color='gray')
            ax.set_xlim(0, 31)
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
    
    # 调整布局
    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    
    # 添加总体统计信息
    fig.text(0.02, 0.02, f'Total Samples: {total_samples:,} | Datasets: 39 | Window Size: 32', 
             fontsize=12, ha='left', fontweight='bold')
    
    # 保存图像
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
        logger.info(f"聚类模式分析图已保存: {save_path}")
    
    plt.show()
    return fig

def create_cluster_statistics_summary(cluster_stats, clustering_results, save_path=None):
    """创建聚类统计摘要图"""
    logger.info("创建聚类统计摘要...")
    
    cluster_frequency = clustering_results['analysis_results']['cluster_stats']
    
    # 创建统计数据
    cluster_info = []
    for cluster_id in range(32):
        stats = cluster_stats[cluster_id]
        freq_info = cluster_frequency[cluster_id]
        
        if stats['count'] > 0:
            # 计算曲线特征
            mean_curve = stats['mean']
            volatility = np.mean(stats['std'])
            trend = mean_curve[-1] - mean_curve[0]  # 整体趋势
            max_val = np.max(mean_curve)
            min_val = np.min(mean_curve)
            range_val = max_val - min_val
            
            cluster_info.append({
                'cluster_id': cluster_id,
                'sample_count': freq_info['count'],
                'percentage': freq_info['percentage'],
                'volatility': volatility,
                'trend': trend,
                'range': range_val,
                'max_value': max_val,
                'min_value': min_val
            })
    
    df = pd.DataFrame(cluster_info)
    
    # 创建统计摘要图
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Cluster Statistics Summary', fontsize=16, fontweight='bold')
    
    # 1. 样本数量分布
    ax = axes[0, 0]
    bars = ax.bar(df['cluster_id'], df['sample_count'], color='steelblue', alpha=0.7)
    ax.set_title('Sample Count per Cluster')
    ax.set_xlabel('Cluster ID')
    ax.set_ylabel('Sample Count')
    ax.tick_params(axis='x', rotation=45)
    
    # 2. 频率百分比
    ax = axes[0, 1] 
    ax.bar(df['cluster_id'], df['percentage'], color='lightcoral', alpha=0.7)
    ax.set_title('Percentage Distribution')
    ax.set_xlabel('Cluster ID')
    ax.set_ylabel('Percentage (%)')
    ax.tick_params(axis='x', rotation=45)
    
    # 3. 波动性分析
    ax = axes[0, 2]
    ax.bar(df['cluster_id'], df['volatility'], color='lightgreen', alpha=0.7)
    ax.set_title('Average Volatility')
    ax.set_xlabel('Cluster ID')
    ax.set_ylabel('Standard Deviation')
    ax.tick_params(axis='x', rotation=45)
    
    # 4. 趋势分析
    ax = axes[1, 0]
    colors = ['red' if x < 0 else 'blue' for x in df['trend']]
    ax.bar(df['cluster_id'], df['trend'], color=colors, alpha=0.7)
    ax.set_title('Overall Trend (End - Start)')
    ax.set_xlabel('Cluster ID')
    ax.set_ylabel('Trend Value')
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax.tick_params(axis='x', rotation=45)
    
    # 5. 值域分析
    ax = axes[1, 1]
    ax.bar(df['cluster_id'], df['range'], color='orange', alpha=0.7)
    ax.set_title('Value Range (Max - Min)')
    ax.set_xlabel('Cluster ID') 
    ax.set_ylabel('Range')
    ax.tick_params(axis='x', rotation=45)
    
    # 6. 散点图：波动性 vs 趋势
    ax = axes[1, 2]
    scatter = ax.scatter(df['volatility'], df['trend'], c=df['sample_count'], 
                        cmap='viridis', s=60, alpha=0.7)
    ax.set_xlabel('Volatility')
    ax.set_ylabel('Trend')
    ax.set_title('Volatility vs Trend')
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    
    # 添加颜色条
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Sample Count')
    
    # 标注聚类ID
    for i, row in df.iterrows():
        ax.annotate(f'{int(row.cluster_id)}', 
                   (row.volatility, row.trend), 
                   xytext=(5, 5), textcoords='offset points',
                   fontsize=8, alpha=0.8)
    
    plt.tight_layout()
    
    if save_path:
        stats_path = save_path.replace('.png', '_statistics.png')
        plt.savefig(stats_path, dpi=300, bbox_inches='tight')
        plt.savefig(stats_path.replace('.png', '.pdf'), bbox_inches='tight')
        logger.info(f"统计摘要图已保存: {stats_path}")
    
    plt.show()
    return fig

def main():
    """主函数"""
    logger.info("=== 聚类模式可视化分析 ===")
    
    # 设置随机种子
    np.random.seed(42)
    
    try:
        # 1. 加载聚类结果
        logger.info("步骤1: 加载聚类结果")
        clustering_results = load_clustering_results()
        
        # 2. 重新加载并采样数据用于计算聚类统计
        logger.info("步骤2: 采样数据计算聚类统计")
        cluster_data = load_combined_data_for_analysis()
        
        # 3. 计算聚类统计信息
        logger.info("步骤3: 计算聚类统计信息")  
        cluster_stats = calculate_cluster_statistics(cluster_data)
        
        # 4. 创建聚类模式分析图
        logger.info("步骤4: 创建聚类模式分析图")
        pattern_save_path = "case_study/cluster_pattern_analysis.png"
        create_cluster_pattern_analysis_plot(cluster_stats, clustering_results, pattern_save_path)
        
        # 5. 创建统计摘要图
        logger.info("步骤5: 创建统计摘要图")
        create_cluster_statistics_summary(cluster_stats, clustering_results, pattern_save_path)
        
        # 6. 保存详细统计结果
        stats_save_path = "case_study/cluster_pattern_stats.pkl"
        with open(stats_save_path, 'wb') as f:
            pickle.dump({
                'cluster_stats': cluster_stats,
                'clustering_results': clustering_results
            }, f)
        logger.info(f"详细统计结果已保存: {stats_save_path}")
        
        logger.info("=== 可视化分析完成 ===")
        
    except Exception as e:
        logger.error(f"分析过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())