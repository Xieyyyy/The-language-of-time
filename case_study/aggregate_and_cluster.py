#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
数据汇聚与聚类分析案例研究（采样版本）

从patched_datasets_32_reshaped目录中汇聚所有数据集，
每个数据集最多采样50000条，使用预训练的K-means模型进行聚类分类分析
"""

import os
import numpy as np
import pandas as pd
import pickle
import glob
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import gc
import logging
from tqdm import tqdm

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_all_reshaped_datasets(data_dir="../patched_datasets_32_reshaped", max_samples_per_dataset=50000):
    """
    加载并汇聚所有重塑后的数据集（每个数据集最多采样50000条）

    参数:
        data_dir: 重塑数据集目录路径
        max_samples_per_dataset: 每个数据集最多采样的样本数

    返回:
        combined_data: 汇聚后的大数据集 (samples×features, window_size)
        dataset_info: 每个数据集的信息
    """
    logger.info(f"开始从 {data_dir} 加载所有数据集（每个数据集最多采样 {max_samples_per_dataset} 条）...")

    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"数据目录不存在: {data_dir}")

    # 获取所有.npy文件
    npy_files = glob.glob(os.path.join(data_dir, "*.npy"))

    if not npy_files:
        raise FileNotFoundError(f"在 {data_dir} 中未找到.npy文件")

    logger.info(f"找到 {len(npy_files)} 个数据集文件")

    all_data = []
    dataset_info = []
    total_samples = 0

    # 按文件名排序
    npy_files.sort()

    for file_path in tqdm(npy_files, desc="加载数据集"):
        try:
            # 加载数据
            data = np.load(file_path)
            file_name = os.path.basename(file_path)

            original_samples = data.shape[0]

            logger.info(f"加载 {file_name}: 原始形状 {data.shape}")

            # 验证数据形状 (应该是2D: samples×features, window_size)
            if len(data.shape) != 2:
                logger.warning(f"跳过 {file_name}: 不支持的形状 {data.shape}")
                continue

            samples, window_size = data.shape

            # 如果数据集太大，进行采样
            if samples > max_samples_per_dataset:
                # 随机采样
                np.random.seed(42)  # 固定随机种子确保可重现
                indices = np.random.choice(samples, max_samples_per_dataset, replace=False)
                data = data[indices]
                samples = len(data)
                logger.info(f"  采样: {original_samples:,} -> {samples:,} 样本")

            all_data.append(data)

            # 记录数据集信息
            dataset_info.append({
                'filename': file_name,
                'dataset_name': file_name.replace('.npy', ''),
                'original_samples': original_samples,
                'samples': samples,
                'window_size': window_size,
                'start_index': total_samples,
                'end_index': total_samples + samples - 1
            })

            total_samples += samples

        except Exception as e:
            logger.error(f"加载文件失败 {file_path}: {e}")
            continue
    
    if not all_data:
        raise ValueError("没有成功加载任何数据集")
    
    # 汇聚所有数据
    logger.info("开始汇聚数据...")
    combined_data = np.concatenate(all_data, axis=0)

    logger.info(f"数据汇聚完成（采样版本）:")
    logger.info(f"  总样本数: {combined_data.shape[0]:,}")
    logger.info(f"  窗口大小: {combined_data.shape[1]}")
    logger.info(f"  数据大小: {combined_data.nbytes / (1024**3):.2f} GB")
    logger.info(f"  每个数据集最多采样: {max_samples_per_dataset:,} 条")
    
    # 清理内存
    del all_data
    gc.collect()
    
    return combined_data, dataset_info

def load_kmeans_model(model_path="../kmeans_models_32/kmeans_k32.pkl"):
    """
    加载预训练的K-means模型
    
    参数:
        model_path: K-means模型文件路径
    
    返回:
        model: 加载的K-means模型
    """
    logger.info(f"加载K-means模型: {model_path}")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    logger.info(f"模型加载成功: {model.n_clusters} 个聚类中心")
    
    return model

def perform_clustering(data, model, batch_size=50000):
    """
    使用预训练模型对数据进行聚类预测
    
    参数:
        data: 输入数据 (samples, features)
        model: K-means模型
        batch_size: 批处理大小
    
    返回:
        cluster_labels: 聚类标签
    """
    logger.info(f"开始聚类预测，数据形状: {data.shape}")
    
    n_samples = data.shape[0]
    cluster_labels = np.zeros(n_samples, dtype=int)
    
    # 分批处理以避免内存溢出
    n_batches = (n_samples + batch_size - 1) // batch_size
    logger.info(f"分 {n_batches} 批处理，每批 {batch_size} 个样本")
    
    for i in tqdm(range(n_batches), desc="聚类预测"):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, n_samples)
        
        batch_data = data[start_idx:end_idx]
        batch_labels = model.predict(batch_data)
        cluster_labels[start_idx:end_idx] = batch_labels
        
        # 定期清理内存
        if i % 10 == 0:
            gc.collect()
    
    logger.info(f"聚类预测完成")
    logger.info(f"  聚类标签范围: {cluster_labels.min()} - {cluster_labels.max()}")
    logger.info(f"  使用的聚类数: {len(np.unique(cluster_labels))}")
    
    return cluster_labels

def analyze_clustering_results(cluster_labels, dataset_info, model):
    """
    分析聚类结果
    
    参数:
        cluster_labels: 聚类标签
        dataset_info: 数据集信息
        model: K-means模型
    
    返回:
        analysis_results: 分析结果字典
    """
    logger.info("开始聚类结果分析...")
    
    # 基本统计
    unique_clusters = np.unique(cluster_labels)
    cluster_counts = Counter(cluster_labels)
    total_samples = len(cluster_labels)
    
    logger.info(f"聚类分析结果:")
    logger.info(f"  总样本数: {total_samples:,}")
    logger.info(f"  使用的聚类数: {len(unique_clusters)}")
    logger.info(f"  模型聚类数: {model.n_clusters}")
    
    # 每个聚类的统计
    cluster_stats = {}
    for cluster_id in unique_clusters:
        count = cluster_counts[cluster_id]
        percentage = (count / total_samples) * 100
        cluster_stats[cluster_id] = {
            'count': count,
            'percentage': percentage
        }
        
        if cluster_id < 10:  # 只打印前10个聚类的详细信息
            logger.info(f"  聚类 {cluster_id}: {count:,} 样本 ({percentage:.2f}%)")
    
    # 数据集分布分析
    dataset_cluster_distribution = {}
    for info in dataset_info:
        start_idx = info['start_index']
        end_idx = info['end_index'] + 1
        dataset_labels = cluster_labels[start_idx:end_idx]
        dataset_cluster_counts = Counter(dataset_labels)
        
        dataset_cluster_distribution[info['dataset_name']] = {
            'total_samples': len(dataset_labels),
            'cluster_counts': dict(dataset_cluster_counts),
            'dominant_cluster': dataset_cluster_counts.most_common(1)[0][0],
            'cluster_diversity': len(dataset_cluster_counts)
        }
    
    # 聚类均匀性分析
    cluster_sizes = list(cluster_counts.values())
    cluster_entropy = -sum((count/total_samples) * np.log2(count/total_samples) 
                          for count in cluster_sizes)
    max_entropy = np.log2(len(unique_clusters))
    normalized_entropy = cluster_entropy / max_entropy if max_entropy > 0 else 0
    
    analysis_results = {
        'cluster_stats': cluster_stats,
        'dataset_distribution': dataset_cluster_distribution,
        'cluster_entropy': cluster_entropy,
        'normalized_entropy': normalized_entropy,
        'total_samples': total_samples,
        'n_clusters_used': len(unique_clusters),
        'cluster_labels': cluster_labels
    }
    
    logger.info(f"  聚类熵: {cluster_entropy:.3f} (标准化: {normalized_entropy:.3f})")
    
    return analysis_results

def create_visualizations(analysis_results, dataset_info, save_dir="case_study"):
    """
    创建可视化图表
    
    参数:
        analysis_results: 分析结果
        dataset_info: 数据集信息
        save_dir: 保存目录
    """
    logger.info("创建可视化图表...")
    
    # 确保保存目录存在
    os.makedirs(save_dir, exist_ok=True)
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 1. 聚类分布饼图和柱状图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 聚类大小分布（前20个最大的聚类）
    cluster_stats = analysis_results['cluster_stats']
    sorted_clusters = sorted(cluster_stats.items(), key=lambda x: x[1]['count'], reverse=True)
    top_20_clusters = sorted_clusters[:20]
    
    cluster_ids = [item[0] for item in top_20_clusters]
    cluster_counts = [item[1]['count'] for item in top_20_clusters]
    cluster_percentages = [item[1]['percentage'] for item in top_20_clusters]
    
    # 饼图 - 前10个聚类
    top_10_counts = cluster_counts[:10]
    top_10_labels = [f'Cluster {cid}' for cid in cluster_ids[:10]]
    others_count = sum(cluster_counts[10:]) + sum(stats['count'] for _, stats in sorted_clusters[20:])
    
    if others_count > 0:
        top_10_counts.append(others_count)
        top_10_labels.append('Others')
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(top_10_counts)))
    ax1.pie(top_10_counts, labels=top_10_labels, autopct='%1.1f%%', colors=colors)
    ax1.set_title('聚类分布 (前10个 + 其他)', fontsize=14, fontweight='bold')
    
    # 柱状图 - 前20个聚类
    bars = ax2.bar(range(len(cluster_ids)), cluster_counts, color='steelblue', alpha=0.7)
    ax2.set_xlabel('聚类ID')
    ax2.set_ylabel('样本数量')
    ax2.set_title('前20个聚类的样本分布', fontsize=14, fontweight='bold')
    ax2.set_xticks(range(len(cluster_ids)))
    ax2.set_xticklabels(cluster_ids, rotation=45)
    
    # 在柱状图上添加数值
    for i, (bar, count, pct) in enumerate(zip(bars, cluster_counts, cluster_percentages)):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{count:,}\n({pct:.1f}%)',
                ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'cluster_distribution.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(save_dir, 'cluster_distribution.pdf'), bbox_inches='tight')
    plt.show()
    
    # 2. 数据集聚类多样性分析
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    dataset_names = []
    cluster_diversities = []
    dominant_clusters = []
    
    for name, info in analysis_results['dataset_distribution'].items():
        dataset_names.append(name[:20] + '...' if len(name) > 20 else name)  # 截断长名称
        cluster_diversities.append(info['cluster_diversity'])
        dominant_clusters.append(info['dominant_cluster'])
    
    # 聚类多样性柱状图
    ax1.bar(range(len(dataset_names)), cluster_diversities, color='lightcoral', alpha=0.7)
    ax1.set_xlabel('数据集')
    ax1.set_ylabel('使用的聚类数')
    ax1.set_title('各数据集的聚类多样性', fontsize=14, fontweight='bold')
    ax1.set_xticks(range(len(dataset_names)))
    ax1.set_xticklabels(dataset_names, rotation=45, ha='right')
    
    # 主导聚类分布
    dominant_cluster_counts = Counter(dominant_clusters)
    dominant_ids = list(dominant_cluster_counts.keys())
    dominant_counts = list(dominant_cluster_counts.values())
    
    ax2.bar(dominant_ids, dominant_counts, color='lightgreen', alpha=0.7)
    ax2.set_xlabel('聚类ID')
    ax2.set_ylabel('作为主导聚类的数据集数量')
    ax2.set_title('主导聚类分布', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'dataset_cluster_analysis.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(save_dir, 'dataset_cluster_analysis.pdf'), bbox_inches='tight')
    plt.show()
    
    logger.info(f"可视化图表已保存到: {save_dir}")

def save_results(analysis_results, dataset_info, combined_data_shape, save_path="case_study/clustering_results_sampled.pkl"):
    """
    保存分析结果（采样版本）

    参数:
        analysis_results: 分析结果
        dataset_info: 数据集信息
        combined_data_shape: 汇聚数据的形状
        save_path: 保存路径
    """
    logger.info(f"保存分析结果到: {save_path}")
    
    # 准备保存的数据
    results_to_save = {
        'analysis_results': analysis_results,
        'dataset_info': dataset_info,
        'combined_data_shape': combined_data_shape,
        'timestamp': pd.Timestamp.now().isoformat()
    }
    
    # 保存为pickle文件
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'wb') as f:
        pickle.dump(results_to_save, f)
    
    # 同时保存一份可读性更好的摘要
    summary_path = save_path.replace('.pkl', '_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("=== 数据汇聚与聚类分析摘要（采样版本 - 每个数据集50000条）===\n\n")
        f.write(f"分析时间: {results_to_save['timestamp']}\n\n")
        
        f.write("数据集信息:\n")
        f.write(f"  数据集总数: {len(dataset_info)}\n")
        f.write(f"  总样本数: {analysis_results['total_samples']:,}\n")
        f.write(f"  汇聚数据形状: {combined_data_shape}\n\n")
        
        f.write("聚类结果:\n")
        f.write(f"  使用的聚类数: {analysis_results['n_clusters_used']}\n")
        f.write(f"  聚类熵: {analysis_results['cluster_entropy']:.3f}\n")
        f.write(f"  标准化熵: {analysis_results['normalized_entropy']:.3f}\n\n")
        
        f.write("前10个最大聚类:\n")
        cluster_stats = analysis_results['cluster_stats']
        sorted_clusters = sorted(cluster_stats.items(), key=lambda x: x[1]['count'], reverse=True)
        for i, (cluster_id, stats) in enumerate(sorted_clusters[:10]):
            f.write(f"  {i+1}. 聚类 {cluster_id}: {stats['count']:,} 样本 ({stats['percentage']:.2f}%)\n")
    
    logger.info(f"结果已保存到:")
    logger.info(f"  详细结果: {save_path}")
    logger.info(f"  摘要报告: {summary_path}")

def main():
    """主函数"""
    logger.info("=== 数据汇聚与聚类分析案例研究（采样版本 - 每个数据集50000条）===")

    try:
        # 1. 加载所有重塑后的数据集（每个数据集最多采样50000条）
        logger.info("\n步骤1: 加载和汇聚数据（采样版本）")
        combined_data, dataset_info = load_all_reshaped_datasets("../patched_datasets_32_reshaped", max_samples_per_dataset=50000)
        
        # 2. 加载K-means模型
        logger.info("\n步骤2: 加载K-means模型")
        model = load_kmeans_model("../kmeans_models_32/kmeans_k32.pkl")
        
        # 3. 进行聚类预测
        logger.info("\n步骤3: 聚类预测")
        cluster_labels = perform_clustering(combined_data, model)
        
        # 4. 分析聚类结果
        logger.info("\n步骤4: 分析聚类结果")
        analysis_results = analyze_clustering_results(cluster_labels, dataset_info, model)
        
        # 5. 创建可视化
        logger.info("\n步骤5: 创建可视化")
        create_visualizations(analysis_results, dataset_info)
        
        # 6. 保存结果
        logger.info("\n步骤6: 保存结果")
        save_results(analysis_results, dataset_info, combined_data.shape)
        
        # 清理大数据集内存
        del combined_data
        gc.collect()
        
        logger.info("\n=== 分析完成 ===")
        logger.info("所有结果已保存到 case_study/ 目录")
        
    except Exception as e:
        logger.error(f"分析过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())