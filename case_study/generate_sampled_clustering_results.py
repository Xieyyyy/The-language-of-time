#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
生成采样数据集的聚类结果

为每个数据集采样50k样本，生成聚类分析结果
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import os
import glob
from sklearn.cluster import KMeans
from tqdm import tqdm
import time

def load_kmeans_model():
    """加载预训练的K-means模型"""
    print("加载K-means模型...")
    try:
        with open("../kmeans_models_32/kmeans_k32.pkl", 'rb') as f:
            kmeans = pickle.load(f)
        print(f"K-means模型加载成功，聚类数: {kmeans.n_clusters}")
        return kmeans
    except Exception as e:
        print(f"加载K-means模型失败: {e}")
        return None

def load_and_sample_datasets(max_samples_per_dataset=50000):
    """加载并采样数据集"""
    print("加载并采样数据集...")

    # 获取所有数据集文件
    dataset_files = glob.glob("../patched_datasets_32_reshaped/*.npy")
    print(f"找到 {len(dataset_files)} 个数据集文件")

    all_labels = []
    dataset_info = {}
    total_samples = 0

    for file_path in tqdm(dataset_files, desc="处理数据集"):
        try:
            # 获取数据集名称
            dataset_name = Path(file_path).stem

            # 加载数据
            data = np.load(file_path, mmap_mode='r')
            print(f"  {dataset_name}: {data.shape[0]:,} 样本")

            # 采样策略
            if data.shape[0] > max_samples_per_dataset:
                # 随机采样
                indices = np.random.choice(data.shape[0], max_samples_per_dataset, replace=False)
                sampled_data = data[indices]
                print(f"    采样到: {sampled_data.shape[0]:,} 样本")
            else:
                # 数据集太小，使用全部数据
                sampled_data = data
                print(f"    使用全部: {sampled_data.shape[0]:,} 样本")

            # 进行聚类预测
            labels = kmeans.predict(sampled_data)

            # 保存结果
            start_idx = total_samples
            end_idx = total_samples + len(labels)
            all_labels.extend(labels)

            # 记录数据集信息
            dataset_info[dataset_name] = {
                'original_samples': data.shape[0],
                'sampled_samples': len(labels),
                'label_range': (start_idx, end_idx),
                'file_path': file_path
            }

            total_samples += len(labels)

        except Exception as e:
            print(f"处理数据集 {file_path} 时出错: {e}")
            continue

    print(f"采样完成，总样本数: {total_samples:,}")
    return np.array(all_labels), dataset_info, total_samples

def analyze_clustering_results(labels, dataset_info, total_samples):
    """分析聚类结果"""
    print("分析聚类结果...")

    cluster_stats = {}

    for cluster_id in range(32):
        cluster_mask = labels == cluster_id
        cluster_count = np.sum(cluster_mask)

        if cluster_count > 0:
            # 计算该聚类中每个数据集的贡献
            dataset_contributions = {}
            for dataset_name, info in dataset_info.items():
                start_idx, end_idx = info['label_range']
                cluster_labels_in_dataset = labels[start_idx:end_idx]
                dataset_cluster_count = np.sum(cluster_labels_in_dataset == cluster_id)

                if dataset_cluster_count > 0:
                    dataset_contributions[dataset_name] = dataset_cluster_count

            cluster_stats[cluster_id] = {
                'count': cluster_count,
                'percentage': cluster_count / total_samples * 100,
                'dataset_contributions': dataset_contributions
            }

    return cluster_stats

def create_clustering_results_file(cluster_stats, dataset_info, total_samples, labels):
    """创建聚类结果文件"""
    print("创建聚类结果文件...")

    results = {
        'analysis_results': {
            'cluster_stats': cluster_stats,
            'total_samples': total_samples,
            'analysis_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'sampling_method': 'per_dataset_50k'
        },
        'dataset_info': dataset_info,
        'combined_data_shape': (total_samples, 32),
        'cluster_labels': labels,
        'metadata': {
            'description': '采样数据集聚类分析结果，每个数据集最多50k样本',
            'total_datasets': len(dataset_info),
            'sampling_date': time.strftime('%Y-%m-%d')
        }
    }

    # 保存结果
    output_path = "clustering_results_sampled.pkl"
    with open(output_path, 'wb') as f:
        pickle.dump(results, f)

    print(f"聚类结果保存到: {output_path}")
    return results

def print_summary_statistics(cluster_stats, dataset_info, total_samples):
    """打印统计摘要"""
    print("\n" + "="*80)
    print("采样数据集统计摘要")
    print("="*80)

    print(f"\n1. 基本统计:")
    print(f"   - 总样本数: {total_samples:,}")
    print(f"   - 数据集数量: {len(dataset_info)}")
    print(f"   - 聚类数量: 32")
    print(f"   - 平均每聚类样本数: {total_samples/32:,.0f}")

    print(f"\n2. 前5个聚类:")
    sorted_clusters = sorted(cluster_stats.items(), key=lambda x: x[1]['count'], reverse=True)
    for i, (cluster_id, stats) in enumerate(sorted_clusters[:5]):
        print(f"   {i+1}. Cluster {cluster_id}: {stats['count']:,.0f} 样本 ({stats['percentage']:.2f}%)")

    print(f"\n3. 数据集采样情况:")
    total_original = sum(info['original_samples'] for info in dataset_info.values())
    total_sampled = sum(info['sampled_samples'] for info in dataset_info.values())
    print(f"   - 原始总样本数: {total_original:,}")
    print(f"   - 采样总样本数: {total_sampled:,}")
    print(f"   - 采样比例: {total_sampled/total_original*100:.2f}%")

    print(f"\n4. 最大数据集:")
    largest_original = max(dataset_info.items(), key=lambda x: x[1]['original_samples'])
    largest_sampled = max(dataset_info.items(), key=lambda x: x[1]['sampled_samples'])
    print(f"   - 原始最大数据集: {largest_original[0]} ({largest_original[1]['original_samples']:,} 样本)")
    print(f"   - 采样后最大数据集: {largest_sampled[0]} ({largest_sampled[1]['sampled_samples']:,} 样本)")

def main():
    """主函数"""
    print("=== 生成采样数据集聚类结果 ===")

    # 设置随机种子以保证可重复性
    np.random.seed(42)

    try:
        # 1. 加载K-means模型
        global kmeans
        kmeans = load_kmeans_model()

        if kmeans is None:
            print("无法加载K-means模型，退出")
            return

        # 2. 加载并采样数据集
        labels, dataset_info, total_samples = load_and_sample_datasets()

        if len(labels) == 0:
            print("没有成功加载任何数据，退出")
            return

        # 3. 分析聚类结果
        cluster_stats = analyze_clustering_results(labels, dataset_info, total_samples)

        # 4. 创建结果文件
        results = create_clustering_results_file(cluster_stats, dataset_info, total_samples, labels)

        # 5. 打印统计摘要
        print_summary_statistics(cluster_stats, dataset_info, total_samples)

        print("\n=== 采样数据集聚类分析完成 ===")
        print("输出文件:")
        print("  - clustering_results_sampled.pkl")

    except Exception as e:
        print(f"处理过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()