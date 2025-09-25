import numpy as np
import matplotlib.pyplot as plt
import pickle
import os
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics.pairwise import euclidean_distances
from matplotlib.backends.backend_pdf import PdfPages
import random

def load_kmeans_model(model_path='../kmeans_models_32/kmeans_k512.pkl'):
    """加载K=512的K-means模型"""
    try:
        with open(model_path, 'rb') as f:
            kmeans = pickle.load(f)
        print(f"Successfully loaded K-means model from {model_path}")
        print(f"Model has {kmeans.n_clusters} clusters with cluster centers shape: {kmeans.cluster_centers_.shape}")
        return kmeans
    except Exception as e:
        print(f"Error loading K-means model: {e}")
        return None

def load_patched_datasets(data_dir='../patched_datasets_32_reshaped/'):
    """加载所有patched数据集文件"""
    if not os.path.exists(data_dir):
        print(f"Directory {data_dir} does not exist")
        return []
    
    data_files = []
    for file in os.listdir(data_dir):
        if file.endswith('.npy'):
            file_path = os.path.join(data_dir, file)
            try:
                data = np.load(file_path)
                data_files.append({
                    'filename': file,
                    'filepath': file_path,
                    'data': data,
                    'shape': data.shape
                })
                print(f"Loaded {file}: shape {data.shape}")
            except Exception as e:
                print(f"Error loading {file}: {e}")
    
    return data_files

def create_synthetic_training_data(kmeans_model, samples_per_cluster=50, noise_level=0.1):
    """基于K-means聚类中心创建合成训练数据用于KNN"""
    if kmeans_model is None:
        return None, None
    
    try:
        cluster_centers = kmeans_model.cluster_centers_
        n_clusters = cluster_centers.shape[0]
        
        print(f"Creating synthetic training data with {samples_per_cluster} samples per cluster...")
        
        training_features = []
        training_labels = []
        
        # 为每个聚类中心生成样本
        for cluster_id in range(n_clusters):
            center = cluster_centers[cluster_id]
            
            # 生成该聚类的多个样本（添加噪声）
            for _ in range(samples_per_cluster):
                # 添加高斯噪声
                noise = np.random.normal(0, noise_level * np.std(center), center.shape)
                sample = center + noise
                
                training_features.append(sample)
                training_labels.append(cluster_id)
        
        training_features = np.array(training_features)
        training_labels = np.array(training_labels)
        
        print(f"Generated {len(training_features)} synthetic training samples")
        return training_features, training_labels
        
    except Exception as e:
        print(f"Error creating synthetic training data: {e}")
        return None, None

def predict_clusters_with_knn(data, kmeans_model, k_neighbors=71):
    """使用KNN分类器预测聚类标签"""
    try:
        # 重塑数据为 (n_samples, n_features)
        n_samples = data.shape[0]
        window_size = data.shape[1]
        
        # 扁平化窗口数据
        flattened_data = data.reshape(n_samples, -1).astype(np.float64)
        print(f"Flattened data shape: {flattened_data.shape}")
        
        # 创建合成训练数据
        training_features, training_labels = create_synthetic_training_data(kmeans_model)
        
        if training_features is None:
            return None
        
        # 训练KNN分类器
        print(f"Training KNN classifier with k={k_neighbors}...")
        knn = KNeighborsClassifier(n_neighbors=k_neighbors, metric='euclidean')
        knn.fit(training_features, training_labels)
        
        # 预测聚类标签
        cluster_labels = knn.predict(flattened_data)
        
        # 获取预测概率（置信度）
        probabilities = knn.predict_proba(flattened_data)
        max_probs = np.max(probabilities, axis=1)
        
        print(f"KNN predicted {len(cluster_labels)} cluster labels")
        print(f"Unique clusters: {np.unique(cluster_labels)}")
        print(f"Prediction confidence range: {np.min(max_probs):.3f} - {np.max(max_probs):.3f}")
        
        return cluster_labels, max_probs
        
    except Exception as e:
        print(f"Error in KNN prediction: {e}")
        return None

def calculate_cluster_statistics(data, cluster_labels, n_clusters=512):
    """计算每个聚类的统计指标"""
    cluster_stats = {}
    
    for cluster_id in range(n_clusters):
        # 找到属于当前聚类的所有样本
        cluster_mask = cluster_labels == cluster_id
        cluster_data = data[cluster_mask]
        
        if len(cluster_data) > 0:
            # 计算统计指标
            stats = {
                'count': len(cluster_data),
                'mean': np.mean(cluster_data, axis=0),
                'median': np.median(cluster_data, axis=0),
                'std': np.std(cluster_data, axis=0),
                'min': np.min(cluster_data, axis=0),
                'max': np.max(cluster_data, axis=0),
                'q25': np.percentile(cluster_data, 25, axis=0),
                'q75': np.percentile(cluster_data, 75, axis=0)
            }
            cluster_stats[cluster_id] = stats
    
    print(f"Calculated statistics for {len(cluster_stats)} clusters")
    return cluster_stats

def visualize_cluster_statistics(cluster_stats, window_size=32, output_path='k512_cluster_statistics.pdf'):
    """可视化聚类统计信息"""
    # 过滤掉样本数太少的聚类
    min_samples = 10
    valid_clusters = {k: v for k, v in cluster_stats.items() if v['count'] >= min_samples}
    
    if len(valid_clusters) == 0:
        print("No clusters with sufficient samples for visualization")
        return
    
    # 按样本数量排序，选择前20个最多的聚类
    sorted_clusters = sorted(valid_clusters.items(), key=lambda x: x[1]['count'], reverse=True)[:20]
    
    n_clusters_to_plot = len(sorted_clusters)
    print(f"Visualizing statistics for top {n_clusters_to_plot} clusters")
    
    with PdfPages(output_path) as pdf:
        # 创建大图，显示所有选中聚类的统计信息
        fig = plt.figure(figsize=(20, 16))
        
        # 创建子图布局
        n_cols = 4
        n_rows = (n_clusters_to_plot + n_cols - 1) // n_cols
        
        for idx, (cluster_id, stats) in enumerate(sorted_clusters):
            ax = plt.subplot(n_rows, n_cols, idx + 1)
            
            time_steps = range(window_size)
            
            # 绘制均值曲线
            ax.plot(time_steps, stats['mean'], 'r-', linewidth=2, label=f'Mean (n={stats["count"]})')
            
            # 绘制中位数曲线
            ax.plot(time_steps, stats['median'], 'b--', linewidth=2, label='Median')
            
            # 绘制标准差区间
            upper_bound = stats['mean'] + stats['std']
            lower_bound = stats['mean'] - stats['std']
            ax.fill_between(time_steps, lower_bound, upper_bound, alpha=0.3, color='gray', label='±1 STD')
            
            # 绘制四分位数区间
            ax.fill_between(time_steps, stats['q25'], stats['q75'], alpha=0.2, color='lightblue', label='IQR (25-75%)')
            
            # 设置标题和标签
            ax.set_title(f'Cluster {cluster_id} (n={stats["count"]})', fontsize=10, fontweight='bold')
            ax.set_xlabel('Time Step', fontsize=8)
            ax.set_ylabel('Value', fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=6)
            
            # 设置统一的y轴范围（基于所有聚类的全局范围）
            if idx == 0:  # 在第一个子图中计算全局范围
                all_means = np.array([stats['mean'] for _, stats in sorted_clusters])
                global_min = np.min(all_means - np.array([stats['std'] for _, stats in sorted_clusters]))
                global_max = np.max(all_means + np.array([stats['std'] for _, stats in sorted_clusters]))
                y_padding = (global_max - global_min) * 0.1
            
            ax.set_ylim(global_min - y_padding, global_max + y_padding)
        
        # 添加总标题
        fig.suptitle('K=512 Cluster Statistics (Top 20 Clusters by Sample Count)', fontsize=16, fontweight='bold')
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight', dpi=300)
        plt.close(fig)
        
        # 创建第二个图：聚类大小分布
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # 聚类样本数量分布
        cluster_ids = [k for k, _ in sorted_clusters]
        counts = [stats['count'] for _, stats in sorted_clusters]
        
        ax1.bar(range(len(cluster_ids)), counts, alpha=0.7, color='steelblue')
        ax1.set_xlabel('Cluster Rank')
        ax1.set_ylabel('Sample Count')
        ax1.set_title('Cluster Size Distribution (Top 20)')
        ax1.grid(True, alpha=0.3)
        
        # 添加聚类ID标签
        ax1.set_xticks(range(len(cluster_ids)))
        ax1.set_xticklabels([f'C{id}' for id in cluster_ids], rotation=45)
        
        # 累积分布
        cumulative_counts = np.cumsum(counts)
        total_samples = sum([stats['count'] for _, stats in cluster_stats.items()])
        cumulative_pct = cumulative_counts / total_samples * 100
        
        ax2.plot(range(len(cluster_ids)), cumulative_pct, 'ro-', linewidth=2, markersize=6)
        ax2.set_xlabel('Cluster Rank')
        ax2.set_ylabel('Cumulative Percentage (%)')
        ax2.set_title('Cumulative Sample Distribution')
        ax2.grid(True, alpha=0.3)
        ax2.set_xticks(range(len(cluster_ids)))
        ax2.set_xticklabels([f'C{id}' for id in cluster_ids], rotation=45)
        
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight', dpi=300)
        plt.close(fig)
        
        print(f"Statistics visualization saved to: {output_path}")

def create_summary_statistics(cluster_stats, output_path='k512_summary_statistics.pdf'):
    """创建汇总统计信息"""
    # 计算总体统计
    total_samples = sum([stats['count'] for stats in cluster_stats.values()])
    n_clusters_used = len(cluster_stats)
    
    # 创建汇总表格
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis('tight')
    ax.axis('off')
    
    # 准备表格数据
    table_data = []
    headers = ['Cluster ID', 'Sample Count', 'Percentage', 'Mean (avg)', 'Std (avg)', 'Min (avg)', 'Max (avg)']
    
    # 按样本数量排序，取前15个聚类
    sorted_items = sorted(cluster_stats.items(), key=lambda x: x[1]['count'], reverse=True)[:15]
    
    for cluster_id, stats in sorted_items:
        percentage = (stats['count'] / total_samples) * 100
        mean_avg = np.mean(stats['mean'])
        std_avg = np.mean(stats['std'])
        min_avg = np.mean(stats['min'])
        max_avg = np.mean(stats['max'])
        
        table_data.append([
            f"{cluster_id}",
            f"{stats['count']:,}",
            f"{percentage:.1f}%",
            f"{mean_avg:.3f}",
            f"{std_avg:.3f}",
            f"{min_avg:.3f}",
            f"{max_avg:.3f}"
        ])
    
    # 创建表格
    table = ax.table(cellText=table_data, colLabels=headers, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    
    # 设置标题
    plt.title(f'K=512 Cluster Summary Statistics (Top 15 Clusters)\nTotal Samples: {total_samples:,}, Clusters Used: {n_clusters_used}', 
              fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"Summary statistics saved to: {output_path}")

def main():
    """主函数"""
    print("=== K=512 Clustering Statistics Analysis ===")
    
    # 加载K=512模型
    kmeans_model = load_kmeans_model()
    if kmeans_model is None:
        return
    
    # 加载patched数据集
    data_files = load_patched_datasets()
    if not data_files:
        return
    
    all_cluster_labels = []
    all_data = []
    
    # 对每个数据集进行聚类分析
    for i, file_info in enumerate(data_files):
        print(f"\n--- Processing {i+1}/{len(data_files)}: {file_info['filename']} ---")
        
        data = file_info['data']
        print(f"Data shape: {data.shape}")
        
        # 限制样本数量以避免内存问题
        max_samples = 5000
        if data.shape[0] > max_samples:
            # 随机采样
            indices = np.random.choice(data.shape[0], max_samples, replace=False)
            data_sample = data[indices]
            print(f"Sampled {max_samples} samples from {data.shape[0]} total")
        else:
            data_sample = data
        
        # 使用KNN进行聚类预测
        cluster_labels, confidence_scores = predict_clusters_with_knn(data_sample, kmeans_model)
        
        if cluster_labels is not None:
            all_cluster_labels.extend(cluster_labels)
            all_data.extend(data_sample)
            
            print(f"Successfully classified {len(cluster_labels)} samples")
        else:
            print(f"Failed to classify samples from {file_info['filename']}")
    
    if not all_cluster_labels:
        print("No data was successfully classified")
        return
    
    # 转换为numpy数组
    all_data = np.array(all_data)
    all_cluster_labels = np.array(all_cluster_labels)
    
    print(f"\nTotal samples classified: {len(all_cluster_labels)}")
    print(f"Data shape: {all_data.shape}")
    print(f"Unique clusters: {np.unique(all_cluster_labels)}")
    
    # 计算聚类统计信息
    cluster_stats = calculate_cluster_statistics(all_data, all_cluster_labels, n_clusters=512)
    
    # 可视化统计信息
    visualize_cluster_statistics(cluster_stats, window_size=32, 
                                output_path='k512_patched_datasets_statistics.pdf')
    
    # 创建汇总统计
    create_summary_statistics(cluster_stats, output_path='k512_patched_datasets_summary.pdf')
    
    print("\n=== Analysis Complete ===")
    print(f"Processed {len(data_files)} datasets")
    print(f"Total samples: {len(all_cluster_labels):,}")
    print(f"Clusters with data: {len(cluster_stats)}")
    print(f"Output files: k512_patched_datasets_statistics.pdf, k512_patched_datasets_summary.pdf")

if __name__ == "__main__":
    main()