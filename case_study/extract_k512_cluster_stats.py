import numpy as np
import pickle
import os

def extract_cluster_statistics_from_analysis():
    """从完整的K=512聚类分析中提取聚类统计信息"""
    
    # 重新运行聚类分析来获取统计信息
    print("=== Extracting K=512 Cluster Statistics ===")
    
    # 加载K=512模型
    try:
        with open('../kmeans_models_32/kmeans_k512.pkl', 'rb') as f:
            kmeans_model = pickle.load(f)
        print(f"Successfully loaded K-means model with {kmeans_model.n_clusters} clusters")
    except Exception as e:
        print(f"Error loading K-means model: {e}")
        return None
    
    # 由于我们需要真实的聚类统计信息，让我们从patched数据集中采样并重新分析
    data_dir = '../patched_datasets_32_reshaped/'
    
    all_cluster_labels = []
    all_data = []
    
    # 从几个代表性的数据集中采样
    representative_files = [
        'ETTh1.npy', 'ETTm1.npy', 'electricity.npy', 'traffic.npy', 'WTH.npy',
        'exchange_rate.npy', 'saugeenday_dataset.npy', 'metro.npy'
    ]
    
    print("Loading and analyzing representative datasets...")
    
    for filename in representative_files:
        file_path = os.path.join(data_dir, filename)
        if os.path.exists(file_path):
            try:
                print(f"Processing {filename}...")
                data = np.load(file_path)
                
                # 采样以避免内存问题
                max_samples = 2000
                if data.shape[0] > max_samples:
                    indices = np.random.choice(data.shape[0], max_samples, replace=False)
                    data_sample = data[indices]
                else:
                    data_sample = data
                
                print(f"  Sampled {len(data_sample)} samples from {data.shape[0]} total")
                
                # 使用K-means直接预测（而不是KNN）来获取准确的聚类标签
                n_samples = data_sample.shape[0]
                # 确保数据类型正确
                flattened_data = data_sample.reshape(n_samples, -1).astype(np.float64)
                
                # 再次确保数据类型
                cluster_labels = kmeans_model.predict(flattened_data.astype(np.float64))
                
                all_cluster_labels.extend(cluster_labels)
                all_data.extend(data_sample)
                
                print(f"  Classified {len(cluster_labels)} samples")
                
            except Exception as e:
                print(f"  Error processing {filename}: {e}")
        else:
            print(f"  File {filename} not found")
    
    if not all_cluster_labels:
        print("No data was successfully classified")
        return None
    
    # 转换为numpy数组
    all_data = np.array(all_data)
    all_cluster_labels = np.array(all_cluster_labels)
    
    print(f"\nTotal samples for statistics: {len(all_cluster_labels)}")
    print(f"Data shape: {all_data.shape}")
    print(f"Unique clusters: {len(np.unique(all_cluster_labels))}")
    
    # 计算每个聚类的统计信息
    cluster_stats = {}
    n_clusters = kmeans_model.n_clusters
    
    for cluster_id in range(n_clusters):
        # 找到属于当前聚类的所有样本
        cluster_mask = all_cluster_labels == cluster_id
        cluster_data = all_data[cluster_mask]
        
        if len(cluster_data) > 0:
            # 计算统计指标
            stats = {
                'count': len(cluster_data),
                'mean': np.mean(cluster_data, axis=0),
                'median': np.median(cluster_data, axis=0),
                'std': np.std(cluster_data, axis=0),
                'lower': np.mean(cluster_data, axis=0) - np.std(cluster_data, axis=0),
                'upper': np.mean(cluster_data, axis=0) + np.std(cluster_data, axis=0),
                'q25': np.percentile(cluster_data, 25, axis=0),
                'q75': np.percentile(cluster_data, 75, axis=0)
            }
            cluster_stats[cluster_id] = stats
    
    print(f"Calculated statistics for {len(cluster_stats)} clusters")
    
    # 保存统计信息
    output_path = 'k512_cluster_statistics.pkl'
    try:
        with open(output_path, 'wb') as f:
            pickle.dump(cluster_stats, f)
        print(f"Cluster statistics saved to: {output_path}")
        return cluster_stats
    except Exception as e:
        print(f"Error saving cluster statistics: {e}")
        return None

if __name__ == "__main__":
    cluster_stats = extract_cluster_statistics_from_analysis()
    
    if cluster_stats:
        print("\n=== Extraction Complete ===")
        print(f"Successfully extracted statistics for {len(cluster_stats)} clusters")
        
        # 显示一些统计摘要
        total_samples = sum([stats['count'] for stats in cluster_stats.values()])
        print(f"Total samples used: {total_samples:,}")
        
        # 显示前10个最大聚类的信息
        sorted_clusters = sorted(cluster_stats.items(), key=lambda x: x[1]['count'], reverse=True)[:10]
        print("\nTop 10 clusters by sample count:")
        for cluster_id, stats in sorted_clusters:
            print(f"  Cluster {cluster_id}: {stats['count']:,} samples")
    else:
        print("Failed to extract cluster statistics")