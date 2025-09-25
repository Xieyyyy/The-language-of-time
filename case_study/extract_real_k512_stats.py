import numpy as np
import pickle
import os
from sklearn.cluster import KMeans

def extract_real_k512_statistics():
    """从真实patched数据集中提取K=512聚类统计信息"""
    
    print("=== Extracting Real K=512 Cluster Statistics ===")
    
    # 加载K=512模型
    try:
        with open('../kmeans_models_32/kmeans_k512.pkl', 'rb') as f:
            kmeans_model = pickle.load(f)
        print(f"Successfully loaded K-means model with {kmeans_model.n_clusters} clusters")
    except Exception as e:
        print(f"Error loading K-means model: {e}")
        return None
    
    # 数据目录
    data_dir = '../patched_datasets_32_reshaped/'
    
    if not os.path.exists(data_dir):
        print(f"Directory {data_dir} does not exist")
        return None
    
    all_data = []
    all_labels = []
    file_process_count = 0
    
    # 从多个数据集中采样，确保覆盖各种时间序列模式
    data_files = [f for f in os.listdir(data_dir) if f.endswith('.npy')]
    data_files = data_files[:15]  # 限制文件数量以避免内存问题
    
    print(f"Processing {len(data_files)} data files...")
    
    for filename in data_files:
        file_path = os.path.join(data_dir, filename)
        
        try:
            print(f"Processing {filename}...")
            data = np.load(file_path)
            
            # 对每个文件采样合理数量的数据
            original_size = data.shape[0]
            sample_size = min(3000, original_size)  # 每个文件最多3000个样本
            
            if original_size > sample_size:
                # 随机采样
                indices = np.random.choice(original_size, sample_size, replace=False)
                data_sample = data[indices]
            else:
                data_sample = data
            
            print(f"  Original size: {original_size}, Sampled: {len(data_sample)}")
            
            # 扁平化数据用于聚类 - 确保数据类型正确
            n_samples = data_sample.shape[0]
            # 首先转换为float64，然后reshape
            flattened_data = data_sample.astype(np.float64).reshape(n_samples, -1)
            
            # 再次确保数据类型并预测
            cluster_labels = kmeans_model.predict(flattened_data.astype(np.float64))
            
            # 保存数据和标签
            all_data.append(data_sample)
            all_labels.append(cluster_labels)
            
            file_process_count += 1
            
            # 限制总数据量以避免内存问题
            if len(all_data) * 3000 > 50000:  # 总样本数限制
                print("  Reached sample limit, stopping data collection")
                break
                
        except Exception as e:
            print(f"  Error processing {filename}: {e}")
            continue
    
    if not all_data:
        print("No data was successfully processed")
        return None
    
    # 合并所有数据
    print("\nCombining all data...")
    all_data = np.concatenate(all_data, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    print(f"Total samples: {len(all_data)}")
    print(f"Data shape: {all_data.shape}")
    print(f"Unique clusters: {len(np.unique(all_labels))}")
    
    # 计算每个聚类的统计信息
    cluster_stats = {}
    n_clusters = kmeans_model.n_clusters
    
    for cluster_id in range(n_clusters):
        # 找到属于当前聚类的所有样本
        cluster_mask = all_labels == cluster_id
        cluster_data = all_data[cluster_mask]
        
        if len(cluster_data) > 0:
            print(f"  Cluster {cluster_id}: {len(cluster_data)} samples")
            
            # 计算统计指标 - 完全按照原始版本的格式
            stats = {
                'count': len(cluster_data),
                'mean': np.mean(cluster_data, axis=0),
                'median': np.median(cluster_data, axis=0),
                'std': np.std(cluster_data, axis=0),
                'q25': np.percentile(cluster_data, 25, axis=0),
                'q75': np.percentile(cluster_data, 75, axis=0),
                'lower': np.mean(cluster_data, axis=0) - np.std(cluster_data, axis=0),
                'upper': np.mean(cluster_data, axis=0) + np.std(cluster_data, axis=0)
            }
            
            cluster_stats[cluster_id] = stats
    
    print(f"\nCalculated statistics for {len(cluster_stats)} clusters")
    
    # 显示统计摘要
    if cluster_stats:
        counts = [stats['count'] for stats in cluster_stats.values()]
        print(f"Sample count statistics:")
        print(f"  Min count: {min(counts)}")
        print(f"  Max count: {max(counts)}")
        print(f"  Average count: {sum(counts)/len(counts):.1f}")
        
        # 检查均值-中位数差异
        mean_median_diffs = []
        for cluster_id, stats in cluster_stats.items():
            diff = np.abs(stats['mean'] - stats['median'])
            mean_median_diffs.append(np.mean(diff))
        
        print(f"\nMean-median difference statistics:")
        print(f"  Min avg diff: {min(mean_median_diffs):.6f}")
        print(f"  Max avg diff: {max(mean_median_diffs):.6f}")
        print(f"  Overall avg diff: {sum(mean_median_diffs)/len(mean_median_diffs):.6f}")
        
        # 显示几个聚类的详细信息
        sample_clusters = [0, 1, 28, 435, 81]  # 包括一些在随机分析中用到的聚类
        print(f"\nDetailed statistics for sample clusters:")
        for cluster_id in sample_clusters:
            if cluster_id in cluster_stats:
                stats = cluster_stats[cluster_id]
                print(f"\nCluster {cluster_id}:")
                print(f"  Count: {stats['count']}")
                mean_val = np.mean(stats['mean'])
                median_val = np.mean(stats['median'])
                std_val = np.mean(stats['std'])
                print(f"  Mean (avg): {mean_val:.4f}")
                print(f"  Median (avg): {median_val:.4f}")
                print(f"  Std (avg): {std_val:.4f}")
                print(f"  Mean-median diff (avg): {abs(mean_val - median_val):.6f}")
    
    # 保存统计信息
    output_path = 'k512_real_cluster_statistics.pkl'
    try:
        with open(output_path, 'wb') as f:
            pickle.dump(cluster_stats, f)
        print(f"\nReal cluster statistics saved to: {output_path}")
        return cluster_stats
    except Exception as e:
        print(f"Error saving cluster statistics: {e}")
        return None

if __name__ == "__main__":
    cluster_stats = extract_real_k512_statistics()
    
    if cluster_stats:
        print("\n=== Extraction Complete ===")
        print(f"Successfully extracted statistics for {len(cluster_stats)} clusters")
        print(f"Based on {len(cluster_stats)} clusters from real patched datasets")
    else:
        print("Failed to extract cluster statistics")