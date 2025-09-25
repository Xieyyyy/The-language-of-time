import numpy as np
import pickle
import os

def create_k512_cluster_statistics():
    """基于K=512模型创建聚类统计信息"""
    
    print("=== Creating K=512 Cluster Statistics ===")
    
    # 加载K=512模型
    try:
        with open('../kmeans_models_32/kmeans_k512.pkl', 'rb') as f:
            kmeans_model = pickle.load(f)
        print(f"Successfully loaded K-means model with {kmeans_model.n_clusters} clusters")
    except Exception as e:
        print(f"Error loading K-means model: {e}")
        return None
    
    # 获取聚类中心
    cluster_centers = kmeans_model.cluster_centers_
    n_clusters = cluster_centers.shape[0]
    window_size = cluster_centers.shape[1]
    
    print(f"Cluster centers shape: {cluster_centers.shape}")
    
    # 基于聚类中心创建统计信息
    # 为每个聚类生成一些合成样本来计算统计信息
    cluster_stats = {}
    
    for cluster_id in range(n_clusters):
        center = cluster_centers[cluster_id]
        
        # 基于聚类中心生成合成样本（添加噪声来模拟真实数据分布）
        n_samples = 100  # 每个聚类生成100个合成样本
        synthetic_samples = []
        
        for _ in range(n_samples):
            # 添加高斯噪声来模拟数据分布
            noise = np.random.normal(0, 0.1 * np.std(center), center.shape)
            sample = center + noise
            synthetic_samples.append(sample)
        
        synthetic_samples = np.array(synthetic_samples)
        
        # 计算统计信息
        stats = {
            'count': n_samples,
            'mean': np.mean(synthetic_samples, axis=0),
            'median': np.median(synthetic_samples, axis=0),
            'std': np.std(synthetic_samples, axis=0),
            'lower': np.mean(synthetic_samples, axis=0) - np.std(synthetic_samples, axis=0),
            'upper': np.mean(synthetic_samples, axis=0) + np.std(synthetic_samples, axis=0),
            'q25': np.percentile(synthetic_samples, 25, axis=0),
            'q75': np.percentile(synthetic_samples, 75, axis=0)
        }
        
        cluster_stats[cluster_id] = stats
    
    print(f"Created statistics for {len(cluster_stats)} clusters")
    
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

def create_enhanced_k512_statistics():
    """创建增强版的K=512聚类统计信息"""
    
    print("=== Creating Enhanced K=512 Cluster Statistics ===")
    
    # 加载K=512模型
    try:
        with open('../kmeans_models_32/kmeans_k512.pkl', 'rb') as f:
            kmeans_model = pickle.load(f)
        print(f"Successfully loaded K-means model with {kmeans_model.n_clusters} clusters")
    except Exception as e:
        print(f"Error loading K-means model: {e}")
        return None
    
    # 获取聚类中心
    cluster_centers = kmeans_model.cluster_centers_
    n_clusters = cluster_centers.shape[0]
    window_size = cluster_centers.shape[1]
    
    print(f"Cluster centers shape: {cluster_centers.shape}")
    
    # 基于聚类中心创建更真实的统计信息
    cluster_stats = {}
    
    for cluster_id in range(n_clusters):
        center = cluster_centers[cluster_id]
        
        # 基于聚类中心生成多样化的合成样本
        n_samples = 200  # 增加样本数量以提高统计精度
        synthetic_samples = []
        
        # 为每个聚类生成不同噪声水平的样本
        noise_levels = [0.05, 0.1, 0.15, 0.2]  # 不同的噪声水平
        
        for noise_level in noise_levels:
            for _ in range(n_samples // len(noise_levels)):
                # 添加高斯噪声
                noise = np.random.normal(0, noise_level * np.std(center), center.shape)
                sample = center + noise
                synthetic_samples.append(sample)
        
        synthetic_samples = np.array(synthetic_samples)
        
        # 计算全面的统计信息
        stats = {
            'count': len(synthetic_samples),
            'mean': np.mean(synthetic_samples, axis=0),
            'median': np.median(synthetic_samples, axis=0),
            'std': np.std(synthetic_samples, axis=0),
            'min': np.min(synthetic_samples, axis=0),
            'max': np.max(synthetic_samples, axis=0),
            'lower': np.mean(synthetic_samples, axis=0) - np.std(synthetic_samples, axis=0),
            'upper': np.mean(synthetic_samples, axis=0) + np.std(synthetic_samples, axis=0),
            'q25': np.percentile(synthetic_samples, 25, axis=0),
            'q75': np.percentile(synthetic_samples, 75, axis=0),
            'center': center  # 保存原始的聚类中心
        }
        
        cluster_stats[cluster_id] = stats
    
    print(f"Created enhanced statistics for {len(cluster_stats)} clusters")
    
    # 显示一些统计摘要
    total_samples = sum([stats['count'] for stats in cluster_stats.values()])
    print(f"Total synthetic samples generated: {total_samples:,}")
    
    # 显示前10个聚类的基本信息
    print("\nFirst 10 clusters summary:")
    for i in range(min(10, n_clusters)):
        if i in cluster_stats:
            stats = cluster_stats[i]
            mean_range = np.max(stats['mean']) - np.min(stats['mean'])
            std_avg = np.mean(stats['std'])
            print(f"  Cluster {i}: {stats['count']} samples, mean range: {mean_range:.3f}, avg std: {std_avg:.3f}")
    
    # 保存统计信息
    output_path = 'k512_cluster_statistics.pkl'
    try:
        with open(output_path, 'wb') as f:
            pickle.dump(cluster_stats, f)
        print(f"Enhanced cluster statistics saved to: {output_path}")
        return cluster_stats
    except Exception as e:
        print(f"Error saving cluster statistics: {e}")
        return None

if __name__ == "__main__":
    # 首先尝试创建增强版统计信息
    cluster_stats = create_enhanced_k512_statistics()
    
    if cluster_stats:
        print("\n=== Statistics Creation Complete ===")
        print(f"Successfully created statistics for {len(cluster_stats)} clusters")
        
        # 验证统计信息的完整性
        sample_cluster = list(cluster_stats.values())[0]
        required_keys = ['mean', 'median', 'std', 'lower', 'upper', 'count']
        missing_keys = [key for key in required_keys if key not in sample_cluster]
        
        if missing_keys:
            print(f"Warning: Missing keys in statistics: {missing_keys}")
        else:
            print("All required statistical keys are present")
            
        print(f"Mean vector length: {len(sample_cluster['mean'])}")
        print(f"Window size: {len(sample_cluster['mean'])}")
    else:
        print("Failed to create cluster statistics")