import pickle
import numpy as np

def check_cluster_statistics():
    """检查聚类统计信息的正确性"""
    
    try:
        with open('k512_cluster_statistics.pkl', 'rb') as f:
            cluster_stats = pickle.load(f)
        
        print("=== Checking Cluster Statistics ===")
        print(f"Total clusters: {len(cluster_stats)}")
        
        # 检查几个聚类的详细统计信息
        sample_clusters = [0, 1, 28, 435, 81]  # 包括一些实际分析中用到的聚类
        
        for cluster_id in sample_clusters:
            if cluster_id in cluster_stats:
                stats = cluster_stats[cluster_id]
                print(f"\n--- Cluster {cluster_id} ---")
                print(f"Sample count: {stats['count']}")
                
                mean = stats['mean']
                median = stats['median']
                std = stats['std']
                
                # 检查均值和中位数是否相同
                mean_median_diff = np.abs(mean - median)
                max_diff = np.max(mean_median_diff)
                avg_diff = np.mean(mean_median_diff)
                
                print(f"Max difference between mean and median: {max_diff:.6f}")
                print(f"Average difference between mean and median: {avg_diff:.6f}")
                
                # 检查标准差区间
                lower = stats['lower']
                upper = stats['upper']
                
                expected_lower = mean - std
                expected_upper = mean + std
                
                lower_diff = np.abs(lower - expected_lower)
                upper_diff = np.abs(upper - expected_upper)
                
                print(f"Max lower bound difference: {np.max(lower_diff):.6f}")
                print(f"Max upper bound difference: {np.max(upper_diff):.6f}")
                
                # 显示前5个时间点的具体数值
                print(f"First 5 time points:")
                for i in range(min(5, len(mean))):
                    print(f"  t{i}: mean={mean[i]:.4f}, median={median[i]:.4f}, std={std[i]:.4f}")
                    print(f"       lower={lower[i]:.4f}, upper={upper[i]:.4f}")
                    
            else:
                print(f"Cluster {cluster_id} not found in statistics")
        
        # 检查整体统计
        print(f"\n=== Overall Statistics ===")
        all_means = np.array([stats['mean'] for stats in cluster_stats.values()])
        all_medians = np.array([stats['median'] for stats in cluster_stats.values()])
        all_stds = np.array([stats['std'] for stats in cluster_stats.values()])
        
        global_mean_median_diff = np.mean(np.abs(all_means - all_medians))
        print(f"Global average difference between mean and median: {global_mean_median_diff:.6f}")
        
        # 检查是否有完全相同的均值和中位数
        identical_clusters = []
        for cluster_id, stats in cluster_stats.items():
            if np.allclose(stats['mean'], stats['median'], rtol=1e-10, atol=1e-10):
                identical_clusters.append(cluster_id)
        
        print(f"Clusters with identical mean and median: {len(identical_clusters)}")
        if len(identical_clusters) < 10:
            print(f"Cluster IDs: {identical_clusters}")
        
    except Exception as e:
        print(f"Error loading cluster statistics: {e}")

if __name__ == "__main__":
    check_cluster_statistics()