import pickle

def check_original_cluster_statistics():
    """检查原始聚类统计信息的结构和内容"""
    
    try:
        with open('cluster_pattern_stats.pkl', 'rb') as f:
            stats_data = pickle.load(f)
        
        print("=== Original Cluster Statistics Structure ===")
        print(f"Top level keys: {list(stats_data.keys())}")
        
        if 'cluster_stats' in stats_data:
            cluster_stats = stats_data['cluster_stats']
            print(f"Number of clusters: {len(cluster_stats)}")
            
            # 检查第一个聚类的结构
            if len(cluster_stats) > 0:
                first_cluster_id = list(cluster_stats.keys())[0]
                first_cluster = cluster_stats[first_cluster_id]
                
                print(f"\nFirst cluster (ID: {first_cluster_id}) structure:")
                print(f"Keys: {list(first_cluster.keys())}")
                
                # 显示具体内容
                for key, value in first_cluster.items():
                    if hasattr(value, 'shape'):
                        print(f"  {key}: shape {value.shape}, type {type(value)}")
                    elif hasattr(value, '__len__'):
                        print(f"  {key}: length {len(value)}, type {type(value)}")
                    else:
                        print(f"  {key}: {value}, type {type(value)}")
                
                # 检查均值和中位数是否相同
                if 'mean' in first_cluster and 'median' in first_cluster:
                    mean = first_cluster['mean']
                    median = first_cluster['median']
                    diff = abs(mean - median)
                    print(f"\nMean vs Median difference (first 5 points): {diff[:5]}")
                    print(f"Max difference: {max(diff)}")
                    print(f"Average difference: {sum(diff)/len(diff)}")
                
                # 检查标准差区间
                if 'lower' in first_cluster and 'upper' in first_cluster and 'mean' in first_cluster and 'std' in first_cluster:
                    expected_lower = first_cluster['mean'] - first_cluster['std']
                    expected_upper = first_cluster['mean'] + first_cluster['std']
                    
                    actual_lower = first_cluster['lower']
                    actual_upper = first_cluster['upper']
                    
                    lower_diff = abs(actual_lower - expected_lower)
                    upper_diff = abs(actual_upper - expected_upper)
                    
                    print(f"\nStandard deviation interval check:")
                    print(f"Expected vs actual lower bound max diff: {max(lower_diff)}")
                    print(f"Expected vs actual upper bound max diff: {max(upper_diff)}")
            
            # 检查聚类ID范围
            cluster_ids = list(cluster_stats.keys())
            print(f"\nCluster ID range: {min(cluster_ids)} to {max(cluster_ids)}")
            print(f"Sample cluster IDs: {cluster_ids[:10]}")
            
            # 检查样本数量分布
            counts = [stats['count'] for stats in cluster_stats.values()]
            print(f"\nSample count statistics:")
            print(f"Min count: {min(counts)}")
            print(f"Max count: {max(counts)}")
            print(f"Average count: {sum(counts)/len(counts):.1f}")
            
        else:
            print("No 'cluster_stats' key found in stats data")
            print("Available keys:", list(stats_data.keys()))
            
    except Exception as e:
        print(f"Error loading cluster statistics: {e}")

if __name__ == "__main__":
    check_original_cluster_statistics()