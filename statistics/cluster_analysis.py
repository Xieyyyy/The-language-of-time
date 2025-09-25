import os
import numpy as np
import pickle
import random
from tqdm import tqdm

def process_datasets():
    # 设置路径
    patched_datasets_path = "../patched_datasets_32_reshaped"
    kmeans_models_path = "../kmeans_models_32"
    output_path = "."
    
    # 加载kmeans模型
    kmeans_model_path = os.path.join(kmeans_models_path, "kmeans_k32.pkl")
    with open(kmeans_model_path, 'rb') as f:
        kmeans = pickle.load(f)
    
    print(f"Loaded KMeans model with {kmeans.n_clusters} clusters")
    
    # 获取所有数据集文件
    dataset_files = [f for f in os.listdir(patched_datasets_path) if f.endswith('.npy')]
    
    results = {}
    
    for dataset_file in tqdm(dataset_files, desc="Processing datasets"):
        dataset_name = dataset_file.replace('.npy', '')
        dataset_path = os.path.join(patched_datasets_path, dataset_file)
        
        # 加载数据集
        data = np.load(dataset_path)
        
        # 随机抽取50000条数据
        if len(data) > 50000:
            sampled_indices = random.sample(range(len(data)), 50000)
            sampled_data = data[sampled_indices]
        else:
            sampled_data = data
            print(f"Warning: {dataset_name} has only {len(data)} samples, using all data")
        
        # 将3维数据展平为2维 (样本数, 特征数)
        if len(sampled_data.shape) == 3:
            # 展平最后两个维度
            flattened_data = sampled_data.reshape(sampled_data.shape[0], -1)
        else:
            flattened_data = sampled_data
        
        # 使用kmeans进行预测
        cluster_labels = kmeans.predict(flattened_data)
        
        # 保存结果
        results[dataset_name] = {
            'sampled_data': sampled_data,
            'flattened_data': flattened_data,
            'cluster_labels': cluster_labels,
            'cluster_counts': np.bincount(cluster_labels, minlength=kmeans.n_clusters)
        }
        
        print(f"Processed {dataset_name}: {len(sampled_data)} samples")
    
    # 保存所有结果
    output_file = os.path.join(output_path, "cluster_analysis_results.pkl")
    with open(output_file, 'wb') as f:
        pickle.dump(results, f)
    
    print(f"All results saved to {output_file}")
    
    # 打印每个数据集的cluster分布统计
    print("\nCluster distribution summary:")
    for dataset_name, result in results.items():
        print(f"\n{dataset_name}:")
        print(f"  Total samples: {len(result['sampled_data'])}")
        print(f"  Cluster counts: {result['cluster_counts']}")
    
    return results

if __name__ == "__main__":
    results = process_datasets()