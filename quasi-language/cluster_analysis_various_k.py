import os
import numpy as np
import pickle
import random
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from tqdm import tqdm

def process_datasets_various_k():
    # 设置路径
    patched_datasets_path = os.path.join(os.getcwd(), "patched_datasets_32")
    output_path = os.path.join(os.getcwd(), "quasi-language")
    
    # 确保输出路径存在
    os.makedirs(output_path, exist_ok=True)
    
    # 获取所有数据集文件
    dataset_files = [f for f in os.listdir(patched_datasets_path) if f.endswith('.npy')]
    
    # 定义要测试的k值
    k_values = [16, 32, 64, 128, 256]
    
    # 存储所有结果
    all_results = {}
    
    for dataset_file in tqdm(dataset_files, desc="Processing datasets"):
        dataset_name = dataset_file.replace('.npy', '')
        dataset_path = os.path.join(patched_datasets_path, dataset_file)
        
        # 加载数据集
        data = np.load(dataset_path)
        
        # 随机抽取20000条数据
        if len(data) > 20000:
            sampled_indices = random.sample(range(len(data)), 20000)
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
            
        # 对每个k值进行聚类
        dataset_results = {}
        for k in k_values:
            # 训练KMeans模型
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(flattened_data)
            
            # 计算cluster分布
            cluster_counts = np.bincount(cluster_labels, minlength=k)
            
            # 保存结果
            dataset_results[k] = {
                'cluster_labels': cluster_labels,
                'cluster_counts': cluster_counts
            }
            
            print(f"Processed {dataset_name} with k={k}: {len(sampled_data)} samples")
        
        all_results[dataset_name] = {
            'sampled_data': sampled_data,
            'flattened_data': flattened_data,
            'k_results': dataset_results
        }
    
    # 保存所有结果
    output_file = os.path.join(output_path, "cluster_analysis_various_k_results.pkl")
    with open(output_file, 'wb') as f:
        pickle.dump(all_results, f)
    
    print(f"All results saved to {output_file}")
    
    return all_results

def plot_zipf_curves():
    # 加载结果
    input_file = os.path.join(os.getcwd(), "quasi-language", "cluster_analysis_various_k_results.pkl")
    with open(input_file, 'rb') as f:
        all_results = pickle.load(f)

    output_path = os.path.join(os.getcwd(), "quasi-language")

    # 定义要测试的k值
    k_values = [16, 32, 64, 128, 256]
    
    # 获取所有数据集名称
    dataset_names = list(all_results.keys())
    num_datasets = len(dataset_names)
    
    # 计算合适的子图布局
    rows = (num_datasets + 3) // 4  # 每行最多4个子图
    cols = min(4, num_datasets)
    
    # 为每个k值创建一个图表
    for k in k_values:
        plt.figure(figsize=(5 * cols, 4 * rows))
        plt.suptitle(f'Zipf Curves for k={k}', fontsize=16)
        
        # 为每个数据集绘制Zipf曲线
        for i, dataset_name in enumerate(dataset_names):
            # 获取该数据集和k值的结果
            k_result = all_results[dataset_name]['k_results'][k]
            cluster_counts = k_result['cluster_counts']
            
            # 按频率降序排列
            sorted_counts = np.sort(cluster_counts)[::-1]
            ranks = np.arange(1, len(sorted_counts) + 1)
            
            # 绘制log-log图
            plt.subplot(rows, cols, i+1)
            plt.loglog(ranks, sorted_counts, 'o-', markersize=4)
            plt.title(f'{dataset_name}')
            plt.xlabel('Rank (log scale)')
            plt.ylabel('Frequency (log scale)')
            plt.grid(True, which="both", ls="-", alpha=0.2)
            
            # 计算并显示Zipf指数
            if len(sorted_counts) > 1:
                log_ranks = np.log(ranks)
                log_counts = np.log(sorted_counts)
                slope = np.polyfit(log_ranks, log_counts, 1)[0]
                plt.text(0.05, 0.95, f'α={-slope:.3f}', transform=plt.gca().transAxes, 
                         fontsize=10, verticalalignment='top',
                         bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
        
        plt.tight_layout()
        
        # 保存图表
        output_file = os.path.join(output_path, f"zipf_curves_k{k}.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Zipf curves for k={k} saved to {output_file}")
        
        plt.close()

if __name__ == "__main__":
    # 执行聚类分析
    results = process_datasets_various_k()
    
    # 绘制Zipf曲线
    plot_zipf_curves()