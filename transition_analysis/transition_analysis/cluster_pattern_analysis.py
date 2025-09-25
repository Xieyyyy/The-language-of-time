import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import random
from collections import defaultdict
from tqdm import tqdm

def load_kmeans_model(model_path):
    """加载预训练的kmeans模型"""
    print(f"加载kmeans模型: {model_path}")
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    print(f"模型加载完成，聚类数: {model.n_clusters}")
    return model

def sample_from_datasets(data_dir, n_samples=30000, random_seed=42):
    """从所有数据集中采样"""
    random.seed(random_seed)
    np.random.seed(random_seed)
    
    data_dir = Path(data_dir)
    dataset_files = list(data_dir.glob('*.npy'))
    
    print(f"找到 {len(dataset_files)} 个数据集")
    
    all_samples = []
    dataset_info = []
    
    for file_path in tqdm(dataset_files, desc="加载数据集"):
        print(f"\n处理 {file_path.name}...")
        data = np.load(file_path)
        print(f"  原始形状: {data.shape}")
        
        # 随机采样
        if len(data) >= n_samples:
            indices = random.sample(range(len(data)), n_samples)
            sampled_data = data[indices]
            print(f"  采样 {n_samples} 条")
        else:
            sampled_data = data
            print(f"  数据不足，使用全部 {len(data)} 条")
        
        # 将 (batch, 32, 1) 重塑为 (batch, 32) 以便kmeans预测
        reshaped_data = sampled_data.reshape(len(sampled_data), -1)
        all_samples.append(reshaped_data)
        
        dataset_info.append({
            'name': file_path.stem,
            'original_size': len(data),
            'sampled_size': len(sampled_data),
            'start_idx': len(all_samples) - 1 if len(all_samples) == 1 else sum(len(s) for s in all_samples[:-1])
        })
    
    # 合并所有采样数据
    combined_data = np.concatenate(all_samples, axis=0)
    print(f"\n合并数据形状: {combined_data.shape}")
    
    return combined_data, dataset_info

def predict_clusters(data, model):
    """使用kmeans模型预测聚类"""
    print("预测聚类标签...")
    cluster_labels = model.predict(data)
    print(f"预测完成，聚类范围: {cluster_labels.min()} - {cluster_labels.max()}")
    return cluster_labels

def calculate_cluster_statistics(data, labels, n_clusters):
    """计算每个聚类的统计信息"""
    print("计算聚类统计信息...")
    
    cluster_stats = {}
    
    for cluster_id in tqdm(range(n_clusters), desc="计算聚类统计"):
        # 获取属于当前聚类的所有样本
        cluster_mask = labels == cluster_id
        cluster_samples = data[cluster_mask]
        
        if len(cluster_samples) > 0:
            # 重塑回 (n_samples, 32) 形状用于分析
            if cluster_samples.ndim == 2:
                cluster_samples_2d = cluster_samples
            else:
                cluster_samples_2d = cluster_samples.reshape(len(cluster_samples), -1)
            
            # 计算均值和标准差
            mean_curve = np.mean(cluster_samples_2d, axis=0)
            std_curve = np.std(cluster_samples_2d, axis=0)
            
            cluster_stats[cluster_id] = {
                'count': len(cluster_samples),
                'mean': mean_curve,
                'std': std_curve,
                'upper': mean_curve + std_curve,
                'lower': mean_curve - std_curve
            }
        else:
            # 空聚类
            cluster_stats[cluster_id] = {
                'count': 0,
                'mean': None,
                'std': None,
                'upper': None,
                'lower': None
            }
    
    return cluster_stats

def create_cluster_visualization(cluster_stats, save_path=None):
    """创建聚类可视化图"""
    print("创建可视化...")
    
    # 过滤掉空聚类
    non_empty_clusters = {k: v for k, v in cluster_stats.items() if v['count'] > 0}
    n_clusters = len(non_empty_clusters)
    
    print(f"非空聚类数: {n_clusters}")
    
    # 计算子图布局
    cols = 8  # 每行8个子图
    rows = (n_clusters + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(20, 3*rows))
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    # 颜色映射
    colors = plt.cm.tab20(np.linspace(0, 1, 20))
    
    plot_idx = 0
    for cluster_id, stats in sorted(non_empty_clusters.items()):
        row = plot_idx // cols
        col = plot_idx % cols
        ax = axes[row, col] if rows > 1 else axes[col]
        
        # 时间步长
        time_steps = np.arange(len(stats['mean']))
        
        # 绘制均值曲线
        color = colors[cluster_id % len(colors)]
        ax.plot(time_steps, stats['mean'], color=color, linewidth=2, label='Mean')
        
        # 绘制置信区间 (均值 ± 标准差)
        ax.fill_between(time_steps, stats['lower'], stats['upper'], 
                       color=color, alpha=0.3, label='±1 Std')
        
        # 计算频率百分比和排名
        total_samples = sum(s['count'] for s in cluster_stats.values() if s['count'] > 0)
        frequency_pct = (stats['count'] / total_samples) * 100
        
        # 计算排名（按样本数量降序排序）
        all_counts = [(cid, s['count']) for cid, s in cluster_stats.items() if s['count'] > 0]
        all_counts.sort(key=lambda x: x[1], reverse=True)
        rank = next(i+1 for i, (cid, _) in enumerate(all_counts) if cid == cluster_id)
        
        ax.set_title(f'Cluster {cluster_id}\n({stats["count"]} samples, {frequency_pct:.1f}%)\nRank: {rank}', fontsize=10)
        ax.set_xlabel('Time Steps')
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        
        plot_idx += 1
    
    # 隐藏多余的子图
    for i in range(plot_idx, rows * cols):
        row = i // cols
        col = i % cols
        ax = axes[row, col] if rows > 1 else axes[col]
        ax.set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        # 保存PNG版本
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"PNG可视化保存到: {save_path}")
        
        # 保存PDF版本
        pdf_path = str(save_path).replace('.png', '.pdf')
        plt.savefig(pdf_path, bbox_inches='tight')
        print(f"PDF可视化保存到: {pdf_path}")
    
    plt.show()
    return fig

def create_summary_statistics(cluster_stats, dataset_info, save_path=None):
    """创建聚类摘要统计"""
    print("\n=== 聚类摘要统计 ===")
    
    non_empty_clusters = {k: v for k, v in cluster_stats.items() if v['count'] > 0}
    
    # 基本统计
    total_samples = sum(stats['count'] for stats in non_empty_clusters.values())
    avg_samples_per_cluster = total_samples / len(non_empty_clusters)
    
    print(f"总样本数: {total_samples}")
    print(f"非空聚类数: {len(non_empty_clusters)}")
    print(f"平均每个聚类样本数: {avg_samples_per_cluster:.1f}")
    
    # 聚类大小分布
    cluster_sizes = [stats['count'] for stats in non_empty_clusters.values()]
    print(f"聚类大小范围: {min(cluster_sizes)} - {max(cluster_sizes)}")
    print(f"聚类大小中位数: {np.median(cluster_sizes):.1f}")
    
    # 创建聚类大小分布图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # 聚类大小直方图
    ax1.hist(cluster_sizes, bins=20, edgecolor='black', alpha=0.7)
    ax1.set_xlabel('Cluster Size')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Distribution of Cluster Sizes')
    ax1.grid(True, alpha=0.3)
    
    # 聚类大小排序图
    sorted_sizes = sorted(cluster_sizes, reverse=True)
    ax2.plot(range(len(sorted_sizes)), sorted_sizes, 'o-', markersize=4)
    ax2.set_xlabel('Cluster Rank')
    ax2.set_ylabel('Cluster Size')
    ax2.set_title('Cluster Sizes (Sorted)')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        # 保存PNG版本
        stats_save_path = str(save_path).replace('.png', '_stats.png')
        plt.savefig(stats_save_path, dpi=300, bbox_inches='tight')
        print(f"PNG统计图保存到: {stats_save_path}")
        
        # 保存PDF版本
        stats_pdf_path = str(save_path).replace('.png', '_stats.pdf')
        plt.savefig(stats_pdf_path, bbox_inches='tight')
        print(f"PDF统计图保存到: {stats_pdf_path}")
    
    plt.show()
    
    # 保存详细统计到文件
    if save_path:
        results_path = str(save_path).replace('.png', '_results.pkl')
        results = {
            'cluster_stats': cluster_stats,
            'dataset_info': dataset_info,
            'summary': {
                'total_samples': total_samples,
                'n_clusters': len(non_empty_clusters),
                'avg_samples_per_cluster': avg_samples_per_cluster,
                'cluster_sizes': cluster_sizes
            }
        }
        with open(results_path, 'wb') as f:
            pickle.dump(results, f)
        print(f"详细结果保存到: {results_path}")

def main():
    """主函数"""
    # 设置随机种子
    random.seed(42)
    np.random.seed(42)
    
    # 路径设置
    script_dir = Path(__file__).parent
    project_root = script_dir.parent  # 项目根目录
    data_dir = project_root / "patched_datasets_32"
    model_path = project_root / "kmeans_models_32" / "kmeans_k32.pkl"
    output_path = script_dir / "cluster_pattern_analysis.png"
    
    print("=== 聚类模式分析 ===")
    
    # 1. 加载kmeans模型
    model = load_kmeans_model(model_path)
    
    # 2. 从数据集中采样
    combined_data, dataset_info = sample_from_datasets(data_dir, n_samples=30000)
    
    # 3. 预测聚类
    cluster_labels = predict_clusters(combined_data, model)
    
    # 4. 计算聚类统计
    cluster_stats = calculate_cluster_statistics(combined_data, cluster_labels, model.n_clusters)
    
    # 5. 创建可视化
    create_cluster_visualization(cluster_stats, save_path=output_path)
    
    # 6. 创建摘要统计
    create_summary_statistics(cluster_stats, dataset_info, save_path=output_path)
    
    print("\n分析完成！")

if __name__ == "__main__":
    main()