"""
类簇转移行为可视化分析
对32个类簇的转移行为进行全面的可视化分析
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from collections import Counter, defaultdict
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class ClusterTransitionAnalyzer:
    """类簇转移行为分析器"""
    
    def __init__(self, k=32, window_size=32):
        self.k = k
        self.window_size = window_size
        # 获取项目根目录路径
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        self.models_dir = os.path.join(project_root, f'kmeans_models_{window_size}')
        self.datasets_dir = os.path.join(project_root, f'patched_datasets_{window_size}')
        self.transition_matrices = {}
        self.cluster_sequences = {}
        
    def load_models_and_data(self):
        """加载训练好的模型和数据"""
        print(f"加载 K={self.k} 的模型和数据...")
        
        if not os.path.exists(self.models_dir):
            raise FileNotFoundError(f"模型目录不存在: {self.models_dir}")
        
        # 检查模型文件是否存在
        model_path = os.path.join(self.models_dir, f'kmeans_k{self.k}.pkl')
        if not os.path.exists(model_path):
            print(f"未找到模型文件: {model_path}")
            return
        
        # 加载模型
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
            print(f"已加载模型: kmeans_k{self.k}.pkl")
        
        # 处理所有数据集文件
        for file in os.listdir(self.datasets_dir):
            if file.endswith('.npy'):
                dataset_name = file.replace('.npy', '')
                
                try:
                    # 加载数据
                    data_path = os.path.join(self.datasets_dir, file)
                    data = np.load(data_path)
                    
                    print(f"  处理 {dataset_name}: 原始形状 {data.shape}")
                    
                    # 重塑数据以适应模型输入
                    if len(data.shape) == 3:
                        data = data.reshape(data.shape[0], -1)
                    elif len(data.shape) == 2:
                        pass  # 已经是正确形状
                    else:
                        print(f"    跳过 {dataset_name}: 不支持的数据形状 {data.shape}")
                        continue
                    
                    # 预测类簇
                    labels = model.predict(data)
                    self.cluster_sequences[dataset_name] = labels
                    
                    print(f"  已处理 {dataset_name}: {len(labels)} 个样本")
                    
                except Exception as e:
                    print(f"  处理 {dataset_name} 时出错: {e}")
                    continue
    
    def compute_transition_matrices(self):
        """计算转移矩阵"""
        print("计算转移矩阵...")
        
        for dataset_name, sequence in self.cluster_sequences.items():
            transition_matrix = np.zeros((self.k, self.k))
            
            for i in range(len(sequence) - 1):
                current_cluster = sequence[i]
                next_cluster = sequence[i + 1]
                transition_matrix[current_cluster, next_cluster] += 1
            
            # 归一化为概率矩阵
            row_sums = transition_matrix.sum(axis=1)
            row_sums[row_sums == 0] = 1  # 避免除零
            transition_matrix = transition_matrix / row_sums[:, np.newaxis]
            
            self.transition_matrices[dataset_name] = transition_matrix
    
    def visualize_single_transition_matrix(self, dataset_name, save_path=None):
        """可视化单个数据集的转移矩阵"""
        if dataset_name not in self.transition_matrices:
            print(f"数据集 {dataset_name} 的转移矩阵不存在")
            return
        
        matrix = self.transition_matrices[dataset_name]
        
        plt.figure(figsize=(12, 10))
        
        # 使用热力图
        mask = matrix == 0
        sns.heatmap(matrix, 
                   annot=False, 
                   cmap='viridis', 
                   mask=mask,
                   square=True,
                   cbar_kws={'label': '转移概率'})
        
        plt.title(f'{dataset_name} - 类簇转移矩阵 (K={self.k})', fontsize=16, pad=20)
        plt.xlabel('目标类簇', fontsize=14)
        plt.ylabel('源类簇', fontsize=14)
        
        # 添加网格
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def visualize_aggregated_transition_matrix(self, save_path=None):
        """可视化聚合的转移矩阵（所有数据集的平均）"""
        if not self.transition_matrices:
            print("没有转移矩阵数据")
            return
        
        # 计算所有数据集转移矩阵的平均值
        all_matrices = list(self.transition_matrices.values())
        aggregated_matrix = np.mean(all_matrices, axis=0)
        
        plt.figure(figsize=(14, 12))
        
        # 使用热力图
        mask = aggregated_matrix < 0.001  # 过滤掉非常小的值
        im = plt.imshow(aggregated_matrix, cmap='viridis', interpolation='nearest')
        
        # 添加颜色条
        cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
        cbar.set_label('平均转移概率', fontsize=14)
        
        plt.title(f'聚合类簇转移矩阵 (K={self.k}, 平均 {len(all_matrices)} 个数据集)', 
                 fontsize=16, pad=20)
        plt.xlabel('目标类簇', fontsize=14)
        plt.ylabel('源类簇', fontsize=14)
        
        # 设置坐标轴
        plt.xticks(range(0, self.k, 4), range(0, self.k, 4))
        plt.yticks(range(0, self.k, 4), range(0, self.k, 4))
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return aggregated_matrix
    
    def analyze_transition_patterns(self):
        """分析转移模式"""
        print("\n=== 转移模式分析 ===")
        
        if not self.transition_matrices:
            print("没有转移矩阵数据")
            return
        
        all_matrices = list(self.transition_matrices.values())
        aggregated_matrix = np.mean(all_matrices, axis=0)
        
        # 1. 自转移概率（对角线元素）
        self_transitions = np.diag(aggregated_matrix)
        print(f"平均自转移概率: {np.mean(self_transitions):.4f}")
        print(f"最高自转移概率: {np.max(self_transitions):.4f} (类簇 {np.argmax(self_transitions)})")
        print(f"最低自转移概率: {np.min(self_transitions):.4f} (类簇 {np.argmin(self_transitions)})")
        
        # 2. 最常见的转移
        non_diag_mask = ~np.eye(self.k, dtype=bool)
        non_diag_transitions = aggregated_matrix[non_diag_mask]
        top_transitions_idx = np.argsort(non_diag_transitions)[-10:]
        
        print(f"\n前10个最常见的非自转移:")
        for idx in reversed(top_transitions_idx):
            # 将一维索引转换为二维坐标
            flat_indices = np.where(non_diag_mask.flatten())[0]
            original_idx = flat_indices[idx]
            i, j = divmod(original_idx, self.k)
            prob = aggregated_matrix[i, j]
            print(f"  {i} -> {j}: {prob:.4f}")
        
        # 3. 转移多样性
        transition_entropy = []
        for i in range(self.k):
            row = aggregated_matrix[i]
            row = row[row > 0]  # 只考虑非零概率
            if len(row) > 1:
                entropy = -np.sum(row * np.log2(row))
                transition_entropy.append(entropy)
            else:
                transition_entropy.append(0)
        
        print(f"\n平均转移熵: {np.mean(transition_entropy):.4f}")
        print(f"最高转移熵: {np.max(transition_entropy):.4f} (类簇 {np.argmax(transition_entropy)})")
        print(f"最低转移熵: {np.min(transition_entropy):.4f} (类簇 {np.argmin(transition_entropy)})")
        
        return {
            'self_transitions': self_transitions,
            'transition_entropy': transition_entropy,
            'aggregated_matrix': aggregated_matrix
        }
    
    def create_transition_network_graph(self, threshold=0.05, save_path=None):
        """创建转移网络的简化可视化"""
        if not self.transition_matrices:
            print("没有转移矩阵数据")
            return
        
        aggregated_matrix = np.mean(list(self.transition_matrices.values()), axis=0)
        
        plt.figure(figsize=(16, 12))
        
        # 创建一个圆形布局来表示节点
        angles = np.linspace(0, 2*np.pi, self.k, endpoint=False)
        positions = {}
        for i in range(self.k):
            positions[i] = (np.cos(angles[i]), np.sin(angles[i]))
        
        # 计算自转移概率（节点大小）
        self_transitions = np.diag(aggregated_matrix)
        
        # 绘制节点
        for i in range(self.k):
            x, y = positions[i]
            size = 100 + 1000 * self_transitions[i]
            color = plt.cm.Reds(self_transitions[i])
            plt.scatter(x, y, s=size, c=[color], alpha=0.8, edgecolor='black', linewidth=1)
            plt.text(x, y, str(i), ha='center', va='center', fontsize=8, fontweight='bold')
        
        # 绘制边（转移关系）
        edge_count = 0
        for i in range(self.k):
            for j in range(self.k):
                if i != j and aggregated_matrix[i, j] > threshold:
                    x1, y1 = positions[i]
                    x2, y2 = positions[j]
                    
                    # 计算箭头的宽度
                    width = aggregated_matrix[i, j] * 5
                    
                    # 绘制箭头
                    plt.annotate('', xy=(x2*0.8, y2*0.8), xytext=(x1*0.8, y1*0.8),
                               arrowprops=dict(arrowstyle='->', lw=width, alpha=0.6, color='gray'))
                    edge_count += 1
        
        plt.title(f'类簇转移网络简图 (K={self.k}, 阈值={threshold})', fontsize=16, pad=20)
        plt.text(0.02, 0.98, f'节点大小: 自转移概率\n箭头宽度: 转移概率\n边数量: {edge_count}', 
                transform=plt.gca().transAxes, fontsize=12, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.xlim(-1.5, 1.5)
        plt.ylim(-1.5, 1.5)
        plt.axis('off')
        plt.gca().set_aspect('equal')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return edge_count
    
    def compare_datasets_transitions(self, save_path=None):
        """比较不同数据集的转移行为"""
        if len(self.transition_matrices) < 2:
            print("需要至少2个数据集进行比较")
            return
        
        # 计算数据集间的转移矩阵相似性
        datasets = list(self.transition_matrices.keys())
        n_datasets = len(datasets)
        similarity_matrix = np.zeros((n_datasets, n_datasets))
        
        for i, dataset1 in enumerate(datasets):
            for j, dataset2 in enumerate(datasets):
                matrix1 = self.transition_matrices[dataset1].flatten()
                matrix2 = self.transition_matrices[dataset2].flatten()
                
                # 使用余弦相似度
                dot_product = np.dot(matrix1, matrix2)
                norm1 = np.linalg.norm(matrix1)
                norm2 = np.linalg.norm(matrix2)
                
                if norm1 > 0 and norm2 > 0:
                    similarity = dot_product / (norm1 * norm2)
                else:
                    similarity = 0
                
                similarity_matrix[i, j] = similarity
        
        plt.figure(figsize=(12, 10))
        
        # 创建热力图
        im = plt.imshow(similarity_matrix, cmap='viridis', vmin=0, vmax=1)
        
        # 添加数值标注
        for i in range(n_datasets):
            for j in range(n_datasets):
                plt.text(j, i, f'{similarity_matrix[i, j]:.3f}',
                        ha="center", va="center", color="white", fontsize=8)
        
        plt.colorbar(im, label='余弦相似度')
        plt.title(f'数据集转移矩阵相似性比较 (K={self.k})', fontsize=16, pad=20)
        
        # 设置坐标轴标签
        plt.xticks(range(n_datasets), datasets, rotation=45, ha='right')
        plt.yticks(range(n_datasets), datasets)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return similarity_matrix, datasets
    
    def visualize_transition_statistics(self, save_path=None):
        """可视化转移统计信息"""
        if not self.transition_matrices:
            print("没有转移矩阵数据")
            return
        
        analysis_results = self.analyze_transition_patterns()
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'类簇转移统计分析 (K={self.k})', fontsize=16)
        
        # 1. 自转移概率分布
        ax1 = axes[0, 0]
        ax1.bar(range(self.k), analysis_results['self_transitions'])
        ax1.set_title('自转移概率分布')
        ax1.set_xlabel('类簇ID')
        ax1.set_ylabel('自转移概率')
        ax1.grid(True, alpha=0.3)
        
        # 2. 转移熵分布
        ax2 = axes[0, 1]
        ax2.bar(range(self.k), analysis_results['transition_entropy'])
        ax2.set_title('转移熵分布')
        ax2.set_xlabel('类簇ID')
        ax2.set_ylabel('转移熵')
        ax2.grid(True, alpha=0.3)
        
        # 3. 自转移概率直方图
        ax3 = axes[1, 0]
        ax3.hist(analysis_results['self_transitions'], bins=20, alpha=0.7, edgecolor='black')
        ax3.set_title('自转移概率分布直方图')
        ax3.set_xlabel('自转移概率')
        ax3.set_ylabel('频数')
        ax3.grid(True, alpha=0.3)
        
        # 4. 转移熵直方图
        ax4 = axes[1, 1]
        ax4.hist(analysis_results['transition_entropy'], bins=20, alpha=0.7, edgecolor='black')
        ax4.set_title('转移熵分布直方图')
        ax4.set_xlabel('转移熵')
        ax4.set_ylabel('频数')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def run_complete_analysis(self):
        """运行完整的转移分析"""
        print("开始完整的类簇转移分析...")
        
        # 1. 加载数据
        self.load_models_and_data()
        
        if not self.cluster_sequences:
            print("没有找到可用的数据")
            return
        
        # 2. 计算转移矩阵
        self.compute_transition_matrices()
        
        # 3. 聚合转移矩阵可视化
        print("\n生成聚合转移矩阵...")
        self.visualize_aggregated_transition_matrix(
            save_path=f'aggregated_transition_matrix_k{self.k}.png'
        )
        
        # 4. 转移模式分析
        self.analyze_transition_patterns()
        
        # 5. 转移网络图
        print("\n生成转移网络图...")
        self.create_transition_network_graph(
            threshold=0.05,
            save_path=f'transition_network_k{self.k}.png'
        )
        
        # 6. 数据集比较
        if len(self.transition_matrices) > 1:
            print("\n生成数据集比较...")
            self.compare_datasets_transitions(
                save_path=f'datasets_comparison_k{self.k}.png'
            )
        
        # 7. 统计信息可视化
        print("\n生成统计信息可视化...")
        self.visualize_transition_statistics(
            save_path=f'transition_statistics_k{self.k}.png'
        )
        
        # 8. 为每个数据集生成单独的转移矩阵（可选，只生成前5个）
        print("\n生成单个数据集转移矩阵...")
        for i, dataset_name in enumerate(list(self.transition_matrices.keys())[:5]):
            self.visualize_single_transition_matrix(
                dataset_name,
                save_path=f'{dataset_name}_transition_matrix_k{self.k}.png'
            )
        
        print(f"\n分析完成！结果已保存到当前目录")


def main():
    """主函数"""
    print("=== 类簇转移行为可视化分析 ===")
    
    # 分析32个类簇的转移行为
    analyzer = ClusterTransitionAnalyzer(k=32, window_size=32)
    
    try:
        analyzer.run_complete_analysis()
    except Exception as e:
        print(f"分析过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()