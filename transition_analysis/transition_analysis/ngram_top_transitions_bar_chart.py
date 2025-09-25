import numpy as np
import pickle
import matplotlib.pyplot as plt
from pathlib import Path

def load_ngram_results(results_path):
    """加载n-gram分析结果"""
    print(f"加载n-gram分析结果: {results_path}")
    with open(results_path, 'rb') as f:
        results = pickle.load(f)
    return results

def get_top_transitions(ngram_stats, top_k=5):
    """获取每个n-gram的前k个转移模式"""
    top_transitions = {}
    
    for n in [2, 3, 4, 5]:
        stats = ngram_stats[n]
        most_common = stats['most_common']
        total_count = stats['total_count']
        
        # 获取前k个模式及其概率
        top_patterns = []
        for pattern, count in most_common[:top_k]:
            probability = count / total_count
            pattern_str = ' → '.join(str(p) for p in pattern)
            top_patterns.append({
                'pattern': pattern_str,
                'count': count,
                'probability': probability
            })
        
        top_transitions[n] = top_patterns
        
        print(f"\n{n}-gram 前{top_k}个转移模式:")
        for i, item in enumerate(top_patterns):
            print(f"  {i+1}. {item['pattern']}: {item['probability']:.1%} ({item['count']:,})")
    
    return top_transitions

def create_top_transitions_bar_chart(top_transitions, save_path=None):
    """创建转移模式柱状图"""
    print("创建转移模式柱状图...")
    
    # 设置图形
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('每个N-gram转移概率最高的前5个模式', fontsize=16, fontweight='bold')
    
    # 扁平化axes以便迭代
    axes_flat = axes.flatten()
    
    # 颜色方案
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57']
    
    for i, n in enumerate([2, 3, 4, 5]):
        ax = axes_flat[i]
        patterns_data = top_transitions[n]
        
        # 准备数据
        pattern_names = [item['pattern'] for item in patterns_data]
        probabilities = [item['probability'] for item in patterns_data]
        counts = [item['count'] for item in patterns_data]
        
        # 创建柱状图
        bars = ax.bar(range(len(pattern_names)), probabilities, 
                     color=colors[:len(pattern_names)], alpha=0.8, edgecolor='black', linewidth=1)
        
        # 设置标题和标签
        ax.set_title(f'{n}-gram 转移模式', fontsize=14, fontweight='bold', pad=15)
        ax.set_xlabel('转移模式', fontsize=12)
        ax.set_ylabel('转移概率', fontsize=12)
        
        # 设置x轴标签
        ax.set_xticks(range(len(pattern_names)))
        ax.set_xticklabels(pattern_names, rotation=45, ha='right', fontsize=10)
        
        # 添加数值标签（概率百分比）
        for j, (bar, prob, count) in enumerate(zip(bars, probabilities, counts)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                   f'{prob:.1%}\n({count:,})',
                   ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 设置y轴格式为百分比
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.1%}'.format(y)))
        
        # 添加网格
        ax.grid(True, alpha=0.3, axis='y')
        
        # 设置y轴范围，为标签留出空间
        max_prob = max(probabilities) if probabilities else 0
        ax.set_ylim(0, max_prob * 1.2)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图像
    if save_path:
        plt.savefig(str(save_path).replace('.png', '.png'), dpi=300, bbox_inches='tight')
        plt.savefig(str(save_path).replace('.png', '.pdf'), bbox_inches='tight')
        print(f"柱状图保存到: {save_path}")
    
    plt.show()
    return fig

def main():
    """主函数"""
    print("=== N-gram 转移模式柱状图分析 ===")
    
    # 设置matplotlib支持中文
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans', 'Bitstream Vera Sans', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 路径设置
    script_dir = Path(__file__).parent
    results_path = script_dir / "ngram_analysis_results.pkl"
    output_path = script_dir / "ngram_top_transitions_bar_chart.png"
    
    # 加载数据
    results = load_ngram_results(results_path)
    
    # 获取前5个转移模式
    top_transitions = get_top_transitions(results['ngram_stats'], top_k=5)
    
    # 创建柱状图
    create_top_transitions_bar_chart(top_transitions, save_path=output_path)
    
    print("\n分析完成！")

if __name__ == "__main__":
    main()