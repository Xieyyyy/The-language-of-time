import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict
# import networkx as nx  # 注释掉避免依赖问题
from matplotlib.patches import Rectangle
import matplotlib.patches as patches

def load_ngram_results(results_path):
    """加载n-gram分析结果"""
    print(f"加载n-gram分析结果: {results_path}")
    with open(results_path, 'rb') as f:
        results = pickle.load(f)
    print("结果加载完成")
    return results

def analyze_transition_patterns(ngram_stats):
    """分析不同n-gram的转移模式"""
    print("分析转移模式...")
    
    transition_analysis = {}
    
    for n in [2, 3, 4, 5]:
        stats = ngram_stats[n]
        most_common = stats['most_common']
        
        print(f"\n分析{n}-gram:")
        
        # 分类转移模式
        self_loops = []      # 自循环模式 (A,A,A...)
        transitions = []     # 转移模式 (A,B,C...)
        mixed_patterns = []  # 混合模式 (A,A,B,B...)
        
        for pattern, count in most_common:
            pattern_list = list(pattern)
            unique_elements = set(pattern_list)
            
            if len(unique_elements) == 1:
                # 纯自循环
                self_loops.append((pattern, count))
            elif len(unique_elements) == len(pattern_list):
                # 纯转移（所有元素都不同）
                transitions.append((pattern, count))
            else:
                # 混合模式
                mixed_patterns.append((pattern, count))
        
        # 分析转移特征
        total_patterns = len(most_common)
        self_loop_freq = sum(count for _, count in self_loops)
        transition_freq = sum(count for _, count in transitions)
        mixed_freq = sum(count for _, count in mixed_patterns)
        total_freq = stats['total_count']
        
        transition_analysis[n] = {
            'self_loops': self_loops,
            'transitions': transitions,
            'mixed_patterns': mixed_patterns,
            'stats': {
                'self_loop_count': len(self_loops),
                'transition_count': len(transitions),
                'mixed_count': len(mixed_patterns),
                'self_loop_freq': self_loop_freq,
                'transition_freq': transition_freq,
                'mixed_freq': mixed_freq,
                'total_freq': total_freq,
                'self_loop_ratio': self_loop_freq / total_freq,
                'transition_ratio': transition_freq / total_freq,
                'mixed_ratio': mixed_freq / total_freq,
                'unique_count': stats['unique_count'],
                'entropy': stats['entropy'],
                'repetition_rate': stats['repetition_rate']
            }
        }
        
        print(f"  自循环模式: {len(self_loops)} 个 ({self_loop_freq/total_freq:.1%})")
        print(f"  转移模式: {len(transitions)} 个 ({transition_freq/total_freq:.1%})")
        print(f"  混合模式: {len(mixed_patterns)} 个 ({mixed_freq/total_freq:.1%})")
    
    return transition_analysis

def create_transition_behavior_visualization(transition_analysis, save_path=None):
    """创建转移行为综合可视化"""
    print("创建转移行为可视化...")
    
    # 设置图形
    fig = plt.figure(figsize=(20, 16))
    
    # 使用GridSpec创建复杂布局
    from matplotlib.gridspec import GridSpec
    gs = GridSpec(4, 4, figure=fig, hspace=0.3, wspace=0.3)
    
    # 1. 转移模式比例概览 (左上)
    ax1 = fig.add_subplot(gs[0, :2])
    create_transition_ratio_plot(ax1, transition_analysis)
    
    # 2. 频率分布对比 (右上)
    ax2 = fig.add_subplot(gs[0, 2:])
    create_frequency_distribution_plot(ax2, transition_analysis)
    
    # 3. 最频繁模式展示 (第二行)
    ax3 = fig.add_subplot(gs[1, :])
    create_most_frequent_patterns_plot(ax3, transition_analysis)
    
    # 4. 转移网络图 (第三行)
    ax4 = fig.add_subplot(gs[2, :2])
    create_transition_network_plot(ax4, transition_analysis)
    
    # 5. 复杂度指标 (第三行右侧)
    ax5 = fig.add_subplot(gs[2, 2:])
    create_complexity_metrics_plot(ax5, transition_analysis)
    
    # 6. 详细统计表格 (底部)
    ax6 = fig.add_subplot(gs[3, :])
    create_statistics_table(ax6, transition_analysis)
    
    plt.suptitle('不同N-gram的最频繁转移行为分析', fontsize=20, fontweight='bold', y=0.95)
    
    if save_path:
        plt.savefig(str(save_path).replace('.png', '.png'), dpi=300, bbox_inches='tight')
        plt.savefig(str(save_path).replace('.png', '.pdf'), bbox_inches='tight')
        print(f"可视化保存到: {save_path}")
    
    plt.show()
    return fig

def create_transition_ratio_plot(ax, transition_analysis):
    """创建转移模式比例图"""
    n_values = [2, 3, 4, 5]
    self_loop_ratios = [transition_analysis[n]['stats']['self_loop_ratio'] for n in n_values]
    transition_ratios = [transition_analysis[n]['stats']['transition_ratio'] for n in n_values]
    mixed_ratios = [transition_analysis[n]['stats']['mixed_ratio'] for n in n_values]
    
    x = np.arange(len(n_values))
    width = 0.25
    
    bars1 = ax.bar(x - width, self_loop_ratios, width, label='自循环模式', color='#FF6B6B', alpha=0.8)
    bars2 = ax.bar(x, transition_ratios, width, label='纯转移模式', color='#4ECDC4', alpha=0.8)
    bars3 = ax.bar(x + width, mixed_ratios, width, label='混合模式', color='#45B7D1', alpha=0.8)
    
    ax.set_xlabel('N-gram 长度')
    ax.set_ylabel('频率占比')
    ax.set_title('不同N-gram的转移模式类型分布')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{n}-gram' for n in n_values])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 添加数值标签
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1%}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),  # 3 points vertical offset
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)

def create_frequency_distribution_plot(ax, transition_analysis):
    """创建频率分布图"""
    n_values = [2, 3, 4, 5]
    
    # 使用对数尺度显示频率
    self_loop_freqs = [np.log10(transition_analysis[n]['stats']['self_loop_freq'] + 1) for n in n_values]
    transition_freqs = [np.log10(transition_analysis[n]['stats']['transition_freq'] + 1) for n in n_values]
    mixed_freqs = [np.log10(transition_analysis[n]['stats']['mixed_freq'] + 1) for n in n_values]
    
    ax.plot(n_values, self_loop_freqs, 'o-', label='自循环频率', linewidth=2, markersize=8, color='#FF6B6B')
    ax.plot(n_values, transition_freqs, 's-', label='纯转移频率', linewidth=2, markersize=8, color='#4ECDC4')
    ax.plot(n_values, mixed_freqs, '^-', label='混合模式频率', linewidth=2, markersize=8, color='#45B7D1')
    
    ax.set_xlabel('N-gram 长度')
    ax.set_ylabel('频率 (log10)')
    ax.set_title('转移模式频率变化趋势')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(n_values)

def create_most_frequent_patterns_plot(ax, transition_analysis):
    """创建最频繁模式展示图"""
    ax.axis('off')
    
    # 为每个n-gram创建一个文本区域
    y_positions = [0.8, 0.6, 0.4, 0.2]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    for i, n in enumerate([2, 3, 4, 5]):
        y = y_positions[i]
        color = colors[i]
        
        # 获取前3个最频繁的模式
        most_common = transition_analysis[n]['self_loops'][:3] + transition_analysis[n]['transitions'][:3]
        most_common = sorted(most_common, key=lambda x: x[1], reverse=True)[:5]
        
        # 标题
        ax.text(0.05, y + 0.05, f'{n}-gram 最频繁模式:', 
               fontsize=12, fontweight='bold', color=color)
        
        # 显示模式
        patterns_text = ""
        for j, (pattern, count) in enumerate(most_common):
            pattern_str = ' → '.join(str(p) for p in pattern)
            freq_pct = count / transition_analysis[n]['stats']['total_freq'] * 100
            patterns_text += f"{j+1}. {pattern_str} ({count:,}, {freq_pct:.1f}%)  "
            if j == 2:  # 换行
                patterns_text += "\n    "
        
        ax.text(0.05, y - 0.02, patterns_text, fontsize=10, color='black', 
               verticalalignment='top', fontfamily='monospace')
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title('最频繁的N-gram模式详细信息', fontsize=14, fontweight='bold', pad=20)

def create_transition_network_plot(ax, transition_analysis):
    """创建转移网络图（简化版，不使用networkx）"""
    # 使用2-gram数据创建简化的转移图
    transitions_2gram = transition_analysis[2]['transitions'][:8]  # 前8个转移模式
    
    if len(transitions_2gram) > 0:
        # 提取唯一的节点
        nodes = set()
        edges = []
        for pattern, count in transitions_2gram:
            source, target = pattern
            nodes.add(source)
            nodes.add(target)
            edges.append((source, target, count))
        
        nodes = list(nodes)
        n_nodes = len(nodes)
        
        if n_nodes > 0:
            # 创建节点位置（圆形布局）
            angles = np.linspace(0, 2*np.pi, n_nodes, endpoint=False)
            pos = {}
            for i, node in enumerate(nodes):
                pos[node] = (np.cos(angles[i]), np.sin(angles[i]))
            
            # 绘制节点
            for node in nodes:
                x, y = pos[node]
                circle = plt.Circle((x, y), 0.15, color='lightblue', alpha=0.8)
                ax.add_patch(circle)
                ax.text(x, y, str(node), ha='center', va='center', fontsize=10, fontweight='bold')
            
            # 绘制边
            max_count = max(count for _, _, count in edges) if edges else 1
            for source, target, count in edges:
                x1, y1 = pos[source]
                x2, y2 = pos[target]
                
                # 计算箭头
                dx, dy = x2 - x1, y2 - y1
                length = np.sqrt(dx**2 + dy**2)
                if length > 0:
                    # 缩短箭头，避免与节点重叠
                    scale = (length - 0.3) / length
                    x2_adj = x1 + dx * scale
                    y2_adj = y1 + dy * scale
                    
                    # 线宽根据频次调整
                    line_width = 1 + 3 * (count / max_count)
                    
                    ax.annotate('', xy=(x2_adj, y2_adj), xytext=(x1 + 0.15*dx/length, y1 + 0.15*dy/length),
                               arrowprops=dict(arrowstyle='->', lw=line_width, color='gray', alpha=0.7))
            
            ax.set_xlim(-1.5, 1.5)
            ax.set_ylim(-1.5, 1.5)
            ax.set_title('2-gram 转移网络图（前8个转移模式）', fontsize=12)
        else:
            ax.text(0.5, 0.5, '没有足够的节点\n创建网络图', 
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=12, style='italic')
            ax.set_title('2-gram 转移网络图', fontsize=12)
    else:
        ax.text(0.5, 0.5, '没有转移模式\n数据创建网络图', 
               ha='center', va='center', transform=ax.transAxes,
               fontsize=12, style='italic')
        ax.set_title('2-gram 转移网络图', fontsize=12)
    
    ax.axis('off')
    ax.set_aspect('equal')

def create_complexity_metrics_plot(ax, transition_analysis):
    """创建复杂度指标图"""
    n_values = [2, 3, 4, 5]
    entropies = [transition_analysis[n]['stats']['entropy'] for n in n_values]
    repetition_rates = [transition_analysis[n]['stats']['repetition_rate'] for n in n_values]
    unique_ratios = [transition_analysis[n]['stats']['unique_count'] / 
                    transition_analysis[n]['stats']['total_freq'] for n in n_values]
    
    # 创建双y轴
    ax2 = ax.twinx()
    
    line1 = ax.plot(n_values, entropies, 'o-', color='red', linewidth=2, 
                   markersize=8, label='信息熵')
    line2 = ax2.plot(n_values, repetition_rates, 's-', color='blue', linewidth=2, 
                    markersize=8, label='重复率')
    line3 = ax.plot(n_values, unique_ratios, '^-', color='green', linewidth=2, 
                   markersize=8, label='唯一性比率')
    
    ax.set_xlabel('N-gram 长度')
    ax.set_ylabel('信息熵 / 唯一性比率', color='red')
    ax2.set_ylabel('重复率', color='blue')
    ax.set_title('N-gram 复杂度指标')
    
    # 合并图例
    lines = line1 + line2 + line3
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc='center left')
    
    ax.grid(True, alpha=0.3)
    ax.set_xticks(n_values)

def create_statistics_table(ax, transition_analysis):
    """创建统计表格"""
    ax.axis('off')
    
    # 准备表格数据
    headers = ['N-gram', '总模式数', '自循环数', '转移数', '混合数', 
              '自循环率', '转移率', '信息熵', '重复率']
    
    rows = []
    for n in [2, 3, 4, 5]:
        stats = transition_analysis[n]['stats']
        row = [
            f'{n}-gram',
            f"{stats['self_loop_count'] + stats['transition_count'] + stats['mixed_count']}",
            f"{stats['self_loop_count']}",
            f"{stats['transition_count']}",
            f"{stats['mixed_count']}",
            f"{stats['self_loop_ratio']:.1%}",
            f"{stats['transition_ratio']:.1%}",
            f"{stats['entropy']:.2f}",
            f"{stats['repetition_rate']:.1%}"
        ]
        rows.append(row)
    
    # 创建表格
    table = ax.table(cellText=rows, colLabels=headers, 
                    cellLoc='center', loc='center',
                    bbox=[0, 0, 1, 1])
    
    # 设置表格样式
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # 设置表头样式
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#4ECDC4')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # 交替行颜色
    for i in range(1, len(rows) + 1):
        for j in range(len(headers)):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#F0F0F0')
    
    ax.set_title('N-gram 转移行为统计总结', fontsize=14, fontweight='bold', pad=20)

def main():
    """主函数"""
    print("=== N-gram 转移行为分析 ===")
    
    # 路径设置
    script_dir = Path(__file__).parent
    results_path = script_dir / "ngram_analysis_results.pkl"
    output_path = script_dir / "ngram_transition_behavior_analysis.png"
    
    # 加载数据
    results = load_ngram_results(results_path)
    
    # 分析转移模式
    transition_analysis = analyze_transition_patterns(results['ngram_stats'])
    
    # 创建可视化
    create_transition_behavior_visualization(transition_analysis, save_path=output_path)
    
    print("\\n分析完成！")

if __name__ == "__main__":
    main()