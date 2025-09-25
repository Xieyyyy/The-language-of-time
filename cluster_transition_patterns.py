import numpy as np
import pickle
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from pathlib import Path
from collections import defaultdict

def load_ngram_results(results_path):
    """Load n-gram analysis results"""
    print(f"Loading n-gram analysis results: {results_path}")
    with open(results_path, 'rb') as f:
        results = pickle.load(f)
    return results

def analyze_cluster_transitions(ngram_stats, n_gram_size=2):
    """Analyze transitions from each cluster using specified n-gram size"""
    print(f"Analyzing {n_gram_size}-gram transitions from each cluster...")
    
    stats = ngram_stats[n_gram_size]
    counts_dict = stats['counts']
    total_count = stats['total_count']
    
    # Dictionary to store transitions from each cluster
    cluster_transitions = defaultdict(list)
    # Dictionary to store self-loop frequencies for each cluster
    cluster_self_loops = {}
    
    # Process all patterns
    for pattern, count in counts_dict.items():
        pattern_list = list(pattern)
        probability = count / total_count if total_count > 0 else 0.0
        
        # Check for self-loops (all elements the same)
        if len(set(pattern_list)) == 1:
            cluster_id = pattern_list[0]
            if cluster_id not in cluster_self_loops:
                cluster_self_loops[cluster_id] = 0
            cluster_self_loops[cluster_id] += probability
            continue
        
        # Get the starting cluster for non-self-loop patterns
        start_cluster = pattern_list[0]
        
        # Create pattern string
        pattern_str = ' → '.join(str(p) for p in pattern)
        
        cluster_transitions[start_cluster].append({
            'pattern': pattern_str,
            'count': count,
            'probability': probability
        })
    
    # Sort transitions for each cluster by probability
    for cluster in cluster_transitions:
        cluster_transitions[cluster].sort(key=lambda x: x['probability'], reverse=True)
    
    return cluster_transitions, cluster_self_loops

def create_cluster_transition_chart(cluster_transitions, cluster_self_loops, ngram_stats, n_gram_size=2, save_path=None):
    """Create comprehensive chart showing top 3 transitions + self-loop from each cluster.
       改动点：
       - 将 x 轴移动到顶部（top），让横坐标刻度与标签显示在上方。
       - y 轴范围从 0 开始，x 轴对应的纵坐标是 ymax，自然不是 0。
       - 取消用负的 y 留白+手动画文本的做法，直接用真正的刻度标签。
    """
    print(f"Creating cluster transition chart for {n_gram_size}-grams...")
    
    # Create figure with 8x4 grid (32 subplots)
    fig, axes = plt.subplots(4, 8, figsize=(24, 14))
    fig.suptitle(
        f'Top 3 Transitions + In-cluster {n_gram_size}-gram Patterns from Each Cluster (Sorted by Probability)', 
        fontsize=16, fontweight='bold'
    )
    
    # Colors for the bars (last color for self-loop)
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    # Process each cluster (0-31)
    for cluster_id in range(32):
        row = cluster_id // 8
        col = cluster_id % 8
        ax = axes[row, col]
        
        transitions = cluster_transitions.get(cluster_id, [])
        top_3_transitions = transitions[:3]  # Top 3 transitions
        self_loop_freq = cluster_self_loops.get(cluster_id, 0.0)
        
        # Prepare data and sort by probability (descending)
        all_patterns = []
        for t in top_3_transitions:
            all_patterns.append({
                'pattern': t['pattern'],
                'probability': t['probability'],
                'count': t['count'],
                'is_in_cluster': False
            })
        all_patterns.append({
            'pattern': f'In-cluster\n({cluster_id},{cluster_id})',
            'probability': self_loop_freq,
            'count': int(self_loop_freq * ngram_stats[n_gram_size]['total_count']),
            'is_in_cluster': True
        })
        all_patterns.sort(key=lambda x: x['probability'], reverse=True)
        
        patterns = [p['pattern'] for p in all_patterns]
        probabilities = [p['probability'] for p in all_patterns]
        counts = [p['count'] for p in all_patterns]
        is_in_cluster_flags = [p['is_in_cluster'] for p in all_patterns]
        
        # Assign colors
        bar_colors = []
        transition_color_idx = 0
        for is_ic in is_in_cluster_flags:
            if is_ic:
                bar_colors.append(colors[3])  # Self-loop color
            else:
                bar_colors.append(colors[transition_color_idx % 3])  # Cycle first 3 colors
                transition_color_idx += 1
        
        if len(patterns) > 0:
            x_pos = list(range(len(patterns)))
            bars = ax.bar(x_pos, probabilities, color=bar_colors, alpha=0.8, edgecolor='black', linewidth=0.5)
            
            # Y-axis from bottom (to leave space for labels) to max height
            max_prob = max(probabilities) if probabilities else 0.0
            y_top = max_prob * 1.05 if max_prob > 0 else 1.0  # Minimal padding
            y_bottom = -y_top * 0.15  # Space for pattern labels below
            ax.set_ylim(y_bottom, y_top)
            
            # Hide x-axis ticks since we'll place pattern labels below bars
            ax.set_xticks([])
            ax.tick_params(axis='x', top=False, labeltop=False, bottom=False, labelbottom=False)
            ax.spines['top'].set_visible(False)
            ax.spines['bottom'].set_visible(True)
            
            # Add value labels tight to the top of bars (no offset)
            for bar, prob, count in zip(bars, probabilities, counts):
                height = bar.get_height()
                if height > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2., height,
                        f'{prob:.3%}\n({count:,})',
                        ha='center', va='bottom', fontsize=7, fontweight='bold'
                    )
            
            # Add pattern labels below bars
            for i, (bar, pattern, is_ic) in enumerate(zip(bars, patterns, is_in_cluster_flags)):
                ax.text(
                    bar.get_x() + bar.get_width() / 2., -y_top * 0.08,
                    pattern,
                    ha='center', va='top', fontsize=7, rotation=45,
                    fontweight='bold' if is_ic else 'normal',
                    color='black' if is_ic else '#333333'
                )
            
            # Put subplot title inside axes (top-left) to avoid crowding with top ticks
            ax.text(
                0.02, 0.98, f'From Cluster {cluster_id}',
                transform=ax.transAxes, ha='left', va='top',
                fontsize=9, fontweight='bold'
            )
            
            # Y-axis format
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: '{:.2%}'.format(y)))
        
        else:
            # No data found
            ax.text(0.5, 0.5, 'No data available', 
                    ha='center', va='center', transform=ax.transAxes,
                    fontsize=9, style='italic', color='gray')
            ax.text(
                0.02, 0.98, f'From Cluster {cluster_id}',
                transform=ax.transAxes, ha='left', va='top',
                fontsize=9, fontweight='bold'
            )
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
        
        # Add grid
        ax.grid(True, alpha=0.3, axis='y')
        
        # Only show y-axis label on leftmost plots
        if col == 0:
            ax.set_ylabel('Probability', fontsize=9)
        else:
            ax.set_ylabel('')
    
    # Adjust layout (leave room for suptitle and top ticks)
    plt.tight_layout(rect=[0, 0.03, 1, 0.96], h_pad=2.0, w_pad=1.0)
    
    # Save figure
    if save_path:
        plt.savefig(str(save_path).replace('.png', '.png'), dpi=300, bbox_inches='tight')
        plt.savefig(str(save_path).replace('.png', '.pdf'), bbox_inches='tight')
        print(f"Cluster transition chart saved to: {save_path}")
    
    plt.show()
    return fig

def print_cluster_statistics(cluster_transitions, cluster_self_loops, n_gram_size=2):
    """Print summary statistics for cluster transitions"""
    print(f"\n{'='*60}")
    print(f"CLUSTER TRANSITION STATISTICS ({n_gram_size}-grams)")
    print('='*60)
    
    # Count clusters with different numbers of transitions
    clusters_with_transitions = {}
    total_transitions = 0
    
    for cluster_id in range(32):
        transitions = cluster_transitions.get(cluster_id, [])
        num_transitions = len(transitions)
        total_transitions += num_transitions
        
        if num_transitions not in clusters_with_transitions:
            clusters_with_transitions[num_transitions] = []
        clusters_with_transitions[num_transitions].append(cluster_id)
    
    print(f"Total non-self-loop transitions found: {total_transitions}")
    print(f"Average transitions per cluster: {total_transitions/32:.1f}")
    
    # In-cluster statistics  
    total_in_cluster_freq = sum(cluster_self_loops.values())
    print(f"Total in-cluster frequency: {total_in_cluster_freq:.3%}")
    print(f"Average in-cluster frequency per cluster: {total_in_cluster_freq/32:.3%}")
    
    print(f"\nClusters by number of transitions:")
    for num_trans in sorted(clusters_with_transitions.keys(), reverse=True):
        clusters = clusters_with_transitions[num_trans]
        print(f"  {num_trans} transitions: {len(clusters)} clusters {clusters}")
    
    print(f"\nTop transition patterns and in-cluster frequencies by cluster:")
    for cluster_id in range(32):
        transitions = cluster_transitions.get(cluster_id, [])
        in_cluster_freq = cluster_self_loops.get(cluster_id, 0)
        if transitions:
            top_transition = transitions[0]
            print(f"  Cluster {cluster_id:2d}: {top_transition['pattern']} "
                  f"({top_transition['probability']:.3%}, {top_transition['count']:,}) | "
                  f"In-cluster: {in_cluster_freq:.3%}")
        else:
            print(f"  Cluster {cluster_id:2d}: No transitions | In-cluster: {in_cluster_freq:.3%}")

def main():
    """Main function"""
    print("=== Cluster Transition Pattern Analysis ===")
    
    # Matplotlib rendering setup
    plt.rcParams['font.size'] = 8
    plt.rcParams['axes.titlesize'] = 10
    plt.rcParams['axes.labelsize'] = 9
    plt.rcParams['xtick.labelsize'] = 7
    plt.rcParams['ytick.labelsize'] = 7
    
    # Path settings
    script_dir = Path(__file__).parent
    project_root = script_dir
    results_path = project_root / "grammar" / "ngram_analysis_results.pkl"
    
    # Load data
    results = load_ngram_results(results_path)
    
    # Analyze transitions for different n-gram sizes
    for n_gram_size in [2, 3]:  # Analyze both 2-gram and 3-gram
        print(f"\n{'='*50}")
        print(f"ANALYZING {n_gram_size}-GRAM PATTERNS")
        print('='*50)
        
        # Analyze cluster transitions
        cluster_transitions, cluster_self_loops = analyze_cluster_transitions(results['ngram_stats'], n_gram_size)
        
        # Create visualization
        output_path = script_dir / f"cluster_transition_patterns_{n_gram_size}gram.png"
        create_cluster_transition_chart(cluster_transitions, cluster_self_loops, results['ngram_stats'], n_gram_size, save_path=output_path)
        
        # Print statistics
        print_cluster_statistics(cluster_transitions, cluster_self_loops, n_gram_size)
    
    print("\nAnalysis completed!")

if __name__ == "__main__":
    main()