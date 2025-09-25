import numpy as np
import pickle
import matplotlib.pyplot as plt
from pathlib import Path

def load_ngram_results(results_path):
    """Load n-gram analysis results"""
    print(f"Loading n-gram analysis results: {results_path}")
    with open(results_path, 'rb') as f:
        results = pickle.load(f)
    return results

def categorize_patterns(ngram_stats, top_k=10):
    """Categorize patterns into self-loops and transitions"""
    categorized_patterns = {}
    
    for n in [2, 3, 4, 5]:
        stats = ngram_stats[n]
        counts_dict = stats['counts']  # Use the full counts dictionary instead of just most_common
        total_count = stats['total_count']
        
        self_loops = []
        transitions = []
        
        # Process all patterns in counts_dict
        for pattern, count in counts_dict.items():
            probability = count / total_count
            pattern_list = list(pattern)
            pattern_str = ' → '.join(str(p) for p in pattern)
            
            # Check if all elements are the same (self-loop)
            if len(set(pattern_list)) == 1:
                self_loops.append({
                    'pattern': pattern_str,
                    'count': count,
                    'probability': probability
                })
            else:
                transitions.append({
                    'pattern': pattern_str,
                    'count': count,
                    'probability': probability
                })
        
        # Sort by probability and take top_k
        self_loops.sort(key=lambda x: x['probability'], reverse=True)
        transitions.sort(key=lambda x: x['probability'], reverse=True)
        
        categorized_patterns[n] = {
            'self_loops': self_loops[:top_k],
            'transitions': transitions[:top_k]
        }
        
        print(f"\n{n}-gram patterns:")
        print(f"  Self-loops found: {len(self_loops)} (showing top {min(top_k, len(self_loops))})")
        print(f"  Transitions found: {len(transitions)} (showing top {min(top_k, len(transitions))})")
        
        # Print top patterns
        for i, item in enumerate(self_loops[:5]):
            print(f"    Self-loop {i+1}: {item['pattern']} - {item['probability']:.3%} ({item['count']:,})")
        
        for i, item in enumerate(transitions[:5]):
            print(f"    Transition {i+1}: {item['pattern']} - {item['probability']:.4%} ({item['count']:,})")
    
    return categorized_patterns

def create_comparison_bar_charts(categorized_patterns, save_path=None):
    """Create comparison bar charts for self-loops vs transitions"""
    print("Creating comparison bar charts...")
    
    # Set up the figure with 4 rows and 2 columns
    fig, axes = plt.subplots(4, 2, figsize=(20, 16))
    fig.suptitle('Top 5 N-gram Patterns: Self-loops vs Cross-cluster Transitions', fontsize=18, fontweight='bold')
    
    # Colors
    self_loop_colors = ['#FF6B6B', '#FF8E8E', '#FFB1B1', '#FFD4D4', '#FFF7F7']
    transition_colors = ['#4ECDC4', '#71D5CC', '#94DDD4', '#B7E5DC', '#DAEDE4']
    
    for i, n in enumerate([2, 3, 4, 5]):
        patterns = categorized_patterns[n]
        
        # Self-loops chart (left column)
        ax_self = axes[i, 0]
        self_loops = patterns['self_loops'][:5]  # Top 5
        
        if self_loops:
            pattern_names = [item['pattern'] for item in self_loops]
            probabilities = [item['probability'] for item in self_loops]
            counts = [item['count'] for item in self_loops]
            
            bars = ax_self.bar(range(len(pattern_names)), probabilities, 
                              color=self_loop_colors[:len(pattern_names)], 
                              alpha=0.8, edgecolor='black', linewidth=1)
            
            ax_self.set_title(f'{n}-gram Self-loop Patterns', fontsize=14, fontweight='bold')
            ax_self.set_xlabel('Pattern')
            ax_self.set_ylabel('Transition Probability')
            
            ax_self.set_xticks(range(len(pattern_names)))
            ax_self.set_xticklabels(pattern_names, rotation=45, ha='right', fontsize=10)
            
            # Add value labels
            for j, (bar, prob, count) in enumerate(zip(bars, probabilities, counts)):
                height = bar.get_height()
                ax_self.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                           f'{prob:.2%}\n({count:,})',
                           ha='center', va='bottom', fontsize=9, fontweight='bold')
            
            ax_self.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.1%}'.format(y)))
            max_prob = max(probabilities) if probabilities else 0
            ax_self.set_ylim(0, max_prob * 1.15)
        else:
            ax_self.text(0.5, 0.5, 'No self-loop patterns found', 
                        ha='center', va='center', transform=ax_self.transAxes,
                        fontsize=12, style='italic')
            ax_self.set_title(f'{n}-gram Self-loop Patterns', fontsize=14, fontweight='bold')
        
        ax_self.grid(True, alpha=0.3, axis='y')
        
        # Transitions chart (right column)
        ax_trans = axes[i, 1]
        transitions = patterns['transitions'][:5]  # Top 5
        
        if transitions:
            pattern_names = [item['pattern'] for item in transitions]
            probabilities = [item['probability'] for item in transitions]
            counts = [item['count'] for item in transitions]
            
            bars = ax_trans.bar(range(len(pattern_names)), probabilities, 
                               color=transition_colors[:len(pattern_names)], 
                               alpha=0.8, edgecolor='black', linewidth=1)
            
            ax_trans.set_title(f'{n}-gram Cross-cluster Transitions', fontsize=14, fontweight='bold')
            ax_trans.set_xlabel('Pattern')
            ax_trans.set_ylabel('Transition Probability')
            
            ax_trans.set_xticks(range(len(pattern_names)))
            ax_trans.set_xticklabels(pattern_names, rotation=45, ha='right', fontsize=10)
            
            # Add value labels
            for j, (bar, prob, count) in enumerate(zip(bars, probabilities, counts)):
                height = bar.get_height()
                ax_trans.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                            f'{prob:.3%}\n({count:,})',
                            ha='center', va='bottom', fontsize=9, fontweight='bold')
            
            ax_trans.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.2%}'.format(y)))
            max_prob = max(probabilities) if probabilities else 0
            ax_trans.set_ylim(0, max_prob * 1.15)
        else:
            ax_trans.text(0.5, 0.5, 'No cross-cluster transitions found', 
                         ha='center', va='center', transform=ax_trans.transAxes,
                         fontsize=12, style='italic')
            ax_trans.set_title(f'{n}-gram Cross-cluster Transitions', fontsize=14, fontweight='bold')
        
        ax_trans.grid(True, alpha=0.3, axis='y')
    
    # Adjust layout
    plt.tight_layout()
    
    # Save figures
    if save_path:
        plt.savefig(str(save_path).replace('.png', '.png'), dpi=300, bbox_inches='tight')
        plt.savefig(str(save_path).replace('.png', '.pdf'), bbox_inches='tight')
        print(f"Comparison charts saved to: {save_path}")
    
    plt.show()
    return fig

def print_summary_statistics(categorized_patterns):
    """Print summary statistics"""
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    
    for n in [2, 3, 4, 5]:
        patterns = categorized_patterns[n]
        self_loops = patterns['self_loops']
        transitions = patterns['transitions']
        
        total_self_loop_prob = sum(item['probability'] for item in self_loops)
        total_transition_prob = sum(item['probability'] for item in transitions)
        
        print(f"\n{n}-gram Analysis:")
        print(f"  Self-loop patterns: {len(self_loops)} found")
        print(f"  Cross-cluster transitions: {len(transitions)} found")
        print(f"  Total self-loop probability (top 10): {total_self_loop_prob:.1%}")
        print(f"  Total transition probability (top 10): {total_transition_prob:.1%}")
        
        if self_loops:
            top_self_loop = self_loops[0]
            print(f"  Most frequent self-loop: {top_self_loop['pattern']} ({top_self_loop['probability']:.2%})")
        
        if transitions:
            top_transition = transitions[0]
            print(f"  Most frequent transition: {top_transition['pattern']} ({top_transition['probability']:.3%})")

def main():
    """Main function"""
    print("=== N-gram Pattern Comparison Analysis ===")
    
    # Set up matplotlib for better rendering
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    
    # Path settings
    script_dir = Path(__file__).parent
    results_path = script_dir / "ngram_analysis_results.pkl"
    output_path = script_dir / "ngram_transitions_comparison.png"
    
    # Load data
    results = load_ngram_results(results_path)
    
    # Categorize patterns
    categorized_patterns = categorize_patterns(results['ngram_stats'], top_k=10)
    
    # Create comparison charts
    create_comparison_bar_charts(categorized_patterns, save_path=output_path)
    
    # Print summary statistics
    print_summary_statistics(categorized_patterns)
    
    print("\nAnalysis completed!")

if __name__ == "__main__":
    main()