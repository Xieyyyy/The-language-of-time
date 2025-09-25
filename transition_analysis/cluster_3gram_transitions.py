"""
Analysis of 3-gram transition patterns with self-loop defined as n->n->n
Analyzes 3-gram transition patterns from each cluster, with special handling for self-loop patterns (n->n->n)
"""

import numpy as np
import pickle
import matplotlib.pyplot as plt
import os
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False

class Cluster3GramTransitionAnalyzer:
    """Analyzes 3-gram transition patterns with self-loop definition n->n->n"""
    
    def __init__(self, k=32, window_size=32):
        self.k = k
        self.window_size = window_size
        # Get project root directory path
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        self.models_dir = os.path.join(project_root, f'kmeans_models_{window_size}')
        self.datasets_dir = os.path.join(project_root, f'patched_datasets_{window_size}')
        self.cluster_sequences = {}
        self.outgoing_transitions_3gram = {}
        
    def load_models_and_data(self):
        """Load trained models and data"""
        print(f"Loading K={self.k} models and data...")
        
        if not os.path.exists(self.models_dir):
            raise FileNotFoundError(f"Model directory not found: {self.models_dir}")
        
        if not os.path.exists(self.datasets_dir):
            raise FileNotFoundError(f"Dataset directory not found: {self.datasets_dir}")
        
        # Check if model file exists
        model_path = os.path.join(self.models_dir, f'kmeans_k{self.k}.pkl')
        if not os.path.exists(model_path):
            print(f"Model file not found: {model_path}")
            return False
        
        # Load model
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
            print(f"Loaded model: kmeans_k{self.k}.pkl, cluster count: {model.n_clusters}")
        
        # Get dataset file list
        dataset_files = [f for f in os.listdir(self.datasets_dir) if f.endswith('.npy')]
        print(f"Found {len(dataset_files)} dataset files")
        
        if not dataset_files:
            print("No .npy dataset files found")
            return False
        
        # Process all dataset files
        for file in dataset_files:
            dataset_name = file.replace('.npy', '')
            
            try:
                # Load data
                data_path = os.path.join(self.datasets_dir, file)
                data = np.load(data_path)
                
                print(f"Processing {dataset_name}: original shape {data.shape}")
                
                # Reshape data to fit model input
                if len(data.shape) == 3:
                    # (samples, window_size, 1) -> (samples, window_size)
                    data = data.reshape(data.shape[0], -1)
                elif len(data.shape) == 2:
                    # Already correct shape
                    pass
                else:
                    print(f"  Skipping {dataset_name}: unsupported data shape {data.shape}")
                    continue
                
                print(f"  Reshaped to: {data.shape}")
                
                # Predict clusters (batch processing to save memory)
                batch_size = 10000
                all_labels = []
                
                for i in range(0, len(data), batch_size):
                    batch = data[i:i+batch_size]
                    batch_labels = model.predict(batch)
                    all_labels.extend(batch_labels)
                
                labels = np.array(all_labels)
                self.cluster_sequences[dataset_name] = labels
                
                print(f"  Processed: {len(labels)} samples, cluster range {labels.min()}-{labels.max()}")
                
            except Exception as e:
                print(f"  Error processing {dataset_name}: {e}")
                continue
        
        print(f"\nSuccessfully processed {len(self.cluster_sequences)} datasets")
        return len(self.cluster_sequences) > 0
    
    def extract_ngrams(self, sequence, n):
        """Extract n-grams from sequence"""
        ngrams = []
        for i in range(len(sequence) - n + 1):
            ngram = tuple(sequence[i:i+n])
            ngrams.append(ngram)
        return ngrams
    
    def analyze_3gram_transitions(self):
        """Analyze 3-gram transition patterns with self-loop definition n->n->n"""
        print("Analyzing 3-gram transition patterns with self-loop definition n->n->n...")
        
        # Initialize transition statistics
        for cluster_id in range(self.k):
            self.outgoing_transitions_3gram[cluster_id] = defaultdict(int)
        
        # Count transitions across all datasets
        for dataset_name, sequence in self.cluster_sequences.items():
            print(f"  Analyzing dataset: {dataset_name}")
            
            # Extract 3-grams
            trigrams = self.extract_ngrams(sequence, 3)
            
            # Count 3-gram transitions, focusing on patterns starting with each cluster
            for trigram in trigrams:
                source_cluster = trigram[0]  # First element is source cluster
                pattern = trigram  # Full 3-gram pattern
                
                self.outgoing_transitions_3gram[source_cluster][pattern] += 1
        
        # Process 3-gram results with special self-loop handling
        self._process_3gram_results()
    
    def _process_3gram_results(self):
        """Process 3-gram transition results with self-loop definition n->n->n"""
        print("\nProcessing 3-gram transition results...")
        
        for cluster_id in range(self.k):
            transitions = self.outgoing_transitions_3gram[cluster_id]
            total_transitions = sum(transitions.values())
            
            if total_transitions > 0:
                # Separate self-loops (n->n->n) and other patterns
                self_loop_patterns = {}
                other_patterns = {}
                
                for pattern, count in transitions.items():
                    if pattern[0] == pattern[1] and pattern[1] == pattern[2]:  # n->n->n self-loop
                        self_loop_patterns[pattern] = count
                    else:
                        other_patterns[pattern] = count
                
                # Calculate probabilities
                self_loop_total = sum(self_loop_patterns.values())
                other_total = sum(other_patterns.values())
                
                self_loop_prob = self_loop_total / total_transitions if total_transitions > 0 else 0
                
                # Convert patterns to probabilities
                self_loop_probs = {}
                for pattern, count in self_loop_patterns.items():
                    self_loop_probs[pattern] = count / total_transitions
                
                other_probs = {}
                for pattern, count in other_patterns.items():
                    other_probs[pattern] = count / total_transitions
                
                # Sort patterns by probability
                sorted_self_loops = sorted(self_loop_probs.items(), key=lambda x: x[1], reverse=True)
                sorted_others = sorted(other_probs.items(), key=lambda x: x[1], reverse=True)[:3]  # Top 3 other patterns
                
                # Prepare all transitions (self-loops + others) sorted by frequency from highest to lowest
                all_transitions = []
                
                # Add self-loop patterns
                for pattern, prob in sorted_self_loops:
                    count = self_loop_patterns[pattern]
                    all_transitions.append({
                        'type': 'self_loop',
                        'pattern': pattern,
                        'count': count,
                        'probability': prob
                    })
                
                # Add other patterns
                for pattern, prob in sorted_others:
                    count = other_patterns[pattern]
                    all_transitions.append({
                        'type': 'other',
                        'pattern': pattern,
                        'count': count,
                        'probability': prob
                    })
                
                # Sort by count from highest to lowest
                all_transitions.sort(key=lambda x: x['count'], reverse=True)
                
                self.outgoing_transitions_3gram[cluster_id] = {
                    'total_count': total_transitions,
                    'self_loop_count': self_loop_total,
                    'self_loop_probability': self_loop_prob,
                    'all_transitions': all_transitions,  # Sorted by frequency from highest to lowest
                    'raw_counts': transitions,
                    'self_loop_patterns': self_loop_patterns,
                    'other_patterns': other_patterns
                }
            else:
                self.outgoing_transitions_3gram[cluster_id] = {
                    'total_count': 0,
                    'self_loop_count': 0,
                    'self_loop_probability': 0,
                    'all_transitions': [],
                    'raw_counts': {},
                    'self_loop_patterns': {},
                    'other_patterns': {}
                }
    
    def visualize_3gram_transitions(self, save_path=None):
        """Visualize 3-gram transition patterns with self-loop definition n->n->n (32 bar charts)"""
        print("Creating 3-gram transition bar charts for 32 clusters...")
        return self._create_transition_plots(save_path)
    
    def _create_transition_plots(self, save_path=None):
        """Create 3-gram transition pattern charts"""
        # Create 8x4 subplot layout, adjust size
        fig, axes = plt.subplots(4, 8, figsize=(40, 25))
        fig.suptitle(f'3-gram Transition Patterns for Each Cluster (Self-loop: n->n->n, Top 3 Others + Self-loops) (K={self.k})', 
                    fontsize=22, fontweight='bold', y=0.98)
        
        # Color scheme - from deep to light representing frequency from high to low
        colors = ['#3498db', '#9b59b6', '#e74c3c', '#f39c12', '#27ae60', '#f39c12']  # Blue, Purple, Red, Orange, Green, Orange
        
        for cluster_id in range(self.k):
            row = cluster_id // 8
            col = cluster_id % 8
            ax = axes[row, col]
            
            data = self.outgoing_transitions_3gram[cluster_id]
            all_transitions = data['all_transitions']  # Already sorted by frequency descending
            total_count = data['total_count']
            
            if all_transitions and total_count > 0:
                # Prepare data, maintain descending order
                labels = []
                probs = []
                counts = []
                bar_colors = []
                
                # Take top 6 patterns to fit in chart
                display_transitions = all_transitions[:6]
                
                for i, trans in enumerate(display_transitions):
                    pattern_str = f"{trans['pattern'][0]}->{trans['pattern'][1]}->{trans['pattern'][2]}"
                    if trans['type'] == 'self_loop':
                        labels.append(f'Self-loop\n{pattern_str}')
                    else:
                        labels.append(f'{pattern_str}')
                    
                    probs.append(trans['probability'])
                    counts.append(trans['count'])
                    
                    # Color according to frequency sorting (highest frequency uses deepest color)
                    color_idx = min(i, len(colors) - 1)
                    bar_colors.append(colors[color_idx])
                
                # Create bar chart
                x_pos = np.arange(len(labels))
                bars = ax.bar(x_pos, probs, 
                             color=bar_colors, 
                             alpha=0.8, edgecolor='black', linewidth=1)
                
                # Set labels
                ax.set_title(f'Cluster {cluster_id}\n({total_count:,} total transitions)', 
                           fontsize=12, fontweight='bold', pad=10)
                ax.set_xlabel('Pattern (sorted by frequency ↓)', fontsize=10)
                ax.set_ylabel('Probability', fontsize=10)
                
                # Set x-axis labels
                ax.set_xticks(x_pos)
                ax.set_xticklabels(labels, fontsize=8, rotation=45, ha='right')
                
                # Add value labels
                for bar, prob, count in zip(bars, probs, counts):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + max(probs)*0.02,
                           f'{prob:.1%}\n({count:,})',
                           ha='center', va='bottom', fontsize=7, fontweight='bold')
                
                # Set y-axis format
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.0%}'.format(y)))
                ax.set_ylim(0, max(probs) * 1.35 if probs else 1)
                
                # Add grid
                ax.grid(True, alpha=0.3, axis='y', linestyle='--')
                
            else:
                # Empty cluster or no transitions case
                ax.text(0.5, 0.5, f'Cluster {cluster_id}\nNo 3-gram\nTransitions', 
                       ha='center', va='center', transform=ax.transAxes,
                       fontsize=11, style='italic', color='gray',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.3))
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_title(f'Cluster {cluster_id}', fontsize=12, fontweight='bold', pad=10)
            
            # Uniformly set coordinate axes
            ax.tick_params(axis='both', which='major', labelsize=9)
        
        # Adjust layout
        plt.tight_layout(rect=[0, 0.02, 1, 0.96])
        
        # Save image
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"3-gram transition bar charts for 32 clusters saved to: {save_path}")
            
            # Also save PDF version
            pdf_path = str(save_path).replace('.png', '.pdf')
            plt.savefig(pdf_path, bbox_inches='tight', facecolor='white')
            print(f"PDF version saved to: {pdf_path}")
        
        plt.show()
        return fig
    
    def create_summary_statistics(self):
        """Create 3-gram transition statistics summary"""
        print(f"\n=== 3-gram Transition Statistics Summary (Self-loop: n->n->n) ===")
        
        # Count transitions for each cluster
        active_clusters = []
        inactive_clusters = []
        total_transitions = 0
        
        for cluster_id in range(self.k):
            data = self.outgoing_transitions_3gram[cluster_id]
            total_count = data['total_count']
            total_transitions += total_count
            
            if total_count > 0:
                active_clusters.append((cluster_id, total_count))
            else:
                inactive_clusters.append(cluster_id)
        
        # Sort by transition count
        active_clusters.sort(key=lambda x: x[1], reverse=True)
        
        print(f"Active clusters: {len(active_clusters)}")
        print(f"Inactive clusters: {len(inactive_clusters)}")
        print(f"Total transitions: {total_transitions:,}")
        print(f"Average transitions per active cluster: {total_transitions/len(active_clusters) if active_clusters else 0:.1f}")
        
        print(f"\nTop 10 most active clusters:")
        for idx, (cluster_id, count) in enumerate(active_clusters[:10]):
            data = self.outgoing_transitions_3gram[cluster_id]
            self_loop_prob = data['self_loop_probability']
            
            # Get top 3 non-self-loop patterns
            other_patterns = [t for t in data['all_transitions'] if t['type'] == 'other']
            if other_patterns:
                # Take top 3 other patterns (already sorted by frequency)
                top_patterns = other_patterns[:3]
                patterns_str = ", ".join([f"{p['pattern'][0]}->{p['pattern'][1]}->{p['pattern'][2]} ({p['probability']:.1%})" for p in top_patterns])
                print(f"  {idx+1:2d}. Cluster {cluster_id:2d}: {count:8,} transitions, "
                      f"self-loop: {self_loop_prob:.1%}, top 3 patterns: {patterns_str}")
            else:
                print(f"  {idx+1:2d}. Cluster {cluster_id:2d}: {count:8,} transitions, "
                      f"self-loop: {self_loop_prob:.1%}, no other patterns")
        
        if inactive_clusters:
            print(f"\nInactive clusters: {inactive_clusters}")
        
        # Analyze self-loop statistics
        self_loop_probs = [self.outgoing_transitions_3gram[c]['self_loop_probability'] for c in range(self.k)]
        print(f"\nSelf-loop statistics (n->n->n):")
        print(f"  Average self-loop probability: {np.mean(self_loop_probs):.1%}")
        print(f"  Highest self-loop probability: {np.max(self_loop_probs):.1%}")
        print(f"  Lowest self-loop probability: {np.min(self_loop_probs):.1%}")
        
        # Analyze pattern diversity
        diversity_stats = []
        for cluster_id in range(self.k):
            data = self.outgoing_transitions_3gram[cluster_id]
            if data['total_count'] > 0:
                num_patterns = len(data['all_transitions'])  # Total number of unique patterns
                diversity_stats.append(num_patterns)
        
        if diversity_stats:
            print(f"\nPattern diversity statistics:")
            print(f"  Average number of patterns: {np.mean(diversity_stats):.1f}")
            print(f"  Maximum number of patterns: {np.max(diversity_stats)}")
            print(f"  Minimum number of patterns: {np.min(diversity_stats)}")
        
        # Analyze self-loop pattern distribution
        self_loop_pattern_counts = []
        for cluster_id in range(self.k):
            data = self.outgoing_transitions_3gram[cluster_id]
            if data['total_count'] > 0:
                num_self_loop_patterns = len(data['self_loop_patterns'])
                self_loop_pattern_counts.append(num_self_loop_patterns)
        
        if self_loop_pattern_counts:
            print(f"\nSelf-loop pattern statistics:")
            print(f"  Clusters with self-loop patterns: {sum(1 for x in self_loop_pattern_counts if x > 0)}")
            print(f"  Average self-loop patterns per cluster: {np.mean(self_loop_pattern_counts):.1f}")
            print(f"  Maximum self-loop patterns in a cluster: {np.max(self_loop_pattern_counts)}")
        
        return {
            'active_clusters': active_clusters,
            'inactive_clusters': inactive_clusters,
            'total_transitions': total_transitions,
            'diversity_stats': diversity_stats,
            'self_loop_stats': self_loop_probs,
            'self_loop_pattern_counts': self_loop_pattern_counts
        }
    
    def save_results(self, save_path=None):
        """Save analysis results"""
        if save_path is None:
            save_path = f"cluster_3gram_transitions_nnn_selfloop_k{self.k}_results.pkl"
        
        results = {
            'outgoing_transitions_3gram': self.outgoing_transitions_3gram,
            'cluster_sequences': {k: v[:10000] for k, v in self.cluster_sequences.items()},  # Save first 10000 samples
            'k': self.k,
            'window_size': self.window_size,
            'analysis_summary': self.create_summary_statistics()
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(results, f)
        print(f"Analysis results saved to: {save_path}")
        
        return save_path
    
    def run_complete_analysis(self):
        """Run complete 3-gram transition analysis with self-loop definition n->n->n"""
        print("Starting 3-gram transition pattern analysis with self-loop definition n->n->n...")
        
        # 1. Load data
        if not self.load_models_and_data():
            print("Data loading failed, terminating analysis")
            return
        
        if not self.cluster_sequences:
            print("No available data found")
            return
        
        # 2. Analyze 3-gram transitions
        self.analyze_3gram_transitions()
        
        # 3. Create 3-gram visualization
        print("\nGenerating 3-gram transition bar charts for 32 clusters (self-loops + top 3 others)...")
        output_path = f'cluster_3gram_transitions_nnn_selfloop_k{self.k}.png'
        self.visualize_3gram_transitions(save_path=output_path)
        
        # 4. Create statistics summary
        self.create_summary_statistics()
        
        # 5. Save results
        results_path = self.save_results()
        
        print(f"\nAnalysis completed!")
        print(f"3-gram visualization image: {output_path}")
        print(f"Detailed results: {results_path}")
        
        return output_path, results_path


def main():
    """Main function"""
    print("=== 3-gram Transition Pattern Analysis for Each Cluster (Self-loop: n->n->n) ===")
    
    # Analyze 3-gram transition behavior for 32 clusters, sorted by frequency descending
    analyzer = Cluster3GramTransitionAnalyzer(k=32, window_size=32)
    
    try:
        analyzer.run_complete_analysis()
    except Exception as e:
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()