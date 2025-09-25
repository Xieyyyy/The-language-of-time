"""
Combined analysis of 2-gram and 3-gram transition patterns
Analyzes both 2-gram and 3-gram transition patterns from each cluster with unified visualization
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

class CombinedTransitionAnalyzer:
    """Combined analyzer for 2-gram and 3-gram transition patterns"""
    
    def __init__(self, k=32, window_size=32):
        self.k = k
        self.window_size = window_size
        # Get project root directory path
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        self.models_dir = os.path.join(project_root, f'kmeans_models_{window_size}')
        self.datasets_dir = os.path.join(project_root, f'patched_datasets_{window_size}')
        self.cluster_sequences = {}
        self.transitions_2gram = {}
        self.transitions_3gram = {}
        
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
    
    def analyze_2gram_transitions(self):
        """Analyze 2-gram transition patterns from each cluster"""
        print("Analyzing 2-gram transition patterns from each cluster...")
        
        # Initialize transition statistics
        for cluster_id in range(self.k):
            self.transitions_2gram[cluster_id] = defaultdict(int)
        
        # Count transitions across all datasets
        for dataset_name, sequence in self.cluster_sequences.items():
            print(f"  Analyzing dataset: {dataset_name}")
            
            # Extract 2-grams
            bigrams = self.extract_ngrams(sequence, 2)
            
            # Count 2-gram transitions
            for bigram in bigrams:
                source_cluster = bigram[0]
                target_cluster = bigram[1]
                self.transitions_2gram[source_cluster][target_cluster] += 1
        
        # Process 2-gram results
        self._process_2gram_results()
    
    def analyze_3gram_transitions(self):
        """Analyze 3-gram transition patterns with self-loop definition n->n->n"""
        print("Analyzing 3-gram transition patterns with self-loop definition n->n->n...")
        
        # Initialize transition statistics
        for cluster_id in range(self.k):
            self.transitions_3gram[cluster_id] = defaultdict(int)
        
        # Count transitions across all datasets
        for dataset_name, sequence in self.cluster_sequences.items():
            print(f"  Analyzing dataset: {dataset_name}")
            
            # Extract 3-grams
            trigrams = self.extract_ngrams(sequence, 3)
            
            # Count 3-gram transitions, focusing on patterns starting with each cluster
            for trigram in trigrams:
                source_cluster = trigram[0]  # First element is source cluster
                pattern = trigram  # Full 3-gram pattern
                
                self.transitions_3gram[source_cluster][pattern] += 1
        
        # Process 3-gram results with special self-loop handling
        self._process_3gram_results()
    
    def _process_2gram_results(self):
        """Process 2-gram transition results, separating self-loops and external transitions"""
        print("\nProcessing 2-gram transition results...")
        
        for cluster_id in range(self.k):
            transitions = self.transitions_2gram[cluster_id]
            total_transitions = sum(transitions.values())
            
            if total_transitions > 0:
                # Separate self-loops and external transitions
                self_loop_count = transitions.get(cluster_id, 0)
                external_transitions = {}
                
                for target, count in transitions.items():
                    if target != cluster_id:  # External transitions
                        external_transitions[target] = count
                
                # Calculate probabilities
                self_loop_prob = self_loop_count / total_transitions if total_transitions > 0 else 0
                
                external_probs = {}
                for target, count in external_transitions.items():
                    external_probs[target] = count / total_transitions
                
                # Sort external transitions by probability, take top 5
                sorted_external = sorted(external_probs.items(), key=lambda x: x[1], reverse=True)[:5]
                
                # Prepare all transitions (self-loop + external) sorted by count from highest to lowest
                all_transitions = []
                
                # Add self-loop
                if self_loop_count > 0:
                    all_transitions.append({
                        'type': 'self_loop',
                        'pattern': (cluster_id, cluster_id),
                        'target': cluster_id,
                        'count': self_loop_count,
                        'probability': self_loop_prob
                    })
                
                # Add external transitions
                for target, prob in sorted_external:
                    count = external_transitions[target]
                    all_transitions.append({
                        'type': 'external',
                        'pattern': (cluster_id, target),
                        'target': target,
                        'count': count,
                        'probability': prob
                    })
                
                # Sort by count from highest to lowest
                all_transitions.sort(key=lambda x: x['count'], reverse=True)
                
                self.transitions_2gram[cluster_id] = {
                    'total_count': total_transitions,
                    'self_loop_count': self_loop_count,
                    'self_loop_probability': self_loop_prob,
                    'all_transitions': all_transitions,  # Sorted by frequency from highest to lowest
                    'raw_counts': transitions
                }
            else:
                self.transitions_2gram[cluster_id] = {
                    'total_count': 0,
                    'self_loop_count': 0,
                    'self_loop_probability': 0,
                    'all_transitions': [],
                    'raw_counts': {}
                }
    
    def _process_3gram_results(self):
        """Process 3-gram transition results with self-loop definition n->n->n"""
        print("\nProcessing 3-gram transition results...")
        
        for cluster_id in range(self.k):
            transitions = self.transitions_3gram[cluster_id]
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
                sorted_others = sorted(other_probs.items(), key=lambda x: x[1], reverse=True)[:5]  # Top 5 other patterns
                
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
                
                self.transitions_3gram[cluster_id] = {
                    'total_count': total_transitions,
                    'self_loop_count': self_loop_total,
                    'self_loop_probability': self_loop_prob,
                    'all_transitions': all_transitions,  # Sorted by frequency from highest to lowest
                    'raw_counts': transitions,
                    'self_loop_patterns': self_loop_patterns,
                    'other_patterns': other_patterns
                }
            else:
                self.transitions_3gram[cluster_id] = {
                    'total_count': 0,
                    'self_loop_count': 0,
                    'self_loop_probability': 0,
                    'all_transitions': [],
                    'raw_counts': {},
                    'self_loop_patterns': {},
                    'other_patterns': {}
                }
    
    def visualize_transitions(self, gram_type='2gram', save_path=None):
        """Visualize transition patterns with unified format for both 2-gram and 3-gram"""
        print(f"Creating {gram_type} transition bar charts for 32 clusters...")
        
        if gram_type == '2gram':
            data_source = self.transitions_2gram
            title = '2-gram Transition Patterns'
            ylabel = 'Target (sorted by frequency ↓)'
        else:  # 3gram
            data_source = self.transitions_3gram
            title = '3-gram Transition Patterns'
            ylabel = 'Pattern (sorted by frequency ↓)'
        
        # Create 8x4 subplot layout
        fig, axes = plt.subplots(4, 8, figsize=(32, 20))
        fig.suptitle(title, fontsize=22, fontweight='bold', y=0.98)
        
        # Color scheme - from deep to light representing frequency from high to low
        colors = ['#3498db', '#9b59b6', '#e74c3c', '#f39c12']
        
        for cluster_id in range(self.k):
            row = cluster_id // 8
            col = cluster_id % 8
            ax = axes[row, col]
            
            data = data_source[cluster_id]
            all_transitions = data['all_transitions']
            total_count = data['total_count']
            
            if all_transitions and total_count > 0:
                # Separate self-loop and external/other transitions
                self_loop_transitions = [t for t in all_transitions if t['type'] == 'self_loop']
                other_transitions = [t for t in all_transitions if t['type'] in ['external', 'other']]
                
                # Take self-loop (if exists) + top 3 other transitions = max 4 bars
                display_transitions = []
                
                # Add self-loop first (if exists)
                if self_loop_transitions:
                    display_transitions.extend(self_loop_transitions[:1])  # Only first self-loop
                
                # Add top 3 other transitions
                display_transitions.extend(other_transitions[:3])
                
                # Sort all 4 by frequency (count) from high to low
                display_transitions.sort(key=lambda x: x['count'], reverse=True)
                
                # Prepare visualization data
                labels = []
                probs = []
                counts = []
                bar_colors = []
                edge_widths = []
                
                for i, trans in enumerate(display_transitions):
                    if gram_type == '2gram':
                        if trans['type'] == 'self_loop':
                            labels.append(f'Self-loop\n→{trans["target"]}')
                        else:
                            labels.append(f'→{trans["target"]}')
                    else:  # 3gram
                        pattern_str = f"{trans['pattern'][0]}→{trans['pattern'][1]}→{trans['pattern'][2]}"
                        if trans['type'] == 'self_loop':
                            labels.append(f'Self-loop\n{pattern_str}')
                        else:
                            labels.append(f'{pattern_str}')
                    
                    probs.append(trans['probability'])
                    counts.append(trans['count'])
                    
                    # Color according to frequency ranking
                    color_idx = min(i, len(colors) - 1)
                    bar_colors.append(colors[color_idx])
                    
                    # Bold border for self-loop
                    if trans['type'] == 'self_loop':
                        edge_widths.append(3)  # Bold border for self-loop
                    else:
                        edge_widths.append(1)  # Normal border for others
                
                # Create bar chart with individual edge widths
                x_pos = np.arange(len(labels))
                bars = []
                for i in range(len(labels)):
                    bar = ax.bar(x_pos[i], probs[i], 
                               color=bar_colors[i], 
                               alpha=0.8, 
                               edgecolor='black', 
                               linewidth=edge_widths[i])
                    bars.append(bar)
                
                # Set labels
                ax.set_title(f'Cluster {cluster_id}\n({total_count:,} total transitions)', 
                           fontsize=12, fontweight='bold', pad=10)
                ax.set_xlabel(ylabel, fontsize=10)
                ax.set_ylabel('Probability', fontsize=10)
                
                # Set x-axis labels
                ax.set_xticks(x_pos)
                if gram_type == '2gram':
                    ax.set_xticklabels(labels, fontsize=9, rotation=15)
                else:
                    ax.set_xticklabels(labels, fontsize=8, rotation=45, ha='right')
                
                # Add value labels
                for i, (prob, count) in enumerate(zip(probs, counts)):
                    bar = bars[i][0] if isinstance(bars[i], (list, tuple)) else bars[i]
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + max(probs)*0.02,
                           f'{prob:.1%}\n({count:,})',
                           ha='center', va='bottom', fontsize=8, fontweight='bold')
                
                # Set y-axis format
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.0%}'.format(y)))
                ax.set_ylim(0, max(probs) * 1.35 if probs else 1)
                
                # Add grid
                ax.grid(True, alpha=0.3, axis='y', linestyle='--')
                
            else:
                # Empty cluster or no transitions case
                ax.text(0.5, 0.5, f'Cluster {cluster_id}\nNo {gram_type}\nTransitions', 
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
            print(f"{gram_type} transition bar charts for 32 clusters saved to: {save_path}")
            
            # Also save PDF version
            pdf_path = str(save_path).replace('.png', '.pdf')
            plt.savefig(pdf_path, bbox_inches='tight', facecolor='white')
            print(f"PDF version saved to: {pdf_path}")
        
        plt.show()
        return fig
    
    def create_summary_statistics(self, gram_type='2gram'):
        """Create transition statistics summary"""
        print(f"\n=== {gram_type.upper()} Transition Statistics Summary ===")
        
        if gram_type == '2gram':
            data_source = self.transitions_2gram
        else:
            data_source = self.transitions_3gram
        
        # Count transitions for each cluster
        active_clusters = []
        inactive_clusters = []
        total_transitions = 0
        
        for cluster_id in range(self.k):
            data = data_source[cluster_id]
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
            data = data_source[cluster_id]
            self_loop_prob = data['self_loop_probability']
            
            if gram_type == '2gram':
                external_transitions = [t for t in data['all_transitions'] if t['type'] == 'external']
                if external_transitions:
                    top_external = max(external_transitions, key=lambda x: x['count'])
                    print(f"  {idx+1:2d}. Cluster {cluster_id:2d}: {count:8,} transitions, "
                          f"self-loop: {self_loop_prob:.1%}, most frequent external transition → {top_external['target']} ({top_external['probability']:.1%})")
                else:
                    print(f"  {idx+1:2d}. Cluster {cluster_id:2d}: {count:8,} transitions, "
                          f"self-loop: {self_loop_prob:.1%}, no external transitions")
            else:  # 3gram
                other_patterns = [t for t in data['all_transitions'] if t['type'] == 'other']
                if other_patterns:
                    top_patterns = other_patterns[:3]
                    patterns_str = ", ".join([f"{p['pattern'][0]}→{p['pattern'][1]}→{p['pattern'][2]} ({p['probability']:.1%})" for p in top_patterns])
                    print(f"  {idx+1:2d}. Cluster {cluster_id:2d}: {count:8,} transitions, "
                          f"self-loop: {self_loop_prob:.1%}, top 3 patterns: {patterns_str}")
                else:
                    print(f"  {idx+1:2d}. Cluster {cluster_id:2d}: {count:8,} transitions, "
                          f"self-loop: {self_loop_prob:.1%}, no other patterns")
        
        if inactive_clusters:
            print(f"\nInactive clusters: {inactive_clusters}")
        
        # Analyze self-loop statistics
        self_loop_probs = [data_source[c]['self_loop_probability'] for c in range(self.k)]
        print(f"\nSelf-loop statistics:")
        print(f"  Average self-loop probability: {np.mean(self_loop_probs):.1%}")
        print(f"  Highest self-loop probability: {np.max(self_loop_probs):.1%}")
        print(f"  Lowest self-loop probability: {np.min(self_loop_probs):.1%}")
        
        # Analyze transition diversity
        diversity_stats = []
        for cluster_id in range(self.k):
            data = data_source[cluster_id]
            if data['total_count'] > 0:
                num_transitions = len(data['all_transitions'])
                diversity_stats.append(num_transitions)
        
        if diversity_stats:
            print(f"\nTransition diversity statistics:")
            print(f"  Average number of transitions: {np.mean(diversity_stats):.1f}")
            print(f"  Maximum number of transitions: {np.max(diversity_stats)}")
            print(f"  Minimum number of transitions: {np.min(diversity_stats)}")
        
        return {
            'active_clusters': active_clusters,
            'inactive_clusters': inactive_clusters,
            'total_transitions': total_transitions,
            'diversity_stats': diversity_stats,
            'self_loop_stats': self_loop_probs
        }
    
    def save_results(self, save_path=None):
        """Save analysis results"""
        if save_path is None:
            save_path = f"combined_transition_analysis_k{self.k}_results.pkl"
        
        results = {
            'transitions_2gram': self.transitions_2gram,
            'transitions_3gram': self.transitions_3gram,
            'cluster_sequences': {k: v[:10000] for k, v in self.cluster_sequences.items()},  # Save first 10000 samples
            'k': self.k,
            'window_size': self.window_size,
            'summary_2gram': self.create_summary_statistics('2gram'),
            'summary_3gram': self.create_summary_statistics('3gram')
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(results, f)
        print(f"Analysis results saved to: {save_path}")
        
        return save_path
    
    def run_complete_analysis(self):
        """Run complete combined transition analysis"""
        print("Starting combined 2-gram and 3-gram transition pattern analysis...")
        
        # 1. Load data
        if not self.load_models_and_data():
            print("Data loading failed, terminating analysis")
            return
        
        if not self.cluster_sequences:
            print("No available data found")
            return
        
        # 2. Analyze both 2-gram and 3-gram transitions
        self.analyze_2gram_transitions()
        self.analyze_3gram_transitions()
        
        # 3. Create visualizations
        print("\nGenerating 2-gram transition bar charts...")
        output_path_2gram = f'combined_2gram_transitions_k{self.k}.png'
        self.visualize_transitions('2gram', save_path=output_path_2gram)
        
        print("\nGenerating 3-gram transition bar charts...")
        output_path_3gram = f'combined_3gram_transitions_k{self.k}.png'
        self.visualize_transitions('3gram', save_path=output_path_3gram)
        
        # 4. Create statistics summaries
        self.create_summary_statistics('2gram')
        self.create_summary_statistics('3gram')
        
        # 5. Save results
        results_path = self.save_results()
        
        print(f"\nAnalysis completed!")
        print(f"2-gram visualization: {output_path_2gram}")
        print(f"3-gram visualization: {output_path_3gram}")
        print(f"Detailed results: {results_path}")
        
        return output_path_2gram, output_path_3gram, results_path


def main():
    """Main function"""
    print("=== Combined 2-gram and 3-gram Transition Pattern Analysis ===")
    
    # Analyze both 2-gram and 3-gram transition behavior for 32 clusters
    analyzer = CombinedTransitionAnalyzer(k=32, window_size=32)
    
    try:
        analyzer.run_complete_analysis()
    except Exception as e:
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()