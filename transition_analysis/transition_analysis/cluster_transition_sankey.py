import numpy as np
import pickle
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon

def load_ngram_results(results_path):
    """Load n-gram analysis results"""
    print(f"Loading n-gram analysis results: {results_path}")
    with open(results_path, 'rb') as f:
        results = pickle.load(f)
    return results

def extract_transition_data(ngram_stats, n_gram_size=2, min_probability=0.001):
    """Extract transition data for Sankey diagram"""
    print(f"Extracting {n_gram_size}-gram transition data...")
    
    stats = ngram_stats[n_gram_size]
    counts_dict = stats['counts']
    total_count = stats['total_count']
    
    # Extract transitions (excluding self-loops) and self-loops separately
    transitions = []
    source_totals = defaultdict(float)
    target_totals = defaultdict(float)
    self_loops = {}
    
    for pattern, count in counts_dict.items():
        pattern_list = list(pattern)
        probability = count / total_count
        
        # Handle self-loops
        if len(set(pattern_list)) == 1:
            cluster_id = pattern_list[0]
            if cluster_id not in self_loops:
                self_loops[cluster_id] = 0
            self_loops[cluster_id] += probability
            continue
        
        source = pattern_list[0]
        target = pattern_list[-1]  # For n-gram > 2, use the last element as target
        
        # Only include transitions above minimum probability threshold
        if probability >= min_probability:
            transitions.append({
                'source': source,
                'target': target,
                'probability': probability,
                'count': count
            })
            source_totals[source] += probability
            target_totals[target] += probability
    
    # Sort transitions by probability
    transitions.sort(key=lambda x: x['probability'], reverse=True)
    
    print(f"Found {len(transitions)} transitions above {min_probability:.1%} threshold")
    print(f"Found {len(self_loops)} clusters with self-loop patterns")
    
    return transitions, source_totals, target_totals, self_loops

def create_sankey_diagram(transitions, source_totals, target_totals, self_loops,
                         n_gram_size=2, save_path=None, max_transitions=50):
    """Create Sankey diagram for cluster transitions"""
    print(f"Creating Sankey diagram for top {max_transitions} transitions...")
    
    # Take top transitions
    top_transitions = transitions[:max_transitions]
    
    # Get unique source and target clusters
    sources = sorted(set(t['source'] for t in top_transitions))
    targets = sorted(set(t['target'] for t in top_transitions))
    
    # Create figure with proper size
    fig, ax = plt.subplots(figsize=(18, 10))
    
    # Define positions
    left_x = 0.1
    right_x = 0.9
    width = right_x - left_x
    
    # Calculate positions for sources (left side) - equal spacing
    source_height = 0.8 / len(sources)
    source_positions = {}
    y_start = 0.9
    for i, source in enumerate(sources):
        y = y_start - i * source_height
        source_positions[source] = {
            'y_center': y - source_height/2,
            'y_top': y,
            'y_bottom': y - source_height,
            'height': source_height
        }
    
    # Calculate positions for targets (right side) - height proportional to inflow
    max_inflow = max(target_totals.values()) if target_totals else 1
    total_available_height = 0.8
    
    # Normalize target heights to fit within available space
    total_proportional_height = sum(target_totals.get(t, 0.001) for t in targets)
    
    target_positions = {}
    current_y = 0.9
    for target in targets:
        if target in target_totals:
            # Proportional height based on inflow
            proportion = target_totals[target] / total_proportional_height
            height = proportion * total_available_height * 0.9  # Leave some margin
        else:
            # Minimal height for targets with no significant inflow
            proportion = 0.001 / total_proportional_height
            height = proportion * total_available_height * 0.9
        
        # Ensure minimum height for visibility
        height = max(height, 0.015)
        
        target_positions[target] = {
            'y_center': current_y - height/2,
            'y_top': current_y,
            'y_bottom': current_y - height,
            'height': height
        }
        current_y -= height + 0.005  # Smaller gap between targets
    
    # Draw source rectangles (left side)
    for source in sources:
        pos = source_positions[source]
        rect = mpatches.Rectangle((left_x - 0.02, pos['y_bottom']), 0.04, pos['height'],
                                 facecolor='lightcoral', edgecolor='black', alpha=0.8)
        ax.add_patch(rect)
        
        # Get self-loop frequency for this cluster
        self_loop_freq = self_loops.get(source, 0)
        
        # Create label with self-loop frequency
        label = f'Cluster {source}\nSelf-loop: {self_loop_freq:.2%}'
        ax.text(left_x - 0.05, pos['y_center'], label,
               ha='right', va='center', fontsize=9, fontweight='bold')
    
    # Draw target rectangles (right side)  
    for target in targets:
        if target in target_positions:
            pos = target_positions[target]
            rect = mpatches.Rectangle((right_x - 0.02, pos['y_bottom']), 0.04, pos['height'],
                                     facecolor='lightblue', edgecolor='black', alpha=0.8)
            ax.add_patch(rect)
            ax.text(right_x + 0.05, pos['y_center'], f'Cluster {target}',
                   ha='left', va='center', fontsize=10, fontweight='bold')
    
    # Draw transition flows
    colors = plt.cm.viridis(np.linspace(0, 1, len(top_transitions)))
    
    for i, transition in enumerate(top_transitions):
        source = transition['source']
        target = transition['target']
        probability = transition['probability']
        
        if source in source_positions and target in target_positions:
            # Calculate flow thickness
            max_prob = top_transitions[0]['probability']
            flow_thickness = (probability / max_prob) * 0.05
            
            # Source and target positions
            source_pos = source_positions[source]
            target_pos = target_positions[target]
            
            # Create curved flow
            x_points = [left_x + 0.02, left_x + width/3, left_x + 2*width/3, right_x - 0.02]
            y_points = [source_pos['y_center'], source_pos['y_center'], 
                       target_pos['y_center'], target_pos['y_center']]
            
            # Draw flow as a curved polygon
            t = np.linspace(0, 1, 100)
            x_curve = []
            y_curve = []
            
            for t_val in t:
                # Bezier curve interpolation
                x_val = (1-t_val)**3 * x_points[0] + 3*(1-t_val)**2*t_val * x_points[1] + \
                       3*(1-t_val)*t_val**2 * x_points[2] + t_val**3 * x_points[3]
                y_val = (1-t_val)**3 * y_points[0] + 3*(1-t_val)**2*t_val * y_points[1] + \
                       3*(1-t_val)*t_val**2 * y_points[2] + t_val**3 * y_points[3]
                x_curve.append(x_val)
                y_curve.append(y_val)
            
            # Create upper and lower boundaries of the flow
            upper_curve = [(x, y + flow_thickness/2) for x, y in zip(x_curve, y_curve)]
            lower_curve = [(x, y - flow_thickness/2) for x, y in zip(x_curve, y_curve)]
            
            # Combine to create polygon
            polygon_points = upper_curve + lower_curve[::-1]
            
            polygon = Polygon(polygon_points, facecolor=colors[i], alpha=0.6, edgecolor='none')
            ax.add_patch(polygon)
            
            # Add flow label for top transitions
            if i < 10:  # Label top 10 flows
                mid_x = x_points[1] + (x_points[2] - x_points[1]) / 2
                mid_y = y_points[1] + (y_points[2] - y_points[1]) / 2
                ax.text(mid_x, mid_y, f'{probability:.2%}', 
                       ha='center', va='center', fontsize=8, fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    # Set title and labels
    ax.set_title(f'Sankey Diagram: {n_gram_size}-gram Cluster Transitions\n'
                f'(Top {max_transitions} transitions, line thickness ∝ probability)', 
                fontsize=16, fontweight='bold', pad=20)
    
    # Add legend
    legend_elements = [
        mpatches.Rectangle((0, 0), 1, 1, facecolor='lightcoral', alpha=0.8, label='Source Clusters'),
        mpatches.Rectangle((0, 0), 1, 1, facecolor='lightblue', alpha=0.8, label='Target Clusters'),
        mpatches.Patch(color='gray', alpha=0.6, label='Transition Flows')
    ]
    ax.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=3)
    
    # Set axis properties
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # Add source and target labels
    ax.text(left_x, 0.95, 'Source States', ha='center', va='center', 
           fontsize=14, fontweight='bold')
    ax.text(right_x, 0.95, 'Target States\n(height ∝ inflow)', ha='center', va='center', 
           fontsize=14, fontweight='bold')
    
    # Adjust layout manually instead of tight_layout
    plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.15)
    
    # Save figure
    if save_path:
        plt.savefig(str(save_path).replace('.png', '.png'), dpi=300, bbox_inches='tight')
        plt.savefig(str(save_path).replace('.png', '.pdf'), bbox_inches='tight')
        print(f"Sankey diagram saved to: {save_path}")
    
    plt.show()
    return fig

def print_transition_summary(transitions, source_totals, target_totals, self_loops, n_gram_size=2):
    """Print summary of transition patterns"""
    print(f"\n{'='*60}")
    print(f"SANKEY DIAGRAM SUMMARY ({n_gram_size}-grams)")
    print('='*60)
    
    print(f"Top 10 transitions:")
    for i, t in enumerate(transitions[:10]):
        print(f"  {i+1:2d}. Cluster {t['source']:2d} → Cluster {t['target']:2d}: "
              f"{t['probability']:.3%} ({t['count']:,})")
    
    print(f"\nTop 5 source clusters (outflow):")
    top_sources = sorted(source_totals.items(), key=lambda x: x[1], reverse=True)[:5]
    for cluster, outflow in top_sources:
        self_loop_freq = self_loops.get(cluster, 0)
        print(f"  Cluster {cluster:2d}: {outflow:.3%} total outflow | Self-loop: {self_loop_freq:.3%}")
    
    print(f"\nTop 5 target clusters (inflow):")
    top_targets = sorted(target_totals.items(), key=lambda x: x[1], reverse=True)[:5]
    for cluster, inflow in top_targets:
        self_loop_freq = self_loops.get(cluster, 0)
        print(f"  Cluster {cluster:2d}: {inflow:.3%} total inflow | Self-loop: {self_loop_freq:.3%}")
    
    print(f"\nTop 5 clusters by self-loop frequency:")
    top_self_loops = sorted(self_loops.items(), key=lambda x: x[1], reverse=True)[:5]
    for cluster, self_loop_freq in top_self_loops:
        print(f"  Cluster {cluster:2d}: {self_loop_freq:.3%} self-loop frequency")

def main():
    """Main function"""
    print("=== Cluster Transition Sankey Diagram ===")
    
    # Set up matplotlib
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.titlesize'] = 16
    
    # Path settings
    script_dir = Path(__file__).parent
    results_path = script_dir / "ngram_analysis_results.pkl"
    
    # Load data
    results = load_ngram_results(results_path)
    
    # Create Sankey diagrams for different n-gram sizes
    for n_gram_size in [2, 3]:
        print(f"\n{'='*50}")
        print(f"CREATING {n_gram_size}-GRAM SANKEY DIAGRAM")
        print('='*50)
        
        # Extract transition data
        transitions, source_totals, target_totals, self_loops = extract_transition_data(
            results['ngram_stats'], n_gram_size, min_probability=0.001)
        
        # Create Sankey diagram
        output_path = script_dir / f"cluster_transition_sankey_{n_gram_size}gram.png"
        create_sankey_diagram(transitions, source_totals, target_totals, self_loops,
                            n_gram_size, save_path=output_path, max_transitions=30)
        
        # Print summary
        print_transition_summary(transitions, source_totals, target_totals, self_loops, n_gram_size)
    
    print("\nSankey diagram analysis completed!")

if __name__ == "__main__":
    main()