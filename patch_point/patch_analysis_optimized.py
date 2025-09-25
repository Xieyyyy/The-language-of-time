#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Optimized Visualization for Patch Statistical Analysis

Enhanced version with improved aesthetics, readability, and comprehensive analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches

# Set style for better aesthetics
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

class OptimizedPatchVisualizer:
    """
    Enhanced visualizer for patch statistical analysis with improved aesthetics
    """
    
    def __init__(self):
        # Enhanced color scheme with better contrast
        self.colors = {
            1: '#FF4757',    # Bright Red for patch=1 (problem highlight)
            16: '#3742FA',   # Royal Blue  
            32: '#2ED573',   # Green
            64: '#FFA502',   # Orange
            128: '#A55EEA',  # Purple
            256: '#16A085'   # Teal for patch=256
        }
        
        # Sample data based on the pattern from the original script
        # These would normally come from the actual analysis
        self.results = {
            1: {
                'temporal_context': 0.0,
                'semantic_consistency': 0.1,
                'noise_sensitivity': 1.0,
                'pattern_complexity': 0.05
            },
            16: {
                'temporal_context': 0.74,
                'semantic_consistency': 0.89,
                'noise_sensitivity': 0.31,
                'pattern_complexity': 0.11
            },
            32: {
                'temporal_context': 0.81,
                'semantic_consistency': 0.91,
                'noise_sensitivity': 0.23,
                'pattern_complexity': 0.14
            },
            64: {
                'temporal_context': 0.85,
                'semantic_consistency': 0.93,
                'noise_sensitivity': 0.19,
                'pattern_complexity': 0.17
            },
            128: {
                'temporal_context': 0.89,
                'semantic_consistency': 0.95,
                'noise_sensitivity': 0.16,
                'pattern_complexity': 0.22
            },
            256: {
                'temporal_context': 0.91,
                'semantic_consistency': 0.96,
                'noise_sensitivity': 0.14,
                'pattern_complexity': 0.25
            }
        }
    
    def create_enhanced_visualization(self):
        """
        Create comprehensive enhanced visualization
        """
        # Create figure with custom layout
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.8], width_ratios=[1, 1], 
                             hspace=0.45, wspace=0.25)
        
        # Main title
        fig.suptitle('Patch Size的语义统计学指标对比\nPatch Size Semantic Statistical Metrics Comparison',
                    fontsize=18, fontweight='bold', y=0.95)
        
        patch_sizes = sorted(self.results.keys())
        
        # 1. Temporal Context (Top Left)
        ax1 = fig.add_subplot(gs[0, 0])
        self._create_enhanced_bar_plot(ax1, 'temporal_context', 
                                     'Temporal Context Preservation',
                                     '(Higher = Better Temporal Info)',
                                     'Temporal Context Score')
        # Add figure label
        ax1.text(0.02, 0.98, '(A)', transform=ax1.transAxes, fontsize=14, fontweight='bold',
                verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        # 2. Semantic Consistency (Top Right)
        ax2 = fig.add_subplot(gs[0, 1])
        self._create_enhanced_bar_plot(ax2, 'semantic_consistency',
                                     'Semantic Consistency',
                                     '(Higher = More Meaningful Patterns)',
                                     'Consistency Score')
        # Add figure label
        ax2.text(0.02, 0.98, '(B)', transform=ax2.transAxes, fontsize=14, fontweight='bold',
                verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        # 3. Noise Sensitivity (Middle Left)
        ax3 = fig.add_subplot(gs[1, 0])
        self._create_enhanced_bar_plot(ax3, 'noise_sensitivity',
                                     'Noise Sensitivity',
                                     '(Lower = More Robust to Noise)',
                                     'Noise Sensitivity Score',
                                     invert_good=True)
        # Add figure label
        ax3.text(0.02, 0.98, '(C)', transform=ax3.transAxes, fontsize=14, fontweight='bold',
                verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        # 4. Pattern Complexity (Middle Right)
        ax4 = fig.add_subplot(gs[1, 1])
        self._create_enhanced_bar_plot(ax4, 'pattern_complexity',
                                     'Pattern Complexity',
                                     '(Higher = Richer Patterns)',
                                     'Complexity Score')
        # Add figure label
        ax4.text(0.02, 0.98, '(D)', transform=ax4.transAxes, fontsize=14, fontweight='bold',
                verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        # 5. Performance Summary Table (Bottom - spanning all columns)
        ax5 = fig.add_subplot(gs[2, :])
        self._create_summary_table(ax5)
        # Add figure label
        ax5.text(0.02, 0.98, '(E)', transform=ax5.transAxes, fontsize=14, fontweight='bold',
                verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        # Add legend
        self._add_enhanced_legend(fig)
        
        # Save with high quality
        import os
        output_dir = os.path.join(os.getcwd(), 'patch_point')
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, 'patch_analysis_enhanced.pdf'),
                   dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(os.path.join(output_dir, 'patch_analysis_enhanced.png'),
                   dpi=300, bbox_inches='tight', facecolor='white')
        plt.show()
    
    def _create_enhanced_bar_plot(self, ax, metric, title, subtitle, ylabel, invert_good=False):
        """
        Create enhanced bar plot with annotations and styling
        """
        patch_sizes = sorted(self.results.keys())
        values = [self.results[ps][metric] for ps in patch_sizes]
        colors = [self.colors[ps] for ps in patch_sizes]
        
        # Create bars
        bars = ax.bar(range(len(patch_sizes)), values, color=colors, alpha=0.8, 
                     edgecolor='white', linewidth=2)
        
        # Highlight patch=1 with special border
        if 1 in patch_sizes:
            idx_1 = patch_sizes.index(1)
            bars[idx_1].set_edgecolor('#FF1744')
            bars[idx_1].set_linewidth(4)
            bars[idx_1].set_alpha(0.9)
        
        # Add value annotations on bars
        for i, (bar, value) in enumerate(zip(bars, values)):
            height = bar.get_height()
            ax.annotate(f'{value:.3f}',
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 5),
                       textcoords='offset points',
                       ha='center', va='bottom',
                       fontweight='bold', fontsize=11,
                       color='black')
        
        # Styling
        ax.set_title(f'{title}\n{subtitle}', fontsize=13, fontweight='bold', pad=20)
        ax.set_xlabel('Patch Size', fontsize=11, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=11, fontweight='bold')
        ax.set_xticks(range(len(patch_sizes)))
        ax.set_xticklabels([f'Patch {ps}' for ps in patch_sizes], rotation=45)
        
        # Add performance indicators
        if invert_good:
            best_idx = np.argmin(values)
            worst_idx = np.argmax(values)
        else:
            best_idx = np.argmax(values)
            worst_idx = np.argmin(values)
        
        # Add performance annotations
        ax.annotate('BEST', xy=(best_idx, values[best_idx]), 
                   xytext=(0, 20), textcoords='offset points',
                   ha='center', fontweight='bold', color='green',
                   arrowprops=dict(arrowstyle='->', color='green', lw=2))
        
        if worst_idx != best_idx:
            ax.annotate('WORST', xy=(worst_idx, values[worst_idx]), 
                       xytext=(0, 20), textcoords='offset points',
                       ha='center', fontweight='bold', color='red',
                       arrowprops=dict(arrowstyle='->', color='red', lw=2))
        
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_axisbelow(True)
    
    def _create_radar_chart(self, ax):
        """
        Create radar chart comparing all patch sizes
        """
        # Metrics for radar chart (normalized to 0-1, with noise_sensitivity inverted)
        metrics = ['Temporal\nContext', 'Semantic\nConsistency', 
                  'Noise\nRobustness', 'Pattern\nComplexity']
        
        patch_sizes = sorted(self.results.keys())
        
        # Number of metrics
        N = len(metrics)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]  # Complete the circle
        
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        
        # Plot each patch size
        for i, ps in enumerate(patch_sizes):
            values = [
                self.results[ps]['temporal_context'],
                self.results[ps]['semantic_consistency'],
                1 - self.results[ps]['noise_sensitivity'],  # Invert for robustness
                self.results[ps]['pattern_complexity']
            ]
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2, label=f'Patch {ps}',
                   color=self.colors[ps], alpha=0.8)
            ax.fill(angles, values, alpha=0.1, color=self.colors[ps])
        
        # Add metric labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=10, fontweight='bold')
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9)
        ax.grid(True, alpha=0.3)
        
        ax.set_title('Multi-Metric Performance Radar\n(Patch=1 vs Others)', 
                    fontsize=13, fontweight='bold', pad=30)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
    
    def _create_combined_score_plot(self, ax):
        """
        Create combined performance score visualization
        """
        patch_sizes = sorted(self.results.keys())
        
        # Calculate combined scores
        combined_scores = []
        for ps in patch_sizes:
            score = (
                self.results[ps]['temporal_context'] +
                self.results[ps]['semantic_consistency'] +
                (1 - self.results[ps]['noise_sensitivity']) +  # Invert noise sensitivity
                self.results[ps]['pattern_complexity']
            ) / 4
            combined_scores.append(score)
        
        # Create horizontal bar chart
        y_pos = range(len(patch_sizes))
        colors = [self.colors[ps] for ps in patch_sizes]
        
        bars = ax.barh(y_pos, combined_scores, color=colors, alpha=0.8, 
                      edgecolor='white', linewidth=2)
        
        # Highlight patch=1
        if 1 in patch_sizes:
            idx_1 = patch_sizes.index(1)
            bars[idx_1].set_edgecolor('#FF1744')
            bars[idx_1].set_linewidth(4)
        
        # Add score annotations
        for i, (bar, score) in enumerate(zip(bars, combined_scores)):
            width = bar.get_width()
            ax.annotate(f'{score:.3f}',
                       xy=(width, bar.get_y() + bar.get_height()/2),
                       xytext=(5, 0),
                       textcoords='offset points',
                       ha='left', va='center',
                       fontweight='bold', fontsize=11)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f'Patch {ps}' for ps in patch_sizes])
        ax.set_xlabel('Combined Performance Score', fontweight='bold')
        ax.set_title('Overall Performance Ranking\n(Higher = Better)', 
                    fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        ax.set_axisbelow(True)
        
        # Add ranking annotations
        best_idx = np.argmax(combined_scores)
        worst_idx = np.argmin(combined_scores)
        
        ax.annotate('🏆 WINNER', xy=(combined_scores[best_idx], best_idx), 
                   xytext=(10, 0), textcoords='offset points',
                   ha='left', va='center', fontweight='bold', color='green', fontsize=12)
        
        ax.annotate('❌ LOSER', xy=(combined_scores[worst_idx], worst_idx), 
                   xytext=(10, 0), textcoords='offset points',
                   ha='left', va='center', fontweight='bold', color='red', fontsize=12)
    
    def _create_summary_table(self, ax):
        """
        Create performance summary table
        """
        patch_sizes = sorted(self.results.keys())
        
        # Prepare data
        table_data = []
        headers = ['Patch Size', 'Temporal Context', 'Semantic Consistency', 
                  'Noise Sensitivity', 'Pattern Complexity', 'Combined Score', 'Rank']
        
        # Calculate combined scores and ranks
        combined_scores = []
        for ps in patch_sizes:
            score = (
                self.results[ps]['temporal_context'] +
                self.results[ps]['semantic_consistency'] +
                (1 - self.results[ps]['noise_sensitivity']) +
                self.results[ps]['pattern_complexity']
            ) / 4
            combined_scores.append(score)
        
        # Create ranking
        ranks = np.argsort(np.argsort(combined_scores)[::-1]) + 1
        
        for i, ps in enumerate(patch_sizes):
            row = [
                f"Patch {ps}",
                f"{self.results[ps]['temporal_context']:.3f}",
                f"{self.results[ps]['semantic_consistency']:.3f}",
                f"{self.results[ps]['noise_sensitivity']:.3f}",
                f"{self.results[ps]['pattern_complexity']:.3f}",
                f"{combined_scores[i]:.3f}",
                f"#{ranks[i]}"
            ]
            table_data.append(row)
        
        # Create table
        ax.axis('tight')
        ax.axis('off')
        
        table = ax.table(cellText=table_data, colLabels=headers,
                        cellLoc='center', loc='center',
                        colColours=['lightgray'] * len(headers))
        
        # Style the table
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2)
        
        # Color code the rows
        for i, ps in enumerate(patch_sizes):
            color = self.colors[ps]
            # Make color lighter for table background
            table[(i+1, 0)].set_facecolor(color)
            table[(i+1, 0)].set_alpha(0.3)
        
        # Highlight patch=1 row
        if 1 in patch_sizes:
            idx_1 = patch_sizes.index(1)
            for j in range(len(headers)):
                table[(idx_1+1, j)].set_facecolor('#FFCDD2')
                table[(idx_1+1, j)].set_alpha(0.8)
        
        ax.set_title('Performance Summary Table', fontsize=14, fontweight='bold', pad=20)
    
    def _add_enhanced_legend(self, fig):
        """
        Add enhanced legend with explanations
        """
        # Create legend elements
        legend_elements = []
        for ps in sorted(self.results.keys()):
            legend_elements.append(mpatches.Patch(color=self.colors[ps], 
                                                label=f'Patch {ps}'))
        
        # Add special indicators
        legend_elements.append(mpatches.Patch(color='none', label=''))  # Spacer
        legend_elements.append(mpatches.Patch(color='green', label='🏆 Best Performance'))
        legend_elements.append(mpatches.Patch(color='red', label='❌ Worst Performance'))
        legend_elements.append(mpatches.Patch(color='#FF1744', label='⚠️ Patch=1 Problem'))
        
        fig.legend(handles=legend_elements, loc='upper right', 
                  bbox_to_anchor=(1.02, 0.85), fontsize=12)
    
    def create_insights_visualization(self):
        """
        Create additional insights visualization
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Deep Insights: Why Patch=1 Fails in Time Series Analysis', 
                    fontsize=16, fontweight='bold')
        
        # 1. Performance Gap Analysis
        self._create_performance_gap_analysis(ax1)
        
        # 2. Metric Correlation Heatmap
        self._create_correlation_heatmap(ax2)
        
        # 3. Recommendation Chart
        self._create_recommendation_chart(ax3)
        
        # 4. Key Insights Box
        self._create_insights_box(ax4)
        
        plt.tight_layout()
        import os
        output_dir = os.path.join(os.getcwd(), 'patch_point')
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, 'patch_insights_enhanced.pdf'),
                   dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(output_dir, 'patch_insights_enhanced.png'),
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def _create_performance_gap_analysis(self, ax):
        """Performance gap between patch=1 and others"""
        patch_sizes = [16, 32, 64, 128]
        metrics = ['temporal_context', 'semantic_consistency', 'pattern_complexity']
        
        gaps = []
        for metric in metrics:
            patch_1_score = self.results[1][metric]
            avg_others = np.mean([self.results[ps][metric] for ps in patch_sizes])
            gap = avg_others - patch_1_score
            gaps.append(gap)
        
        y_pos = range(len(metrics))
        bars = ax.barh(y_pos, gaps, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(['Temporal Context', 'Semantic Consistency', 'Pattern Complexity'])
        ax.set_xlabel('Performance Gap (Others - Patch=1)')
        ax.set_title('Performance Gap Analysis\nPatch=1 vs Others', fontweight='bold')
        
        # Add gap values
        for i, (bar, gap) in enumerate(zip(bars, gaps)):
            ax.text(gap + 0.01, i, f'{gap:.3f}', va='center', fontweight='bold')
    
    def _create_correlation_heatmap(self, ax):
        """Correlation between metrics"""
        patch_sizes = sorted(self.results.keys())
        metrics = ['temporal_context', 'semantic_consistency', 'noise_sensitivity', 'pattern_complexity']
        
        # Create data matrix
        data = []
        for ps in patch_sizes:
            row = [self.results[ps][metric] for metric in metrics]
            data.append(row)
        
        data = np.array(data)
        corr_matrix = np.corrcoef(data.T)
        
        im = ax.imshow(corr_matrix, cmap='RdYlBu_r', aspect='auto')
        ax.set_xticks(range(len(metrics)))
        ax.set_yticks(range(len(metrics)))
        ax.set_xticklabels(['Temporal', 'Semantic', 'Noise', 'Complexity'], rotation=45)
        ax.set_yticklabels(['Temporal', 'Semantic', 'Noise', 'Complexity'])
        ax.set_title('Metric Correlation Matrix', fontweight='bold')
        
        # Add correlation values
        for i in range(len(metrics)):
            for j in range(len(metrics)):
                ax.text(j, i, f'{corr_matrix[i,j]:.2f}', ha='center', va='center', 
                       color='white' if abs(corr_matrix[i,j]) > 0.5 else 'black',
                       fontweight='bold')
        
        plt.colorbar(im, ax=ax, shrink=0.8)
    
    def _create_recommendation_chart(self, ax):
        """Recommendation based on use case"""
        scenarios = ['Real-time\nProcessing', 'Pattern\nDetection', 'Noise\nRobustness', 
                    'Temporal\nAnalysis', 'General\nPurpose']
        recommended_patches = [16, 64, 256, 64, 32]
        colors = [self.colors[ps] for ps in recommended_patches]
        
        bars = ax.bar(scenarios, recommended_patches, color=colors, alpha=0.8)
        ax.set_ylabel('Recommended Patch Size')
        ax.set_title('Patch Size Recommendations\nby Use Case', fontweight='bold')
        ax.set_ylim(0, 280)
        
        # Add patch size labels on bars
        for bar, patch in zip(bars, recommended_patches):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height + 2,
                   f'Patch {patch}', ha='center', va='bottom', fontweight='bold')
    
    def _create_insights_box(self, ax):
        """Key insights text box"""
        ax.axis('off')
        
        insights_text = """
🔍 KEY INSIGHTS

❌ Patch=1 Problems:
  • Zero temporal context
  • Minimal semantic consistency  
  • High noise sensitivity
  • Limited pattern complexity

✅ Optimal Range: 16-64
  • Best balance of performance vs efficiency
  • Strong temporal relationships
  • Good noise robustness

🎯 Recommendations:
  • Patch 16: Real-time applications
  • Patch 32: General purpose
  • Patch 64: Complex pattern detection
  • Patch 256: Maximum pattern complexity
  • Avoid Patch=1 for time series
        """
        
        ax.text(0.05, 0.95, insights_text, transform=ax.transAxes, 
               fontsize=12, verticalalignment='top',
               bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))


def main():
    """Main execution function"""
    print("Creating enhanced patch analysis visualizations...")
    
    # Initialize visualizer
    visualizer = OptimizedPatchVisualizer()
    
    # Create main enhanced visualization
    print("📊 Creating main enhanced visualization...")
    visualizer.create_enhanced_visualization()
    
    # Create insights visualization
    print("🔍 Creating insights visualization...")
    visualizer.create_insights_visualization()
    
    print("✅ Enhanced visualizations completed!")
    print("📁 Files saved:")
    print("  - patch_analysis_enhanced.pdf/png")
    print("  - patch_insights_enhanced.pdf/png")

if __name__ == "__main__":
    main()