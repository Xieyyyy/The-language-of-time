import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os
from collections import defaultdict
import random

def load_datasets_and_sample(data_dir, n_samples=30000):
    """
    Load all datasets from patched_datasets_256 and randomly sample n_samples from each
    """
    datasets = []
    dataset_files = list(Path(data_dir).glob('*.npy'))
    
    print(f"Found {len(dataset_files)} dataset files")
    
    for file_path in dataset_files:
        print(f"Loading {file_path.name}...")
        data = np.load(file_path)
        print(f"  Original shape: {data.shape}")
        
        # Randomly sample n_samples
        if len(data) >= n_samples:
            indices = random.sample(range(len(data)), n_samples)
            sampled_data = data[indices]
        else:
            # If dataset has fewer than n_samples, use all data
            sampled_data = data
            print(f"  Warning: Dataset has only {len(data)} samples, using all")
        
        datasets.append(sampled_data)
        print(f"  Sampled shape: {sampled_data.shape}")
    
    # Combine all datasets
    combined_data = np.concatenate(datasets, axis=0)
    print(f"Combined dataset shape: {combined_data.shape}")
    
    return combined_data

def sliding_window_sampling(data, window_size=32, step_size=32):
    """
    Apply sliding window sampling to the data
    """
    print(f"Applying sliding window with size={window_size}, step={step_size}")
    
    windowed_patches = []
    
    for sample in data:
        # sample shape: (256, 1) - each sample is a 256-length patch
        sample_1d = sample.flatten()  # Convert to 1D: (256,)
        
        # Apply sliding window
        for i in range(0, len(sample_1d) - window_size + 1, step_size):
            window = sample_1d[i:i + window_size]
            windowed_patches.append(window)
    
    windowed_data = np.array(windowed_patches)
    print(f"Windowed data shape: {windowed_data.shape}")
    
    return windowed_data

def map_to_cluster_ids(windowed_data, kmeans_model_path):
    """
    Use the pre-trained kmeans model to map patches to cluster IDs
    """
    print(f"Loading kmeans model from {kmeans_model_path}")
    
    with open(kmeans_model_path, 'rb') as f:
        kmeans_model = pickle.load(f)
    
    print(f"Model loaded with {kmeans_model.n_clusters} clusters")
    
    # Predict cluster IDs
    cluster_ids = kmeans_model.predict(windowed_data)
    print(f"Mapped {len(cluster_ids)} patches to cluster IDs")
    print(f"Cluster ID range: {cluster_ids.min()} to {cluster_ids.max()}")
    
    return cluster_ids

def calculate_transition_matrix(cluster_ids):
    """
    Calculate transition probabilities between cluster IDs
    """
    print("Calculating transition matrix...")
    
    n_clusters = len(np.unique(cluster_ids))
    print(f"Number of unique clusters: {n_clusters}")
    
    # Initialize transition count matrix
    transition_counts = np.zeros((n_clusters, n_clusters))
    
    # Count transitions
    for i in range(len(cluster_ids) - 1):
        current_cluster = cluster_ids[i]
        next_cluster = cluster_ids[i + 1]
        transition_counts[current_cluster, next_cluster] += 1
    
    # Convert counts to probabilities
    transition_matrix = np.zeros((n_clusters, n_clusters))
    for i in range(n_clusters):
        row_sum = transition_counts[i].sum()
        if row_sum > 0:
            transition_matrix[i] = transition_counts[i] / row_sum
    
    print("Transition matrix calculated")
    print(f"Transition matrix shape: {transition_matrix.shape}")
    
    return transition_matrix, transition_counts

def plot_transition_matrix(transition_matrix, save_path=None):
    """
    Create and save transition matrix visualization
    """
    plt.figure(figsize=(12, 10))
    
    # Create heatmap with warm colors
    sns.heatmap(transition_matrix, 
                annot=False,  # Too many clusters to annotate
                cmap='YlOrRd',  # Yellow-Orange-Red warm color scheme
                square=True,
                cbar_kws={'label': 'Transition Probability'})
    
    plt.title('Cluster ID Transition Matrix', fontsize=16)
    plt.xlabel('Next Cluster ID', fontsize=14)
    plt.ylabel('Current Cluster ID', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Transition matrix plot saved to {save_path}")
    
    plt.show()
    
    return plt.gcf()

def main():
    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    
    # Define paths using relative paths from script location
    script_dir = Path(__file__).parent
    project_root = script_dir.parent  # Go up one level from grammar/ to project root
    data_dir = project_root / "patched_datasets_256"
    kmeans_model_path = project_root / "kmeans_models_32" / "kmeans_k32.pkl"
    output_dir = script_dir  # Save results in same directory as script (grammar/)
    
    # Create output directory if it doesn't exist
    output_dir.mkdir(exist_ok=True)
    
    print("=== Step 1: Loading and sampling datasets ===")
    combined_data = load_datasets_and_sample(data_dir, n_samples=30000)
    
    print("\n=== Step 2: Sliding window sampling ===")
    windowed_data = sliding_window_sampling(combined_data, window_size=32, step_size=32)
    
    print("\n=== Step 3: Mapping to cluster IDs ===")
    cluster_ids = map_to_cluster_ids(windowed_data, kmeans_model_path)
    
    print("\n=== Step 4: Calculating transition matrix ===")
    transition_matrix, transition_counts = calculate_transition_matrix(cluster_ids)
    
    print("\n=== Step 5: Creating visualization ===")
    plot_save_path = output_dir / "transition_matrix.png"
    fig = plot_transition_matrix(transition_matrix, save_path=plot_save_path)
    
    # Save the transition matrix and related data
    results = {
        'transition_matrix': transition_matrix,
        'transition_counts': transition_counts,
        'cluster_ids': cluster_ids,
        'n_samples': len(cluster_ids)
    }
    
    results_path = output_dir / "transition_analysis_results.pkl"
    with open(results_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"Results saved to {results_path}")
    
    # Print some statistics
    print("\n=== Analysis Summary ===")
    print(f"Total patches processed: {len(cluster_ids)}")
    print(f"Number of unique clusters: {len(np.unique(cluster_ids))}")
    print(f"Transition matrix shape: {transition_matrix.shape}")
    print(f"Non-zero transitions: {np.count_nonzero(transition_matrix)}")
    print(f"Max transition probability: {transition_matrix.max():.4f}")
    print(f"Mean transition probability (non-zero): {transition_matrix[transition_matrix > 0].mean():.4f}")

if __name__ == "__main__":
    main()