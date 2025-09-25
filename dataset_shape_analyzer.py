#!/usr/bin/env python3
"""
Dataset shape analyzer for normalized time series datasets.
Analyzes all CSV files in the normalized directory and extracts basic statistics.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import os

def analyze_dataset(file_path):
    """Analyze a single dataset and return its statistics."""
    try:
        # Read the CSV file
        df = pd.read_csv(file_path, header=None)
        
        # Basic shape information
        rows, cols = df.shape
        
        # Data type analysis
        dtype_info = df.dtypes.value_counts().to_dict()
        
        # Basic statistics
        total_values = df.size
        non_null_values = df.count().sum()
        null_values = total_values - non_null_values
        
        # Memory usage
        memory_usage = df.memory_usage(deep=True).sum() / (1024 * 1024)  # MB
        
        # Value range analysis (for numeric columns)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            min_val = df[numeric_cols].min().min()
            max_val = df[numeric_cols].max().max()
            mean_val = df[numeric_cols].mean().mean()
        else:
            min_val = max_val = mean_val = None
        
        return {
            'filename': file_path.name,
            'rows': rows,
            'columns': cols,
            'total_values': total_values,
            'non_null_values': non_null_values,
            'null_values': null_values,
            'null_percentage': (null_values / total_values * 100) if total_values > 0 else 0,
            'memory_mb': round(memory_usage, 2),
            'min_value': round(min_val, 4) if min_val is not None else None,
            'max_value': round(max_val, 4) if max_val is not None else None,
            'mean_value': round(mean_val, 4) if mean_val is not None else None,
            'dtypes': dtype_info
        }
    
    except Exception as e:
        return {
            'filename': file_path.name,
            'error': str(e)
        }

def main():
    normalized_dir = Path(os.path.join(os.getcwd(), "normalized"))
    
    if not normalized_dir.exists():
        print(f"Directory {normalized_dir} does not exist!")
        return
    
    # Get all CSV files
    csv_files = list(normalized_dir.glob("*.csv"))
    print(f"Found {len(csv_files)} CSV files in {normalized_dir}")
    
    results = []
    
    for csv_file in sorted(csv_files):
        print(f"Analyzing {csv_file.name}...")
        result = analyze_dataset(csv_file)
        results.append(result)
    
    # Print results in a structured format
    print("\n" + "="*100)
    print("DATASET ANALYSIS RESULTS")
    print("="*100)
    
    for result in results:
        if 'error' in result:
            print(f"\n{result['filename']}: ERROR - {result['error']}")
        else:
            print(f"\n{result['filename']}:")
            print(f"  Shape: {result['rows']} rows × {result['columns']} columns")
            print(f"  Total values: {result['total_values']:,}")
            print(f"  Non-null values: {result['non_null_values']:,}")
            print(f"  Null values: {result['null_values']:,} ({result['null_percentage']:.2f}%)")
            print(f"  Memory usage: {result['memory_mb']} MB")
            if result['min_value'] is not None:
                print(f"  Value range: [{result['min_value']}, {result['max_value']}]")
                print(f"  Mean value: {result['mean_value']}")
    
    return results

if __name__ == "__main__":
    results = main()