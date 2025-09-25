import numpy as np
import glob
import os

# Define the directories
dirs = ['patched_datasets_1', 'patched_datasets_16', 'patched_datasets_32', 'patched_datasets_64', 'patched_datasets_128', 'patched_datasets_256']

# Iterate through each directory
for dir_name in dirs:
    print(f'{dir_name}:')
    # Get all .npy files in the directory
    files = glob.glob(f'{dir_name}/*.npy')
    # Sort files for consistent output
    files.sort()
    # Load each file and print its shape
    for file in files:
        try:
            data = np.load(file)
            print(f'  {os.path.basename(file)}: {data.shape}')
        except Exception as e:
            print(f'  {os.path.basename(file)}: Error loading file - {e}')
    print()