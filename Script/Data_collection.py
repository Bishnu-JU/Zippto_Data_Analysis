import pandas as pd
import numpy as np
import os

# Define dataset folder
data_folder = "dataset"

# Get all CSV files
csv_files = [file for file in os.listdir(data_folder)
             if file.endswith(".csv")]

# Dictionary to store datasets
datasets = {}

# Load each CSV file
for file in csv_files:

    file_path = os.path.join(data_folder, file)

    df = pd.read_csv(file_path)

    datasets[file] = df

    print("\nFile Name:", file)
    print("Shape:", df.shape)

    print(df.head())