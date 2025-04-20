#!/usr/bin/env python3
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rc('text', usetex=False)
mpl.rc('font', family='serif')

def main():
    # Hardcoded path to the pickle file
    pickle_file = "/home/imt/data/cholec80data_tecno_1fps/cholec80/dataframes/cholec_split_250px_25fps.pkl"
    
    # Hardcoded output directory and file path for the bar chart
    output_dir = "/home/imt/Documents/FA_Charlotta/figures"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "class_distribution.png")
    
    # Load the pickle file into a DataFrame
    try:
        df = pd.read_pickle(pickle_file)
    except Exception as e:
        print(f"Error loading pickle file: {e}")
        return

    # Check if the "class" column exists
    if "class" not in df.columns:
        print(f"Error: 'class' column not found. Available columns: {df.columns.tolist()}")
        return

    # Count the occurrences of each class (assumed to be integers 0 through 6)
    class_counts = df["class"].value_counts().sort_index()
    # Ensure counts for classes 0 to 6 exist
    result = [int(class_counts.get(i, 0)) for i in range(7)]
    
    print("Class counts (sorted by class 0-6):")
    print(result)
    
    # Create a bar chart with custom x-axis labels ("P1", "P2", ..., "P7")
    phases = ["P" + str(i+1) for i in range(7)]
    plt.figure(figsize=(8, 6))
    plt.bar(phases, result, color='Steelblue', alpha=0.7)

    plt.xlabel("Phase", fontsize=16)
    plt.ylabel("Number of images", fontsize=16)
    
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)

    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    # Save and display the plot
    plt.savefig(output_path)
    print(f"Bar chart saved as '{output_path}'.")
    plt.show()

if __name__ == "__main__":
    main()
