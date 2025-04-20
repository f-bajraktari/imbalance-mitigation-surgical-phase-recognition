import pandas as pd
import os
from pathlib import Path

def process_txt_file(input_file, output_file):
    # Load the .txt file into a DataFrame
    df = pd.read_csv(input_file, delimiter="\t")
    
    # Keep only every 5th row starting from row 1 (i.e., index 0)
    df_filtered = df.iloc[::5, :].reset_index(drop=True)

    # Set the 'Frame' column to a new count, starting from 0
    df_filtered['Frame'] = range(len(df_filtered))

    # Remove the last row from the filtered DataFrame
    df_filtered = df_filtered.iloc[:-1]

    # Save the processed file
    df_filtered.to_csv(output_file, sep="\t", index=False)

    print(f"The processed file has been saved: {output_file}")

def process_folder(input_folder, output_folder):
    # Ensure that the output folder exists
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # Iterate through all .txt files in the input folder
    input_folder = Path(input_folder)
    for txt_file in input_folder.glob("*.txt"):
        # Define the output file path
        output_file = output_folder / txt_file.name
        
        # Process each .txt file
        process_txt_file(txt_file, output_file)

if __name__ == "__main__":
    input_folder_path = "/home/imt/data/cholec80data_raw/phase_annotations"  # Path to the folder with .txt files
    output_folder_path = "/home/imt/data/cholec80data_tecno_5fps/cholec80/aug-id2/phase_annotations"  # Path to the output folder
    
    process_folder(input_folder_path, output_folder_path)
