import pandas as pd
from pathlib import Path

def adjust_frame_column(input_file, output_file):

    # Load the .txt file into a DataFrame
    df = pd.read_csv(input_file, delimiter="\t")

    # Repeat each row 5 times
    df = df.loc[df.index.repeat(5)].reset_index(drop=True)
    
    # Adjust the 'Frame' column to count from 0 in steps of 1
    df['Frame'] = range(len(df))
    
    # Save the modified DataFrame back to a new .txt file
    df.to_csv(output_file, sep="\t", index=False)
    
    print(f"File processed and saved as: {output_file}")

def process_folder(input_folder, output_folder):

    # Ensure the output folder exists
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # Iterate over all .txt files in the input folder
    input_folder = Path(input_folder)
    for txt_file in input_folder.glob("*.txt"):
        # Define the output file path
        output_file = output_folder / txt_file.name
        
        # Process each .txt file
        adjust_frame_column(txt_file, output_file)

if __name__ == "__main__":
    input_folder_path = "/home/imt/data/cholec80data_raw/tool_annotations"  # Path to the folder with .txt files
    output_folder_path = "/home/imt/data/cholec80data_tecno_5fps/cholec80/aug-id2/tool_annotations"  # Path to the output folder
     
    # Process the files in the folder
    process_folder(input_folder_path, output_folder_path)
