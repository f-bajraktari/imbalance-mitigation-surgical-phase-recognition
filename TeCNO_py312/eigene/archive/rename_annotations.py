import os
import shutil

def rename_txt_files(input_folder):
    # Define output folder name
    output_folder = f"{input_folder}-aug"
    os.makedirs(output_folder, exist_ok=True)  # Create output folder if it does not exist
    
    # Iterate through all files in the input folder
    for filename in os.listdir(input_folder):
        if filename.startswith("video") and filename.endswith(".txt"):  # Ensure correct file pattern
            parts = filename.split("-")
            if len(parts) < 2:
                continue  # Skip files that do not match the expected pattern
            
            try:
                # Extract the numeric part of the filename
                number_part = int(parts[0][5:])  # Extract number from 'videoXX'
                if 80 <= number_part <= 160:
                    new_number = number_part + 80  # Shift the numbering
                    new_filename = f"video{new_number:02d}-{'-'.join(parts[1:])}"
                    
                    # Define input and output file paths
                    src_path = os.path.join(input_folder, filename)
                    dest_path = os.path.join(output_folder, new_filename)
                    
                    # Copy and rename the file
                    shutil.copy2(src_path, dest_path)
                    print(f"Renamed: {filename} -> {new_filename}")
            except ValueError:
                continue  # Skip files with incorrect numeric formats

if __name__ == "__main__":
    input_directory = "/home/imt/data/cholec80data_tecno_5fps/cholec80/aug-id2/tool_annotations"  # Change this to your actual input folder path
    rename_txt_files(input_directory)
