import os
import shutil

def rename_txt_files(input_folder):
    # Define output folder name
    output_folder = f"{input_folder}-aug"
    os.makedirs(output_folder, exist_ok=True)  # Create output folder if it does not exist
    
    # Walk through all directories and subdirectories in the input folder
    for root, dirs, files in os.walk(input_folder):
        for filename in files:
            if filename.startswith("video") and filename.endswith(".txt"):  # Ensure correct file pattern
                parts = filename.split("-")
                if len(parts) < 2:
                    continue  # Skip files that do not match the expected pattern

                try:
                    # Extract the numeric part of the filename
                    number_part = int(parts[0][5:])  # Extract number from 'videoXX'
                    if 81 <= number_part <= 85:
                        new_number = number_part + 18  # Shift the numbering
                        new_filename = f"video{new_number:02d}-{'-'.join(parts[1:])}"
                        
                        # Create the corresponding subfolder structure in the output folder
                        relative_path = os.path.relpath(root, input_folder)  # Get relative path from input to current directory
                        output_subfolder = os.path.join(output_folder, relative_path)
                        os.makedirs(output_subfolder, exist_ok=True)  # Create subfolder if it doesn't exist
                        
                        # Define input and output file paths
                        src_path = os.path.join(root, filename)
                        dest_path = os.path.join(output_subfolder, new_filename)
                        
                        # Copy and rename the file
                        shutil.copy2(src_path, dest_path)
                        print(f"Renamed: {filename} -> {new_filename}")
                except ValueError:
                    continue  # Skip files with incorrect numeric formats

if __name__ == "__main__":
    input_directory = "/home/imt/data/cholec80data_gen/superresolution/annotations"  # Change this to your actual input folder path
    rename_txt_files(input_directory)
