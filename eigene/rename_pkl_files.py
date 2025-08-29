import os

def rename_files_in_folder(folder_path):
    # Iterate through all files in the given folder
    for filename in os.listdir(folder_path):
        # Check if the filename matches the pattern 'video_X_...' where X is a single digit
        if filename.startswith("video_") and filename[6].isdigit() and len(filename.split("_")[1]) == 1:
            new_filename = filename.replace("video_", "video_0", 1)
            
            # Create the full path for the old and new file
            old_file_path = os.path.join(folder_path, filename)
            new_file_path = os.path.join(folder_path, new_filename)
            
            # Rename the file
            os.rename(old_file_path, new_file_path)
            print(f"File renamed: {filename} -> {new_filename}")

# Example: Run the script by providing the folder path
folder_path = "/home/imt/Documents/MA_Julen/venv/tecno/Charlotta/TeCNO-master-og/logs/250326-090757_FeatureExtraction_Cholec80FeatureExtract_cnn_TwoHeadResNet50Model/cholec80_pickle_export/25.0fps"  # Replace with the actual folder path
rename_files_in_folder(folder_path)