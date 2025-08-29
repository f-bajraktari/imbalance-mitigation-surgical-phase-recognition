import os

def rename_folders(input_folder):
    # Collect all folder names that match the pattern
    folders = []
    for foldername in os.listdir(input_folder):
        folder_path = os.path.join(input_folder, foldername)
        if foldername.startswith("video") and os.path.isdir(folder_path):
            try:
                number_part = int(foldername[5:])
                if 1 <= number_part <= 41:
                    folders.append((number_part, foldername))
            except ValueError:
                continue
    
    # Sort folders by numeric value
    folders.sort()
    
    # Rename folders in ascending order
    for number_part, foldername in folders:
        folder_path = os.path.join(input_folder, foldername)
        new_number = number_part + 280
        new_folder_name = f"video{new_number:02d}"
        new_folder_path = os.path.join(input_folder, new_folder_name)
        
        os.rename(folder_path, new_folder_path)
        print(f"Renamed: {foldername} -> {new_folder_name}")

if __name__ == "__main__":
    input_directory = "/home/imt/data/cholec80data_tecno_1fps/cholec80/augmentation/aug-images/aug-id12"
    rename_folders(input_directory)