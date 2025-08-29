import os
import re
from PIL import Image

# Set the base folder path here
BASE_FOLDER = "/home/imt/data/cholec80data_gen/superresolution/frames"  # Change this to your actual folder path

def rename_and_convert_images_in_folders(base_folder):
    for root, dirs, files in os.walk(base_folder):
        # Filter and sort image files based on their numeric prefix
        image_files = sorted([f for f in files if re.match(r'\d+_Super_Resolution\.jpg$', f)], key=lambda x: int(x.split('_')[0]))
        
        for index, filename in enumerate(image_files):
            old_path = os.path.join(root, filename)
            new_filename = f"{index:05d}.png"
            new_path = os.path.join(root, new_filename)
            
            # Open the JPG file and save it as a PNG
            with Image.open(old_path) as img:
                img.save(new_path, "PNG")
            os.remove(old_path)  # Remove the old JPG file
            
            print(f"Converted and Renamed: {old_path} -> {new_path}")

if __name__ == "__main__":
    if os.path.exists(BASE_FOLDER):
        rename_and_convert_images_in_folders(BASE_FOLDER)
    else:
        print("The specified path does not exist.")