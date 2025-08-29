import os
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed

def resize_image(file_path, target_size=(427, 240)):
    """Resize a single image if it is the correct size (854x480)."""
    try:
        with Image.open(file_path) as img:
            # Check if the image is of the expected size (854x480)
            if img.size == (1920, 1080):
                # Resize the image
                resized_img = img.resize(target_size)
                
                # Save the resized image back in the same folder, overwriting the original
                resized_img.save(file_path)
                print(f"Image {file_path} resized to {target_size} and overwritten.")
            else:
                print(f"Image {file_path} does not have the expected size 854x480 and was skipped.")
    except Exception as e:
        print(f"Failed to process {file_path}: {e}")

def resize_images_in_folder(input_folder, target_size=(427, 240)):
    """Resize all PNG images in the given folder and its subfolders."""
    with ThreadPoolExecutor() as executor:
        futures = []
        
        # Walk through the directory and find all PNG images
        for root, dirs, files in os.walk(input_folder):
            for file in files:
                # If the file is a PNG image
                if file.lower().endswith('.png'):
                    file_path = os.path.join(root, file)
                    
                    # Submit the resize task to the executor
                    futures.append(executor.submit(resize_image, file_path, target_size))
        
        # Wait for all futures to complete
        for future in as_completed(futures):
            future.result()

# Example: Run the script by specifying the input folder
input_folder = "/home/imt/data/cholec80data_tecno_5fps/cholec80/images"  # Replace with the actual path to the input folder
resize_images_in_folder(input_folder)
