import os
from pathlib import Path
import subprocess

def video_to_frames(input_video, output_folder, output_fps=25, width=427, height=240):
    input_video = Path(input_video)
    output_folder = Path(output_folder)
    
    # Skip the video if the output folder already exists and is not empty
    if output_folder.exists() and any(output_folder.iterdir()):
        print(f"Skipping {input_video}, as the output folder already exists and is not empty.")
        return
    
    # Create the output folder if it does not exist
    output_folder.mkdir(parents=True, exist_ok=True)

    # Pattern for extracted images
    output_pattern = output_folder / "%05d.png"
    
    # FFMPEG command to extract frames and resize them
    command = [
        'ffmpeg', '-i', str(input_video), '-vf', f"fps={output_fps},scale={width}:{height}",
        '-start_number', '0', str(output_pattern)
    ]
    
    # Execute the command
    subprocess.run(command, check=True)
    print(f"Frames extracted and resized to {width}x{height} and saved in {output_folder} at {output_fps} fps.")

def process_folder(input_folder, output_folder):
    input_folder = Path(input_folder)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # Iterate over all videos in the input folder
    for video_file in input_folder.glob("*.mp4"):  # Additional formats can be added
        video_output_folder = output_folder / video_file.stem
        
        # Skip the video if the output folder already exists
        if video_output_folder.exists() and any(video_output_folder.iterdir()):
            print(f"Skipping {video_file}, as the output folder already exists and is not empty.")
            continue
        
        video_to_frames(video_file, video_output_folder)

if __name__ == "__main__":
    input_folder_path = "/home/vega1/KF_TECNO/CR-Data-Augmentation-main/tecno/cholec80_mixedfps/videos"
    output_folder_path = "/home/vega1/KF_TECNO/CR-Data-Augmentation-main/tecno/cholec80_mixedfps/video_frames"
    
    process_folder(input_folder_path, output_folder_path)
