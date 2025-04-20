import os
from pathlib import Path
import subprocess

def video_to_frames(input_video, output_folder, output_fps=5, width=427, height=240):
    """Extract frames from a video, resize them, and save them in the output folder."""
    input_video = Path(input_video)
    output_folder = Path(output_folder)  # Ensure it's a Path object
    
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

def process_single_video(input_video, output_folder):
    """Process a single video file by extracting frames and resizing them."""
    input_video = Path(input_video)
    
    # Generate a specific output folder for the video
    video_output_folder = Path(output_folder) / input_video.stem  # Ensure output_folder is a Path object
    
    # Process the video and extract frames
    video_to_frames(input_video, video_output_folder)

if __name__ == "__main__":
    # Specify the input video and output folder
    input_video_path = "/home/imt/data/cholec80data_raw/videos/video16.mp4"
    output_folder_path = "/home/imt/data/cholec80data_tecno_5fps/cholec80/images/video16"
    
    process_single_video(input_video_path, output_folder_path)
