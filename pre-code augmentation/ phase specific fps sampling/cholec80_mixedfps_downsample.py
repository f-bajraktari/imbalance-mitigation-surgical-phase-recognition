#!/usr/bin/env python3
"""
cholec80_mixedfps_downsample.py

This script downsamples 25 FPS frames of videos 01–40 in Cholec80 so that:
  - Phase “CalotTriangleDissection” (phase 2) and “GallbladderDissection” (phase 4)
    are sampled at 1 FPS.
  - The other five “minority” phases are sampled at MINORITY_FPS (e.g. 2 FPS).

It also produces matching phase‐annotation and tool‐annotation files at that
variable sampling rate.

Directory structure (input):
  cholec80_mixedfps/
    video_frames/
      video01/  (contains 00000.png, 00001.png, … at 25 FPS)
      video02/
      …
      video80/
    phase_annotations/
      video01-phase.txt
      video02-phase.txt
      …
      video80-phase.txt
    tool_annotations/
      video01-tool.txt
      video02-tool.txt
      …
      video80-tool.txt

Output (all under cholec80_mixedfps/):
  video_frames_fps{MINORITY_FPS}/
    video01/  (only frames from 01–40, renamed 00000.png, 00001.png, …)
    …
    video40/
  phase_annotations_fps{MINORITY_FPS}/
    video01-phase.txt  (one line per new frame: "<new_idx> <PHASE_NAME>")
    …
    video40-phase.txt
  tool_annotations_fps{MINORITY_FPS}/
    video01-tool.txt   (header + one line per new frame: "<new_idx> <tool flags…>")
    …
    video40-tool.txt

How it works:
  - Read the 25 FPS phase‐annotation (one line per original frame: "<orig_frame> <PHASE_NAME>").
  - Group into “seconds” at frame 0, 25, 50, … to see which phase holds in that second.
  - If that second’s phase is a minority phase → keep MINORITY_FPS samples in [s, s+1) sec.
    If it’s CalotTriangleDissection or GallbladderDissection → keep exactly 1 sample at frame ( second_index * 25 ).
  - Copy or rename the matching PNG from the original folder into the new folder,
    re‐numbered sequentially from 00000.png, 00001.png, …
  - Build a new phase‐annotation file by writing “<new_frame> <PHASE_NAME>” for each kept sample.
  - Build a new tool‐annotation file by expanding each original “second row” into 1 or MINORITY_FPS
    identical rows, each with a new frame index (starting at 0).

Usage:
    python cholec80_mixedfps_downsample.py
"""

import os
import sys
import shutil
from math import ceil

# ─────────── CONFIGURATION ────────────────────────────────────────────────────

# Change this if you want a different minority‐FPS.
MINORITY_FPS = 2

# Where your original “cholec80_mixedfps/” folder sits
ROOT_DIR = "cholec80_mixedfps"

# Phase names (exact strings) that we consider “minority.”
MINORITY_PHASES = {
    "Preparation",
    "ClippingCutting",
    "GallbladderPackaging",
    "CleaningCoagulation",
    "GallbladderRetraction",
}

# Phases “2” and “4” in your description are:
#   2 == "CalotTriangleDissection"
#   4 == "GallbladderDissection"
MAJORITY_PHASES = {
    "CalotTriangleDissection",
    "GallbladderDissection",
}

# Videos 01 through 40 are training. We ignore 41–80 here.
VIDEO_IDS = [f"{i:02d}" for i in range(1, 2)] #41

# ─────────── END CONFIGURATION ────────────────────────────────────────────────


def read_phase_annotation(path_to_phase_txt):
    """
    Reads a phase annotation file (25 FPS) of the form:
        Frame Phase
        0     Preparation
        1     Preparation
        …
    Returns:
        phases: a list of length = (#original_frames) where
                phases[i] = the PHASE_NAME at original frame i.
    """
    phases = []
    with open(path_to_phase_txt, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    # Skip header if it has "Frame" in the first line
    if len(lines) == 0:
        return phases
    if lines[0].strip().startswith("Frame"):
        lines = lines[1:]

    for line in lines:
        # Expect format: "<frame_index> <PHASE_NAME>"
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        # parts[0] = frame index, parts[1] = phase name (no spaces)
        phase_name = parts[1]
        phases.append(phase_name)
    return phases


def read_tool_annotation(path_to_tool_txt):
    """
    Reads a tool annotation file of the form:
        Frame Grasper Bipolar Hook Scissors Clipper Irrigator SpecimenBag
        0     1       0       0    0        0       0         0
        1     1       0       0    0        0       0         0
        2     1       0       0    0        0       0         0
        …
    Each row’s “Frame” is the second‐index (i.e. original “seconds” 0, 1, 2, …).
    Returns:
        header_line (the first line verbatim),
        tool_rows (a list of tuples: [(sec_index, [flags_as_strings]), …])
    """
    tool_rows = []
    with open(path_to_tool_txt, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    if len(lines) == 0:
        return "", []

    header = lines[0]
    for line in lines[1:]:
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        sec = int(parts[0])
        flags = parts[1:]  # e.g. ["1","0","0","0","0","0","0"]
        tool_rows.append((sec, flags))
    return header, tool_rows


def make_dir_if_missing(path):
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)


def downsample_video(video_id: str):
    """
    Downsample one video’s frames + phase‐annotation + tool‐annotation.
    video_id is a string like "01", "02", …, "40".
    """
    print(f"Processing video {video_id} …")

    # ─── Paths for input ────────────────────────────────────────────────────────
    frames_in_dir = os.path.join(ROOT_DIR, "video_frames", f"video{video_id}")
    phase_in_txt = os.path.join(ROOT_DIR, "phase_annotations", f"video{video_id}-phase.txt")
    tool_in_txt = os.path.join(ROOT_DIR, "tool_annotations", f"video{video_id}-tool.txt")

    # ─── Paths for output ───────────────────────────────────────────────────────
    out_frames_dir = os.path.join(ROOT_DIR, f"video_frames_fps{MINORITY_FPS}", f"video{video_id}")
    out_phase_dir = os.path.join(ROOT_DIR, f"phase_annotations_fps{MINORITY_FPS}")
    out_tool_dir = os.path.join(ROOT_DIR, f"tool_annotations_fps{MINORITY_FPS}")
    make_dir_if_missing(out_frames_dir)
    make_dir_if_missing(out_phase_dir)
    make_dir_if_missing(out_tool_dir)

    out_phase_txt = os.path.join(out_phase_dir, f"video{video_id}-phase.txt")
    out_tool_txt = os.path.join(out_tool_dir, f"video{video_id}-tool.txt")

    # ─── Read phase annotations (25 FPS) ────────────────────────────────────────
    phases = read_phase_annotation(phase_in_txt)
    if len(phases) == 0:
        print(f"  → Warning: no phase annotations found in {phase_in_txt}. Skipping.")
        return

    total_original_frames = len(phases)
    total_seconds = ceil(total_original_frames / 25)

    # For each second s = 0…total_seconds-1, we check the phase at original frame f0 = s*25.
    # If s*25 ≥ total_original_frames, we skip (video may not be an exact multiple of 25).
    # Determine fps_for_this_second (1 or MINORITY_FPS), then pick that many samples.

    # Build a list of all “original frame indices” that we will KEEP (in ascending order).
    kept_frame_indices = []

    for s in range(total_seconds):
        f0 = s * 25
        if f0 >= total_original_frames:
            break
        phase_at_f0 = phases[f0]
        if phase_at_f0 in MINORITY_PHASES:
            fps_for_second = MINORITY_FPS
        else:
            fps_for_second = 1  # majority phases

        # Evenly space fps_for_second timestamps over [s, s+1):
        # e.g. for fps=2 → times at s + 0.0, s + 0.5; etc.
        for k in range(fps_for_second):
            # timestamp in seconds:
            t = s + float(k) / fps_for_second
            orig_frame = int(round(t * 25))
            if orig_frame < total_original_frames:
                kept_frame_indices.append(orig_frame)

    # Remove duplicates (if any) and sort:
    kept_frame_indices = sorted(set(kept_frame_indices))
    # Now “kept_frame_indices” is a sorted list of original‐frame indices we copy.

    # ─── Copy and rename PNGs ───────────────────────────────────────────────────
    # Every PNG in “video_frames/videoXX/” is named “00000.png, 00001.png, …” at 25 FPS.
    # We will copy only the ones in kept_frame_indices → into out_frames_dir,
    # renaming them 00000.png, 00001.png, … in sequential order.

    new_phase_lines = []
    for new_idx, orig_idx in enumerate(kept_frame_indices):
        src_png = os.path.join(frames_in_dir, f"{orig_idx:05d}.png")
        dst_png = os.path.join(out_frames_dir, f"{new_idx:05d}.png")
        if not os.path.isfile(src_png):
            print(f"  → Warning: missing {src_png}, skipping that frame.")
            continue
        shutil.copy(src_png, dst_png)

        # Also record the new phase annotation:
        this_phase = phases[orig_idx]
        new_phase_lines.append(f"{new_idx} {this_phase}")

    # Write out the new phase annotation file:
    with open(out_phase_txt, "w", encoding="utf-8") as f_out:
        f_out.write("Frame Phase\n")
        for line in new_phase_lines:
            f_out.write(line + "\n")

    # ─── Build the new tool annotation ─────────────────────────────────────────
    # The original tool annotation has exactly one row per “second”:
    #   Frame Grasper Bipolar Hook Scissors Clipper Irrigator SpecimenBag
    #   0     1       0       0    0        0       0         0
    #   1     1       0       0    0        0       0         0
    #   2     …
    #
    # We need to expand each “second s” into either 1 row (if majority phase at s),
    # or MINORITY_FPS rows (if minority phase at s).  All copies use the same flag‐vector.
    # Then renumber them 0,1,2,… on the leftmost column.

    header, tool_rows = read_tool_annotation(tool_in_txt)
    if len(tool_rows) == 0:
        print(f"  → Warning: no tool annotations found in {tool_in_txt}. Skipping.")
        return

    new_tool_lines = []
    new_tool_lines.append(header)

    new_frame_counter = 0
    # tool_rows is a list of (sec_index, [flag1, flag2, …])
    # We assume sec_index runs 0..N in order, but to be safe we sort by sec_index:
    tool_rows_sorted = sorted(tool_rows, key=lambda x: x[0])

    for sec_idx, flags in tool_rows_sorted:
        orig_frame = sec_idx * 25
        if orig_frame >= total_original_frames:
            # If the annotation has some extra seconds beyond video length, we skip.
            continue

        # Look at the phase in that exact second := phases[orig_frame]
        phase_at_f0 = phases[orig_frame]
        if phase_at_f0 in MINORITY_PHASES:
            fps_for_second = MINORITY_FPS
        else:
            fps_for_second = 1

        # Emit fps_for_second identical lines, each with new_frame_counter
        # format: "<new_frame_counter> <flags…>"
        flag_str = " ".join(flags)
        for _ in range(fps_for_second):
            new_tool_lines.append(f"{new_frame_counter} {flag_str}")
            new_frame_counter += 1

    # Write out the new tool annotation:
    with open(out_tool_txt, "w", encoding="utf-8") as f_out:
        for line in new_tool_lines:
            f_out.write(line + "\n")

    print(f"  → Done video {video_id}: {len(kept_frame_indices)} frames kept, "
          f"{len(new_phase_lines)} phase‐lines, {new_frame_counter} tool‐lines.")


def main():
    # Sanity‐check that ROOT_DIR exists:
    if not os.path.isdir(ROOT_DIR):
        print(f"ERROR: Cannot find root folder '{ROOT_DIR}'. Exiting.")
        sys.exit(1)

    # Create top‐level output folders if needed:
    for dirname in [
        os.path.join(ROOT_DIR, f"video_frames_fps{MINORITY_FPS}"),
        os.path.join(ROOT_DIR, f"phase_annotations_fps{MINORITY_FPS}"),
        os.path.join(ROOT_DIR, f"tool_annotations_fps{MINORITY_FPS}"),
    ]:
        make_dir_if_missing(dirname)

    # Process videos 01–40
    for vid in VIDEO_IDS:
        downsample_video(vid)


if __name__ == "__main__":
    main()
