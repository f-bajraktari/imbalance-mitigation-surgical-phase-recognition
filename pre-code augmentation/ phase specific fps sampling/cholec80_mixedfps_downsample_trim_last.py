#!/usr/bin/env python3
"""
cholec80_mixedfps_downsample_trim_last.py

Same as cholec80_mixedfps_downsample.py, but if the final frame ends up with
a phase annotation but no matching tool annotation, we drop that last frame
(and its phase‐line) so that:
    # frames  ==  # phase‐lines  ==  # tool‐lines (minus the header)

This guarantees perfect alignment among the three outputs.

Run from the parent directory containing “cholec80_mixedfps/” exactly as before:
    python cholec80_mixedfps_downsample_trim_last.py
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
VIDEO_IDS = [f"{i:02d}" for i in range(1, 41)]  #41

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
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        phase_name = parts[1]
        phases.append(phase_name)
    return phases


def read_tool_annotation(path_to_tool_txt):
    """
    Reads a tool annotation file of the form:
        Frame Grasper Bipolar Hook Scissors Clipper Irrigator SpecimenBag
        0     1       0       0    0        0       0         0
        1     1       0       0    0        0       0         0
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
    Downsample one video’s frames + phase‐annotation + tool‐annotation,
    and if the last phase has no matching tool row, drop that last frame/phase.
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

    # Build a list of all “original frame indices” that we will KEEP
    kept_frame_indices = []
    for s in range(total_seconds):
        f0 = s * 25
        if f0 >= total_original_frames:
            break
        phase_at_f0 = phases[f0]
        if phase_at_f0 in MINORITY_PHASES:
            fps_for_second = MINORITY_FPS
        else:
            fps_for_second = 1

        for k in range(fps_for_second):
            t = s + float(k) / fps_for_second
            orig_frame = int(round(t * 25))
            if orig_frame < total_original_frames:
                kept_frame_indices.append(orig_frame)

    kept_frame_indices = sorted(set(kept_frame_indices))

    # ─── Copy and rename PNGs ───────────────────────────────────────────────────
    new_phase_lines = []
    for new_idx, orig_idx in enumerate(kept_frame_indices):
        src_png = os.path.join(frames_in_dir, f"{orig_idx:05d}.png")
        dst_png = os.path.join(out_frames_dir, f"{new_idx:05d}.png")
        if not os.path.isfile(src_png):
            print(f"  → Warning: missing {src_png}, skipping that frame.")
            continue
        shutil.copy(src_png, dst_png)

        this_phase = phases[orig_idx]
        new_phase_lines.append(f"{new_idx} {this_phase}")

    # ─── Build the new tool annotation ─────────────────────────────────────────
    header, tool_rows = read_tool_annotation(tool_in_txt)
    if len(tool_rows) == 0:
        print(f"  → Warning: no tool annotations found in {tool_in_txt}. Skipping.")
        return

    new_tool_lines = [header]
    new_frame_counter = 0
    tool_rows_sorted = sorted(tool_rows, key=lambda x: x[0])

    for sec_idx, flags in tool_rows_sorted:
        orig_frame = sec_idx * 25
        if orig_frame >= total_original_frames:
            continue

        phase_at_f0 = phases[orig_frame]
        if phase_at_f0 in MINORITY_PHASES:
            fps_for_second = MINORITY_FPS
        else:
            fps_for_second = 1

        flag_str = " ".join(flags)
        for _ in range(fps_for_second):
            new_tool_lines.append(f"{new_frame_counter} {flag_str}")
            new_frame_counter += 1

    # ─── Trim the last unmatched frame/phase if necessary ────────────────────────
    #
    # Compare:
    #   num_phases = len(new_phase_lines)
    #   num_tool_data = len(new_tool_lines) - 1   (# of lines after header)
    #
    # If num_phases > num_tool_data, drop the final (num_phases - num_tool_data)
    # frames & phase‐lines so that they match exactly.

    num_phases = len(new_phase_lines)
    num_tool_data = len(new_tool_lines) - 1
    if num_phases > num_tool_data:
        diff = num_phases - num_tool_data
        print(f"  → Trimming {diff} unmatched frame(s) at the end (phase>tool).")

        # 1) Remove the last `diff` phase‐lines in memory:
        trimmed_phase_lines = new_phase_lines[: (num_phases - diff)]

        # 2) Delete the corresponding PNG(s) from disk:
        #    Those were named 00000.png, 00001.png, …  in order.
        for idx_to_remove in range(num_tool_data, num_phases):
            png_to_delete = os.path.join(out_frames_dir, f"{idx_to_remove:05d}.png")
            if os.path.exists(png_to_delete):
                os.remove(png_to_delete)

        new_phase_lines = trimmed_phase_lines
        num_phases = len(new_phase_lines)  # now equals num_tool_data

    # ─── Write out the new phase annotation file ────────────────────────────────
    with open(out_phase_txt, "w", encoding="utf-8") as f_out:
        f_out.write("Frame Phase\n")
        for line in new_phase_lines:
            f_out.write(line + "\n")

    # ─── Write out the new tool annotation file ─────────────────────────────────
    with open(out_tool_txt, "w", encoding="utf-8") as f_out:
        for line in new_tool_lines:
            f_out.write(line + "\n")

    print(
        f"  → Done video {video_id}: "
        f"{num_phases} frames kept, "
        f"{num_phases} phase‐lines, "
        f"{num_tool_data} tool‐lines."
    )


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
