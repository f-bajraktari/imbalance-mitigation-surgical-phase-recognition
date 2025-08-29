#!/usr/bin/env python3
print(">>> Skript wurde gestartet!")

"""
cholec80_customfps_downsample_trim_last.py

Ähnlich wie cholec80_mixedfps_downsample_trim_last.py, aber mit der Möglichkeit,
für jede "Minority"-Phase eine eigene FPS festzulegen. Phasen- und Tool-Annotations
werden entsprechend angepasst, sodass die Zuordnung weiterhin perfekt ausgerichtet ist:

    # frames  ==  # phase-lines  ==  # tool-lines (minus Header)

Run from the parent directory, in dem der Ordner “cholec80_mixedfps/” liegt:
    python cholec80_customfps_downsample_trim_last.py
"""

import os
import sys
import shutil
from math import ceil

# ─────────── KONFIGURATION ────────────────────────────────────────────────────

# Für jede "Minority"-Phase kann hier eine eigene FPS eingestellt werden.
# Beispiel:
#   "Preparation": 5,
#   "ClippingCutting": 4,
#   ...
MINORITY_PHASE_FPS = {
    "Preparation": 10,
    "ClippingCutting": 6,
    "GallbladderPackaging": 10,
    "CleaningCoagulation": 6,
    "GallbladderRetraction": 12,
}

# Phasen, die nicht in MINORITY_PHASE_FPS stehen, behalten 1 FPS (Majority).
MAJORITY_PHASES = {
    "CalotTriangleDissection",
    "GallbladderDissection",
}

# Videos 01 bis 40 werden bearbeitet; 41–80 kann man bei Bedarf hinzufügen.
VIDEO_IDS = [f"{i:02d}" for i in range(1, 41)]

# Wo dein ursprünglicher “cholec80_mixedfps/” Ordner liegt
ROOT_DIR = "cholec80_mixedfps"

# ─────────── ENDE KONFIGURATION ───────────────────────────────────────────────


def read_phase_annotation(path_to_phase_txt):
    """
    Liest eine Phase-Annotation (25 FPS) im Format:
        Frame Phase
        0     Preparation
        1     Preparation
        …
    Gibt zurück:
        phases: Liste, Länge = (#original_frames), wobei
                phases[i] = PHASE_NAME bei original Frame i.
    """
    phases = []
    with open(path_to_phase_txt, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    # Header überspringen, falls vorhanden
    if not lines:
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
    Liest eine Tool-Annotation im Format:
        Frame Grasper Bipolar Hook Scissors Clipper Irrigator SpecimenBag
        0     1       0       0    0        0       0         0
        1     1       0       0    0        0       0         0
        …
    Gibt zurück:
        header_line (erste Zeile als String),
        tool_rows: Liste von Tuples [(sec_index, [flags_as_strings]), …]
    """
    tool_rows = []
    with open(path_to_tool_txt, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    if not lines:
        return "", []

    header = lines[0]
    for line in lines[1:]:
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        sec = int(parts[0])
        flags = parts[1:]
        tool_rows.append((sec, flags))
    return header, tool_rows


def make_dir_if_missing(path):
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)


def downsample_video(video_id: str):
    """
    Downsample für ein Video: Frames + Phase-Annotation + Tool-Annotation,
    und trimme ggf. die letzte Phase, wenn kein Tool-Tag mehr da ist.
    """
    print(f"Processing video {video_id} …")

    # ─── Eingabe‐Pfade ───────────────────────────────────────────────────────────
    frames_in_dir = os.path.join(ROOT_DIR, "video_frames", f"video{video_id}")
    phase_in_txt = os.path.join(ROOT_DIR, "phase_annotations", f"video{video_id}-phase.txt")
    tool_in_txt = os.path.join(ROOT_DIR, "tool_annotations", f"video{video_id}-tool.txt")

    # ─── Ausgabe‐Pfade ───────────────────────────────────────────────────────────
    # Hinweis: Wir verwenden hier eine Sammelbezeichnung "customfps", da jede Phase
    # unterschiedliche FPS haben kann.
    out_frames_dir = os.path.join(ROOT_DIR, "video_frames_customfps", f"video{video_id}")
    out_phase_dir = os.path.join(ROOT_DIR, "phase_annotations_customfps")
    out_tool_dir = os.path.join(ROOT_DIR, "tool_annotations_customfps")
    make_dir_if_missing(out_frames_dir)
    make_dir_if_missing(out_phase_dir)
    make_dir_if_missing(out_tool_dir)

    out_phase_txt = os.path.join(out_phase_dir, f"video{video_id}-phase.txt")
    out_tool_txt = os.path.join(out_tool_dir, f"video{video_id}-tool.txt")

    # ─── Lese Phase‐Annotation (25 FPS) ──────────────────────────────────────────
    phases = read_phase_annotation(phase_in_txt)
    if not phases:
        print(f"  → Warning: keine Phase-Annotationen in {phase_in_txt}. Überspringe Video.")
        return

    total_original_frames = len(phases)
    total_seconds = ceil(total_original_frames / 25)

    # ─── Sammle die Original-Frame-Indizes, die wir BEHALTEN wollen ───────────────
    kept_frame_indices = []
    for s in range(total_seconds):
        f0 = s * 25
        if f0 >= total_original_frames:
            break
        phase_at_f0 = phases[f0]
        # Wenn Phase in MINORITY_PHASE_FPS, dann nehmen wir die dort konfigurierte FPS
        if phase_at_f0 in MINORITY_PHASE_FPS:
            fps_for_second = MINORITY_PHASE_FPS[phase_at_f0]
        else:
            # Alle anderen Phasen (Majority) bleiben bei 1 FPS
            fps_for_second = 1

        # Für jede Teil-Sekunde im Intervall 0 ≤ t < 1
        for k in range(fps_for_second):
            t = s + float(k) / fps_for_second
            orig_frame = int(round(t * 25))
            if orig_frame < total_original_frames:
                kept_frame_indices.append(orig_frame)

    # Duplikate entfernen (nur einmal pro Frame) und sortieren
    kept_frame_indices = sorted(set(kept_frame_indices))

    # ─── Kopiere & benenne PNGs um ───────────────────────────────────────────────
    new_phase_lines = []
    for new_idx, orig_idx in enumerate(kept_frame_indices):
        src_png = os.path.join(frames_in_dir, f"{orig_idx:05d}.png")
        dst_png = os.path.join(out_frames_dir, f"{new_idx:05d}.png")
        if not os.path.isfile(src_png):
            print(f"  → Warning: {src_png} fehlt, überspringe diesen Frame.")
            continue
        shutil.copy(src_png, dst_png)

        this_phase = phases[orig_idx]
        new_phase_lines.append(f"{new_idx} {this_phase}")

    # ─── Erstelle neue Tool‐Annotation ──────────────────────────────────────────
    header, tool_rows = read_tool_annotation(tool_in_txt)
    if not tool_rows:
        print(f"  → Warning: keine Tool-Annotationen in {tool_in_txt}. Überspringe Video.")
        return

    new_tool_lines = [header]
    new_frame_counter = 0
    tool_rows_sorted = sorted(tool_rows, key=lambda x: x[0])

    for sec_idx, flags in tool_rows_sorted:
        orig_frame = sec_idx * 25
        if orig_frame >= total_original_frames:
            continue

        phase_at_f0 = phases[orig_frame]
        if phase_at_f0 in MINORITY_PHASE_FPS:
            fps_for_second = MINORITY_PHASE_FPS[phase_at_f0]
        else:
            fps_for_second = 1

        flag_str = " ".join(flags)
        for _ in range(fps_for_second):
            new_tool_lines.append(f"{new_frame_counter} {flag_str}")
            new_frame_counter += 1

    # ─── Letzte unverknüpfte Frames/Phasen wegwerfen, falls nötig ──────────────
    num_phases = len(new_phase_lines)
    num_tool_data = len(new_tool_lines) - 1
    if num_phases > num_tool_data:
        diff = num_phases - num_tool_data
        print(f"  → Trim {diff} nicht abgedeckte Frame(s) am Ende (Phase > Tool).")

        # 1) Entferne die letzten 'diff' Phase-Zeilen
        trimmed_phase_lines = new_phase_lines[: (num_phases - diff)]

        # 2) Lösche dazugehörige PNGs von Disk
        for idx_to_remove in range(num_tool_data, num_phases):
            png_to_delete = os.path.join(out_frames_dir, f"{idx_to_remove:05d}.png")
            if os.path.exists(png_to_delete):
                os.remove(png_to_delete)

        new_phase_lines = trimmed_phase_lines
        num_phases = len(new_phase_lines)

    # ─── Schreibe neue Phase‐Annotation ───────────────────────────────────────────
    with open(out_phase_txt, "w", encoding="utf-8") as f_out:
        f_out.write("Frame Phase\n")
        for line in new_phase_lines:
            f_out.write(line + "\n")

    # ─── Schreibe neue Tool‐Annotation ───────────────────────────────────────────
    with open(out_tool_txt, "w", encoding="utf-8") as f_out:
        for line in new_tool_lines:
            f_out.write(line + "\n")

    print(
        f"  → Fertig Video {video_id}: "
        f"{num_phases} Frames behalten, "
        f"{num_phases} Phase‐Zeilen, "
        f"{num_tool_data} Tool‐Zeilen."
    )


def main():
    # Prüfen, ob ROOT_DIR existiert:
    if not os.path.isdir(ROOT_DIR):
        print(f"ERROR: Kann Root-Ordner '{ROOT_DIR}' nicht finden. Beende.")
        sys.exit(1)

    # Erstelle Top-Level-Ausgabepfade, falls noch nicht da:
    for dirname in [
        os.path.join(ROOT_DIR, "video_frames_customfps"),
        os.path.join(ROOT_DIR, "phase_annotations_customfps"),
        os.path.join(ROOT_DIR, "tool_annotations_customfps"),
    ]:
        make_dir_if_missing(dirname)

    # Bearbeite Videos 01–40
    for vid in VIDEO_IDS:
        downsample_video(vid)


if __name__ == "__main__":
    main()
