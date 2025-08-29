#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import cv2
import csv
import argparse

def parse_phase_file(phase_filepath):
    """
    Liest die Datei videoXX-phase.txt (Tab-getrennt) ein und liefert ein Dict:
        phase_dict[frame_index] = phase_label (string)
    """
    phase_dict = {}
    with open(phase_filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            key = int(row["Frame"])
            val = row["Phase"].strip()
            phase_dict[key] = val
    return phase_dict

def parse_tool_file(tool_filepath):
    """
    Liest die Datei videoXX-tools.txt (Tab-getrennt) und liefert ein Dict:
        tool_dict[frame_index] = set([tool_names…])
    """
    tool_dict = {}
    with open(tool_filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        # reader.fieldnames sind: ["Frame", "Grasper", "Bipolar", "Hook", ...]
        for row in reader:
            idx = int(row["Frame"])
            aktive_tools = set()
            # Alle Spalten außer "Frame" durchgehen; bei "1" → Tool hinzu
            for tool_name, val in row.items():
                if tool_name == "Frame":
                    continue
                if val.strip() == "1":
                    aktive_tools.add(tool_name)
            tool_dict[idx] = aktive_tools
    return tool_dict

def write_phase_annotations(phase_filepath, phase_entries):
    """
    Überschreibt phase_filepath durch eine neue Tab-getrennte Datei mit Header "Frame\tPhase",
    wobei phase_entries eine Liste von Dicts ist: {"Frame": <int>, "Phase": <string>}
    """
    with open(phase_filepath, "w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=["Frame", "Phase"], delimiter="\t")
        writer.writeheader()
        for zeile in phase_entries:
            writer.writerow(zeile)

def write_tool_annotations(tool_filepath, tool_entries):
    """
    Überschreibt tool_filepath durch eine neue Tab-getrennte Datei mit Header "Frame\tGrasper\tBipolar\tHook…".
    Da wir in den Einträgen den gesamten String "Grasper;Hook;…" speichern, 
    schreiben wir dafür eine einzige Spalte "Tool".
    """
    with open(tool_filepath, "w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=["Frame", "Tool"], delimiter="\t")
        writer.writeheader()
        for zeile in tool_entries:
            writer.writerow(zeile)

def rename_pngs_folder(folder_path, insert_index):
    """
    Verschiebt alle PNGs ab Filename insert_index (inklusive) um +1 nach hinten. 
    - folder_path: Pfad zum Ordner videoXX (dort liegen 00000.png, 00001.png, …).
    - insert_index: Ganzzahliger Index i, ab dem umbenannt wird; d.h. 000{i:05d}.png → 000{i+1:05d}.png, 
      und alle größeren Indizes entsprechend.
    """

    # 1) Liste aller Dateien sammeln, nur die PNGs, die wie "00000.png", "00001.png" … benannt sind.
    files = [f for f in os.listdir(folder_path) if f.endswith(".png") and len(f) == 9]  # 5 Ziffern + ".png"
    # 2) Aus jedem Dateinamen die Frame-Nummer extrahieren
    all_indices = sorted(int(f[:-4]) for f in files)

    # 3) Den maximalen Index ermitteln
    max_idx = all_indices[-1] if all_indices else -1

    # 4) ***Wichtig:*** Immer von hinten nach vorne umbennen, damit wir keine Datei überschreiben:
    #     for j in range(max_idx, insert_index, -1):  # j = max_idx, max_idx-1, …, insert_index+1
    #       "000{j:05d}.png" → "000{j+1:05d}.png"
    for j in range(max_idx, insert_index - 1, -1):
        old_name = os.path.join(folder_path, f"{j:05d}.png")
        new_name = os.path.join(folder_path, f"{j+1:05d}.png")
        if os.path.exists(old_name):
            os.rename(old_name, new_name)
        else:
            # Falls jemand zwischendrin PNGs gelöscht hat, überspringen wir dieses j
            continue


def insert_interpolation_for_video(video_id, 
                                   root_frames_dir, 
                                   root_annot_dir, 
                                   minority_phases=None):
    """
    Bearbeitet genau einen Video-Ordner (video_id z.B. "video01"):
    - Liesst die Phase- und Tool-Annotationen ein.
    - Ermittelt, wo eine Interpolation stattfinden soll (zwischen i und i+1), 
      entweder für alle Übergänge (wenn minority_phases is None), 
      oder nur wenn phase_dict[i] ∈ minority_phases UND phase_dict[i+1] ∈ minority_phases.
    - Für jede Insertions-Position i:
      • Verschiebt alle PNGs ab i+1 um +1 nach hinten,
      • erstellt das interpolierte Bild als neuer PNG bei Filename i+1,
      • passt Phase-Annotation an (neuer Eintrag i+1, alle > i+1 erhöhen um 1),
      • passt Tool-Annotation an (neuer Eintrag i+1, alle > i+1 erhöhen um 1).
    - Speichert die modifizierten Annotationen wieder in dieselben Dateien zurück.
    """

    ### A) Pfade zusammensetzen
    video_folder = os.path.join(root_frames_dir, video_id)
    phase_file   = os.path.join(root_annot_dir, f"{video_id}-phase.txt")
    tool_file    = os.path.join(root_annot_dir, f"{video_id}-tools.txt")

    print(f"\n==> Bearbeite {video_id}:")
    print(f"    Bilder:  {video_folder}")
    print(f"    Phase-File: {phase_file}")
    print(f"    Tool-File:  {tool_file}")

    ### B) Phase- und Tool-Annotationen einlesen
    phase_dict = parse_phase_file(phase_file)    # key: int Frame → str Phase
    tool_dict  = parse_tool_file(tool_file)      # key: int Frame → set(Tools)

    # Anzahl der Original-Frames (bevor wir interpolieren)
    original_pngs = sorted(f for f in os.listdir(video_folder) if f.endswith(".png") and len(f) == 9)
    num_original = len(original_pngs)

    ### C) Bestimme alle Insertions-Indizes (die Frame-Nummern "i"), sortiert aufsteigend:
    insertion_indices = []
    for i in range(0, num_original - 1):  # i von 0 bis (N-2)
        ph_i   = phase_dict.get(i, None)
        ph_ip1 = phase_dict.get(i+1, None)
        if minority_phases is None:
            # Wenn None, dann zwischen _jedem_ Paar interpolieren
            insertion_indices.append(i)
        else:
            # Nur dann interpolieren, wenn BOTH Frames phasen-mäßig in minority_phases stehen
            if ph_i in minority_phases and ph_ip1 in minority_phases:
                insertion_indices.append(i)

    if not insertion_indices:
        print("  → Keine Insertions-Indizes gefunden (keine passende Phase). Breche ab.")
        return

    print(f"  → Gefundene Insertions-Indizes (aufsteigend): {insertion_indices}")

    ### D) Wir bauen neue Phase- und Tool-Annotationen auf, angefangen mit den ORIGINAL-Einträgen:
    #    phase_entries ist eine Liste von Dicts: {"Frame": <int>, "Phase": <str>}
    #    tool_entries  ist eine Liste von Dicts: {"Frame": <int>, "Tool": <"Grasper;Hook;...">}

    phase_entries = []
    with open(phase_file, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            phase_entries.append({
                "Frame": int(row["Frame"]) if row["Frame"].isdigit() else int(row["Frame"].split("/")[1].split(".")[0]),
                "Phase": row["Phase"].strip()
            })

    tool_entries = []
    with open(tool_file, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            # row["Tool"] ist z.B. "Grasper;Hook" oder "" wenn kein Tool
            frame_str = row["Frame"]
            if frame_str.isdigit():
                idx = int(frame_str)
            else:
                # Falls „Frame“ schon im Format "video01/00021.png" stünde, nehmt nur den Zahlteil
                idx = int(os.path.basename(frame_str).split(".")[0])
            tool_entries.append({
                "Frame": idx,
                "Tool": row["Tool"].strip()
            })

    ### E) Wir iterieren jetzt über insertion_indices in aufsteigender Reihenfolge.
    ###    Aber weil jeder Insertions-Schritt die Frame-Nummern aller folgenden Bilder um +1 verschiebt,
    ###    merken wir uns eine Variable "offset", die anzeigt, um wie viele Frames wir schon verschoben haben.

    offset = 0
    for orig_i in insertion_indices:
        # Tatsächlicher Index im aktuellen Dateisystem:
        i_actual = orig_i + offset
        print(f"    → Interpoliere zwischen {i_actual:05d}.png und {i_actual+1:05d}.png  (offset={offset})")

        # -------------------------------------------------------------
        # 1) ALLE PNGs ab i_actual+1 nach hinten verschieben (also i_actual+1 → i_actual+2, etc.)
        # -------------------------------------------------------------
        rename_pngs_folder(video_folder, insert_index=i_actual+1)

        # -------------------------------------------------------------
        # 2) Interpoliertes Bild erstellen und abspeichern unter Filename i_actual+1
        # -------------------------------------------------------------
        #    • altes „i_actual.png“ ist jetzt bei video_folder/"%05d.png" % i_actual
        #    • altes „i_actual+1.png“ ist durch den verschiebe-Step jetzt bei „%05d.png“ % (i_actual+2)
        # 
        #    Wenn wir lineare 50:50-Interpolation wollen, laden wir beide in CV2 ein:
        pathA = os.path.join(video_folder, f"{i_actual:05d}.png")
        pathB = os.path.join(video_folder, f"{i_actual+2:05d}.png")  # weil +1 wurde verschoben auf +2

        imgA = cv2.imread(pathA)
        imgB = cv2.imread(pathB)
        if imgA is None or imgB is None:
            raise RuntimeError(f"Fehler beim Einlesen nach dem Verschieben: {pathA} oder {pathB} nicht gefunden.")

        interp = cv2.addWeighted(imgA, 0.5, imgB, 0.5, 0)  # 50:50 Blend
        new_filename = os.path.join(video_folder, f"{i_actual+1:05d}.png")
        cv2.imwrite(new_filename, interp)

        # -------------------------------------------------------------
        # 3) Phase-Annotation aktualisieren:
        #    - Alle Einträge mit Frame >= i_actual+1: +1 springen
        #    - Füge einen neuen Eintrag für Frame = i_actual+1 mit Phase from phase_dict[i_actual]
        # -------------------------------------------------------------
        neue_phase_entries = []
        for entry in phase_entries:
            old_frame = entry["Frame"]
            if old_frame >= i_actual + 1:
                neue_phase_entries.append({
                    "Frame": old_frame + 1,
                    "Phase": entry["Phase"]
                })
            else:
                neue_phase_entries.append(entry.copy())

        # Phase für das interpolierte Bild:
        phase_label = phase_dict.get(orig_i)  # beide (i, i+1) haben dieselbe Phase
        neue_phase_entries.append({
            "Frame": i_actual + 1,
            "Phase": phase_label
        })
        # Jetzt nach Frame sortieren, damit bei der nächsten Iteration alles ordentlich ist
        neue_phase_entries = sorted(neue_phase_entries, key=lambda x: x["Frame"])
        phase_entries = neue_phase_entries  # für den nächsten Durchlauf updaten

        # -------------------------------------------------------------
        # 4) Tool-Annotation aktualisieren:
        #    - Alle Einträge mit Frame >= i_actual+1: +1 springen
        #    - Füge neuen Eintrag für Frame = i_actual+1 mit Tools = Union(tool_dict[orig_i], tool_dict[orig_i+1])
        # -------------------------------------------------------------
        neue_tool_entries2 = []
        for entry in tool_entries:
            old_frame = entry["Frame"]
            if old_frame >= i_actual + 1:
                neue_tool_entries2.append({
                    "Frame": old_frame + 1,
                    "Tool": entry["Tool"]
                })
            else:
                neue_tool_entries2.append(entry.copy())

        # Tools aus den beiden Original-Frames (vor allen Verschiebungen):
        toolsA = tool_dict.get(orig_i, set())
        toolsB = tool_dict.get(orig_i + 1, set())
        union_tools = sorted(toolsA.union(toolsB))
        union_str = ";".join(union_tools)

        neue_tool_entries2.append({
            "Frame": i_actual + 1,
            "Tool": union_str
        })
        neue_tool_entries2 = sorted(neue_tool_entries2, key=lambda x: x["Frame"])
        tool_entries = neue_tool_entries2

        # -------------------------------------------------------------
        # 5) Erhöhe offset um 1 (weil wir genau einen Frame hinzugefügt haben)
        # -------------------------------------------------------------
        offset += 1

    # Ende der Schleife „für jeden orig_i in insertion_indices“

    ### F) Am Ende ALLE neuen Annotationseinträge zurückschreiben:
    write_phase_annotations(phase_file, phase_entries)
    write_tool_annotations(tool_file, tool_entries)

    print(f"  → Fertig mit {video_id}: {len(insertion_indices)} Interpolationen eingefügt.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Interpoliert zwischenparenweise Frames in den Video-Ordnern "
                    "und verschiebt nachfolgende Dateien um +1. "
                    "Ebenso aktualisiert es die Phase- und Tool-Annotationen."
    )
    parser.add_argument(
        "--frames_dir", 
        type=str, 
        required=True,
        help="Root-Verzeichnis der Bildern, z.B. 'cholec80/cholec_split_250px_25fps'"
    )
    parser.add_argument(
        "--annot_dir",
        type=str,
        required=True,
        help="Verzeichnis der Annotationen, z.B. 'cholec80/phase_annotations'"
    )
    parser.add_argument(
        "--min_phases",
        nargs="*",
        default=None,
        help="Liste der Phase-Labels, in denen interpoliert werden soll. "
             "Z.B. --min_phases CalotTriangleDissection ClippingCutting. "
             "Wenn nicht angegeben (None), interpoliert es zwischen jedem Paar."
    )
    parser.add_argument(
        "--videos",
        nargs="*",
        default=[f"video{str(i).zfill(2)}" for i in range(1, 41)],
        help="Liste der Video-Ordner (z. B. video01 video02 …). Standard: video01–video40"
    )
    args = parser.parse_args()

    # In den meisten Fällen willst du für alle Video01–Video40:
    videos_to_process = args.videos
    if args.min_phases:
        MINORITY_PHASES = set(args.min_phases)
    else:
        MINORITY_PHASES = None

    for vid in videos_to_process:
        insert_interpolation_for_video(
            video_id       = vid,
            root_frames_dir= args.frames_dir,
            root_annot_dir = args.annot_dir,
            minority_phases= MINORITY_PHASES
        )
