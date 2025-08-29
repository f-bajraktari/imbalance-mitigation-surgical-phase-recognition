import os
import shutil
import pandas as pd
import argparse

# Zu behaltende Phasen (Nummern)
KEEP_PHASES = {1, 3, 5, 6, 7}

# Mapping von Phasen-Name zu Nummer
PHASE_MAP = {
    'Preparation': 1,
    'CalotTriangleDissection': 2,
    'ClippingCutting': 3,
    'GallbladderDissection': 4,
    'GallbladderPackaging': 5,
    'CleaningCoagulation': 6,
    'GallbladderRetraction': 7,
}


def organize_frames(input_dir: str, output_dir: str, num_videos: int):
    """
    Organisiert Frames aus Video-Ordnern basierend auf Phasen-Annotationen.

    Args:
        input_dir (str): Pfad zum Verzeichnis mit den Video-Ordnern und Annotationsdateien.
        output_dir (str): Pfad zum Zielverzeichnis für die sortierten Frames.
        num_videos (int): Anzahl der Video-Ordner (z.B. 40 für video01 bis video40).
    """
    for i in range(1, num_videos + 1):
        folder_name = f"video{i:02d}"
        src_folder = os.path.join(input_dir, folder_name)
        ann_file = os.path.join(input_dir, f"{folder_name}-phase.txt")

        if not os.path.isdir(src_folder) or not os.path.isfile(ann_file):
            print(f"Fehler: {src_folder} oder {ann_file} existiert nicht. Überspringe.")
            continue

        # Annotationen laden
        df = pd.read_csv(ann_file, sep='\t')

        # Alle Frame-Dateien im Ordner auflisten (Bilder, keine .txt)
        all_files = sorted(
            f for f in os.listdir(src_folder)
            if os.path.isfile(os.path.join(src_folder, f)) and not f.endswith('.txt')
        )

        # Ziel-Videoordner anlegen
        dest_video_folder = os.path.join(output_dir, folder_name)
        os.makedirs(dest_video_folder, exist_ok=True)

        # Durch alle Annotationen iterieren
        for _, row in df.iterrows():
            frame_idx = int(row['Frame'])
            phase_name = row['Phase']
            phase_num = PHASE_MAP.get(phase_name)

            # Datei zum Verarbeiten auswählen
            try:
                file_name = all_files[frame_idx]
            except IndexError:
                print(f"Warnung: Frame-Index {frame_idx} nicht in Dateien von {folder_name} vorhanden.")
                continue

            src_path = os.path.join(src_folder, file_name)

            if phase_num in KEEP_PHASES:
                # Zielordner für die Phase erstellen
                dest_dir = os.path.join(dest_video_folder, f"phase{phase_num}")
                os.makedirs(dest_dir, exist_ok=True)
                # Datei kopieren (oder verschieben, je nach Bedarf)
                shutil.copy(src_path, os.path.join(dest_dir, file_name))
            else:
                # Ungewünschte Phase: nichts tun (Frame wird nicht in Ausgabe kopiert)
                pass

        print(f"Verarbeitung von {folder_name} abgeschlossen.")


def main():
    parser = argparse.ArgumentParser(
        description="Organisieren von Video-Frames nach Phasen-Annotationen"
    )
    parser.add_argument(
        '--input_dir', '-i', default='/home/Datensätze/cholec80/frames_25fps', required=True,
        help="Pfad zum Ordner mit Video01-VideoXX Ordnern und den Phase-Annotationen"
    )
    parser.add_argument(
        '--output_dir', '-o', default='/home/Datensätze/cholec80/frames_25fps_phases', required=True,
        help="Pfad zum Ausgabeordner, in dem die sortierten Frames abgelegt werden"
    )
    parser.add_argument(
        '--num_videos', '-n', type=int, default=40,
        help="Anzahl der Video-Ordner (Standard: 40)"
    )
    args = parser.parse_args()

    organize_frames(args.input_dir, args.output_dir, args.num_videos)


if __name__ == "__main__":
    main()
