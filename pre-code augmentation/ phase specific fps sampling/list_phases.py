import os

# 1. Passe diesen Pfad an dein Verzeichnis an (oder lade die Dateien hoch, dann aktualisiere den Pfad entsprechend)
folder_path = '/home/Datensätze/cholec80/phase_annotations'

# 2. Definiere hier in der gewünschten Reihenfolge die 7 Phasenbezeichnungen
expected = [
    'Preparation',
    'CalotTriangleDissection',
    'ClippingCutting',
    'GallbladderDissection',
    'GallbladderPackaging',
    'CleaningCoagulation',
    'GallbladderRetraction'
]

problems = []

for filename in os.listdir(folder_path):
    if not filename.endswith('.txt'):
        continue
    fullpath = os.path.join(folder_path, filename)
    with open(fullpath, encoding='utf-8') as f:
        # jede Zeile ist eine Phase
        observed = [line.strip() for line in f if line.strip()]
    # fehlende Phasen
    missing = [ph for ph in expected if ph not in observed]
    # Reihenfolgeabweichung?
    order_changed = observed != [ph for ph in expected if ph in observed]
    if missing or order_changed:
        problems.append({
            'file': filename,
            'missing': missing,
            'observed_order': observed,
            'expected_subsequence': [ph for ph in expected if ph in observed]
        })

# Ausgabe
for p in problems:
    print(f"Datei: {p['file']}")
    if p['missing']:
        print("  Fehlende Phasen: " + ", ".join(p['missing']))
    if p['observed_order'] != p['expected_subsequence']:
        exp = p['expected_subsequence']
        obs = p['observed_order']
        print(f"  Reihenfolge verändert:")
        print(f"    Erwartete Reihenfolge (nur vorhandene): {exp}")
        print(f"    Gefundene Reihenfolge:               {obs}")
    print()
