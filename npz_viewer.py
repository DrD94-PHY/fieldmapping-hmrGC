import numpy as np
import os

# Pfad zu deiner gespeicherten Datei anpassen, falls nötig
output_dir = r"C:\QSM\fieldmapping-hmrGC\output"
bundle_path = os.path.join(output_dir, "qsm_fieldmap_bundle.npz")

# 1. Bundle einlesen
print(lade_bundle := f"Lade Bundle von: {bundle_path}...\n")
data = np.load(bundle_path)

# 2. Alle enthaltenen Variablen und deren Dimensionen/Datentypen anzeigen
print("--- Enthaltene Daten und Metadaten im Bundle ---")
for key in data.files:
    item = data[key]
    # Prüfen, ob es ein Array mit Shape ist oder ein einzelner Wert
    if hasattr(item, "shape") and item.shape:
        print(f"  • {key:<20} : shape = {str(item.shape):<18}, dtype = {item.dtype}")
    else:
        print(f"  • {key:<20} : Wert = {item}")

print("\n--- Ausgewählte Metadaten-Check ---")
print(f"Patientenposition (patient_position) : {data['patient_position']}")
print(f"Raumorientierung (image_orientation) : {data['image_orientation']}")
print(f"Schichtabstand (slice_spacing)       : {data['slice_spacing']} mm")
print(f"Voxelgröße (voxelSize_mm)            : {data['voxelSize_mm']}")
print(f"Signalmodell & Schwellenwert         : {data['signal_model']} (Schwelle: {data['mask_threshold']})")

# 3. Beispiel: Auf die eigentlichen Bilddaten zugreifen
fieldmap_hz = data["fieldmap_hz"]
mask = data["mask"]

print(f"\nFeldkarte (Hz) erfolgreich geladen mit Form: {fieldmap_hz.shape}")
print(f"Maske erfolgreich geladen mit Form: {mask.shape}")