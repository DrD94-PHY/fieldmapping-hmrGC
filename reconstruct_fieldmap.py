import os
import numpy as np
import pydicom
from hmrGC.dixon_imaging import MultiEcho
import matplotlib.pyplot as plt
import nibabel as nib
import sys
from breast_mask import refine_hmrgc_mask, parse_crop, parse_polygon, parse_polygon_keyframes

# ==========================================
# 1. KONFIGURATION
# ==========================================
dicom_folder = os.environ.get("HMRGC_DICOM_FOLDER")
if not dicom_folder:
    raise RuntimeError(
        "Bitte die Umgebungsvariable HMRGC_DICOM_FOLDER setzen."
    )

output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

print("--- Starte DICOM-Einlesung für hmrGC ---")


# Brustmaske (Koordinaten in NIfTI-Orientierung, wie in den QC-Plots)
BREAST_MASK_ENABLED = True
MASK_PREVIEW_ONLY = True        # True: nur Maske + QC-Bild erzeugen, dann beenden (ohne Graph-Cut)

# Polygonmodus: "single" oder "interpolated"
BM_POLYGON_MODE = "interpolated"

# Modus 1: Ein Polygon für alle Schichten
BM_POLYGON = "115,290;190,320;250,370;330,405;400,418;470,405;550,370;610,330;700,290;700,800;115,800"                 # z. B. "120,330;400,300;700,330;700,800;120,800"; None = kein Polygon

# Modus 2: Polygone an definierten Stützschichten (Werte sind anzupassen an Anatomie!)
# Todo: Polygone für Schichten am Anfang (<80) und am Ende (>280) definieren, falls nötig
# Todo: Automatische Prüfung der Konsistenz der Polygon-Eckpunkte
BM_POLYGON_KEYFRAMES = {
    # Schichtindex: "i1,j1;i2,j2;..."

    80: (
        "150,300;155,360;175,420;220,455;"
        "280,465;340,455;380,445;420,445;"
        "470,455;530,465;590,455;640,420;"
        "660,360;580,410;400,415;220,410"
    ),

    95: (
        "150,300;155,365;175,435;210,475;"
        "270,485;330,465;375,440;425,440;"
        "475,465;535,485;590,475;640,435;"
        "660,365;580,405;400,410;220,405"
    ),

    110: (
        "150,300;155,370;170,440;195,500;"
        "225,515;285,495;340,460;380,430;"
        "420,430;465,460;520,485;575,490;"
        "625,465;655,410;665,350;580,400"
    ),

    120: (
        "150,300;155,370;170,445;195,510;"
        "225,535;285,510;340,465;380,430;"
        "420,430;465,465;520,505;580,520;"
        "625,495;655,430;665,350;580,395"
    ),

    150: (
        "150,280;155,350;165,420;185,485;"
        "220,530;270,520;320,485;365,445;"
        "435,445;480,485;530,520;585,535;"
        "625,510;650,455;665,380;580,395"
    ),

    175: (
        "150,280;155,350;165,415;185,465;"
        "220,505;270,510;325,480;370,440;"
        "430,440;475,480;530,510;585,510;"
        "625,490;650,445;665,375;580,390"
    ),

    190: (
        "150,280;155,350;165,415;185,465;"
        "220,500;270,505;325,470;370,435;"
        "430,435;475,470;530,505;585,505;"
        "625,485;650,440;665,370;580,390"
    ),

    220: (
        "150,280;155,340;165,390;185,435;"
        "220,470;270,475;325,455;370,425;"
        "430,425;475,455;530,475;585,470;"
        "625,450;650,415;665,360;580,380"
    ),

    250: (
        "150,280;155,330;165,375;185,415;"
        "220,450;270,455;325,435;370,410;"
        "430,410;475,435;530,455;585,450;"
        "625,430;650,400;665,350;580,370"
    ),

    280: (
        "150,280;155,325;165,365;185,400;"
        "220,430;270,435;325,415;370,390;"
        "430,390;475,415;530,435;585,430;"
        "625,410;650,385;665,340;580,355"
    ),
}


BM_CROP = None      # "i0:i1,j0:j1,k0:k1", leer = ganze Achse; None = kein Box-Zuschnitt
BM_OPEN_RADIUS = 0
BM_CLOSE_RADIUS = 2
BM_FILL_SLICES = True

# ==========================================
# 2. DATEIEN EINLESEN & SORTIEREN
# ==========================================
datasets = []
dicom_read_errors = []

for filename in os.listdir(dicom_folder):
    filepath = os.path.join(dicom_folder, filename)

    if os.path.isfile(filepath):
        try:
            ds = pydicom.dcmread(filepath, force=True)

            if hasattr(ds, "PixelData"):
                datasets.append((ds, filepath))

        except Exception as e:
            dicom_read_errors.append((filepath, str(e)))


print(f"{len(datasets)} Dateien mit Pixeldaten erfolgreich geladen.")

if dicom_read_errors:
    print(f"\nACHTUNG: {len(dicom_read_errors)} DICOM-Dateien konnten nicht gelesen werden:")

    for filepath, error in dicom_read_errors:
        print(f"  Datei: {filepath}")
        print(f"  Fehler: {error}")
else:
    print("Keine DICOM-Lesefehler aufgetreten.")


if len(datasets) == 0:
    raise ValueError("Keine gültigen DICOM-Dateien mit Pixeldaten gefunden!")

# Referenz-Dataset für Metadaten
ref_ds = datasets[0][0]

# Dimensionen auslesen
rows = int(ref_ds.Rows)
columns = int(ref_ds.Columns)
pixel_spacing = [float(x) for x in ref_ds.PixelSpacing]

# Schichtpositionen und Echozeiten ermitteln
slice_positions = set()
echo_times = set()

for ds, _ in datasets:
    if hasattr(ds, "ImagePositionPatient"):
        slice_positions.add(float(ds.ImagePositionPatient[2]))
    if hasattr(ds, "EchoTime"):
        echo_times.add(float(ds.EchoTime))

all_sorted_slices = sorted(list(slice_positions))
sorted_echos = sorted(list(echo_times))

# --- TEST-EINSCHRÄNKUNG: Nur einen Ausschnitt der Schichten nehmen (z.B. 10 Schichten in der Mitte) ---
# Wenn du später den ganzen Datensatz willst, nimm einfach: sorted_slices = all_sorted_slices
desired_num_slices =None  # Anzahl der Schcihten für den Test (None entspricht allen Schichten)

if desired_num_slices is not None and desired_num_slices < len(all_sorted_slices):
    mid_idx = len(all_sorted_slices) // 2
    half_range = desired_num_slices // 2
    sorted_slices = all_sorted_slices[mid_idx - half_range : mid_idx + half_range]
    print(f"Test-Modus aktiv: Nutze {len(sorted_slices)} Schichten aus der Mitte des Datensatzes.")
else:
    sorted_slices = all_sorted_slices
    print(f"Produktiv-Modus aktiv: Nutze ALLE {len(all_sorted_slices)} Schichten.")

num_slices = len(sorted_slices)
num_echos = len(sorted_echos)

print(f"Erkannte Dimensionen: Matrix={rows}x{columns}, Schichten={num_slices}, Echos={num_echos}")


# --- PRODUKTIV-MODUS: Alle Schichten verwenden ---
# sorted_slices = all_sorted_slices  # Nutzt jetzt alle 320 Schichten

# num_slices = len(sorted_slices)
# num_echos = len(sorted_echos)

# print(f"Produktiv-Modus aktiv: Verarbeite den GESAMTEN Datensatz mit {num_slices} Schichten.")
# print(f"Erkannte Dimensionen: Matrix={rows}x{columns}, Schichten={num_slices}, Echos={num_echos}")

# ==========================================
# 3. SIGNAL-ARRAY AUFBAUEN (PHILIPS: BETRAG & PHASE KOBINIEREN)
# ==========================================
# Wir legen temporäre Container für Betrag und Phase an
mag_dict = {}
phase_dict = {}
mag_slopes = set() # Zum Sammeln der Magnituden-Slopes als Kontrolle

slice_to_idx = {pos: idx for idx, pos in enumerate(sorted_slices)}
echo_to_idx = {time: idx for idx, time in enumerate(sorted_echos)}

print("Analysiere und sortiere Betrags- und Phasen-Dateien...")


pixel_decode_errors = []

for ds, filepath in datasets:
    if hasattr(ds, "ImagePositionPatient") and hasattr(ds, "EchoTime"):
        z_pos = float(ds.ImagePositionPatient[2])
        e_time = float(ds.EchoTime)
        
        # Nur Schichten aus unserem gewählten Ausschnitt berücksichtigen
        if z_pos in slice_to_idx:
            s_idx = slice_to_idx[z_pos]
            e_idx = echo_to_idx.get(e_time)
            
            if e_idx is not None:
                # Philips ImageType prüfen (enthält typischerweise 'M'/'MAGNITUDE' oder 'P'/'PHASE')
                image_type = getattr(ds, "ImageType", [])
                
                is_phase = False
                is_mag = False
                
                # Prüfung über ImageType-Einträge
                for val in image_type:
                    val_str = str(val).upper()
                    if 'P' == val_str or 'PHASE' in val_str:
                        is_phase = True
                    elif 'M' == val_str or 'MAGNITUDE' in val_str:
                        is_mag = True
                
                # Fallback, falls ImageType an Stelle 2 spezifisch ist (Philips-Standard)
                if not is_phase and not is_mag and len(image_type) > 2:
                    if str(image_type[2]).upper() == 'P':
                        is_phase = True
                    elif str(image_type[2]).upper() == 'M':
                        is_mag = True

                # --- GEÄNDERT: Offizielle DICOM-Rescale-Werte auslesen ---
                slope = float(getattr(ds, "RescaleSlope", 1.0))
                intercept = float(getattr(ds, "RescaleIntercept", 0.0))
                
                try:
                    pixel_data = ds.pixel_array.astype(np.float32)
                except Exception as e:
                    pixel_decode_errors.append((filepath, str(e)))
                    continue
                
                pixel_data = pixel_data * slope + intercept  # Skalierung anwenden
                
                if is_phase:
                    # --- GEÄNDERT: Präzise Umrechnung über mrad (aus Header-Werten) ---
                    phase_rad = pixel_data / 1000.0
                    assert np.abs(phase_rad).max() < 3.15, "Phase außerhalb ±π, Skalierung prüfen!"
                    phase_dict[(s_idx, e_idx)] = phase_rad
                elif is_mag:
                    mag_dict[(s_idx, e_idx)] = pixel_data
                    mag_slopes.add(slope)  # <--- NEU: Slope merken


if pixel_decode_errors:
    print(
        f"\nACHTUNG: {len(pixel_decode_errors)} DICOM-Dateien "
        f"konnten nicht dekodiert werden:"
    )

    for filepath, error in pixel_decode_errors:
        print(f"  Datei: {filepath}")
        print(f"  Fehler: {error}")
else:
    print("Alle eingelesenen DICOM-Pixelarrays erfolgreich dekodiert.")


# --- NEU: Konsistenz-Check der Magnituden-Slopes ---
print(f"Gefundene Magnituden-Slopes im Datensatz: {sorted(mag_slopes)}")
if len(mag_slopes) > 1:
    print("ACHTUNG: Mehrere unterschiedliche Magnituden-Slopes gefunden!")
else:
    print("Magnituden-Skalierung ist über den gesamten Datensatz absolut konsistent.")


# Vollständigkeit der Betrag-/Phasenpaare prüfen
missing_pairs = []

for s_idx in range(num_slices):
    for e_idx in range(num_echos):
        key = (s_idx, e_idx)

        if key not in mag_dict:
            missing_pairs.append((s_idx, e_idx, "Magnitude fehlt"))

        if key not in phase_dict:
            missing_pairs.append((s_idx, e_idx, "Phase fehlt"))

if missing_pairs:
    print(f"\nACHTUNG: {len(missing_pairs)} unvollständige Schicht-Echo-Einträge:")

    for s_idx, e_idx, reason in missing_pairs:
        print(
            f"  Schicht {s_idx}, Echo {e_idx}: {reason}"
        )
else:
    print("Alle Schicht-Echo-Paare enthalten Magnitude und Phase.")


if missing_pairs:
    raise ValueError(
        "Unvollständige Magnitude-/Phasenpaare gefunden. "
        "Rekonstruktion wird abgebrochen."
    )


# Signal-Array als complex initialisieren
signal = np.zeros((rows, columns, num_slices, num_echos), dtype=complex)

print("Kombiniere Betrag und Phase zu komplexen Signalen...")
matched_count = 0
for s_idx in range(num_slices):
    for e_idx in range(num_echos):
        key = (s_idx, e_idx)
        if key in mag_dict and key in phase_dict:
            mag = mag_dict[key]
            phase = phase_dict[key]
            
            # Bei Philips ist die Phase oft in Radianten oder skaliert. 
            # Falls die Phase im Bereich [-pi, pi] oder skaliert vorliegt:
            # S = Magnitude * exp(1j * Phase)
            signal[:, :, s_idx, e_idx] = mag * np.exp(1j * phase)
            matched_count += 1

print(f"Erfolgreich {matched_count} Schicht-Echo-Paare (Betrag + Phase) kombiniert!")
if matched_count == 0:
    raise ValueError("Keine passenden Betrags- und Phasenpaare gefunden! Bitte ImageType-Erkennung prüfen.")

# ==========================================
# 4. PARAMETER FÜR HMRGC ZUSAMMENSTELLEN
# ==========================================
params = {}

params['signal_model'] = 'W'  # Nutzt das Ein-Signal-Modell ('W' für Water)
# params['TE_s'] = np.array(sorted_echos) / 1000.0

# Echozeiten in Sekunden umrechnen (DICOM speichert sie in ms)
if len(sorted_echos) > 0:
    params['TE_s'] = np.array(sorted_echos) / 1000.0
else:
    params['TE_s'] = np.array([0.0024, 0.0048]) # Fallback-Beispiel

params['fieldStrength_T'] = float(getattr(ref_ds, "MagneticFieldStrength", 3.0))
params['centerFreq_Hz'] = float(getattr(ref_ds, "ImagingFrequency", 127.8)) * 1e6 # MHz zu Hz

# Schichtdicke ermitteln
slice_thickness = float(getattr(ref_ds, "SliceThickness", 1.0))
params['voxelSize_mm'] = np.array([pixel_spacing[0], pixel_spacing[1], slice_thickness])

# Fettmodell definieren (Standard für Wasser-Fett-Trennung)
# params['FatModel'] = {}
# params['FatModel']['freqs_ppm'] = np.array([3.8, 3.4, 3.1, 2.6, 1.9, 0.5, -0.5, -6.0])
# params['FatModel']['relAmps'] = np.array([0.087, 0.693, 0.128, 0.004, 0.039, 0.048, 0.001, 0.0])
# params['siliconePeak_ppm'] = 0.0

# --- 4D-BETRAGS-ARRAY AUFBAUEN (FÜR MIP) ---
mag_array = np.zeros((rows, columns, num_slices, num_echos), dtype=float)
for s_idx in range(num_slices):
    for e_idx in range(num_echos):
        key = (s_idx, e_idx)
        if key in mag_dict:
            mag_array[:, :, s_idx, e_idx] = mag_dict[key]


# --- GLOBALE MIP-MASKE NACH STELTER ET AL. ---
print("Erstelle globale MIP-Maske (7.5% Schwellenwert)...")
# 1. Maximum Intensity Projection (MIP) über alle Echozeiten (letzte Achse)
mip_3d = np.max(mag_array, axis=-1)

# 2. Absolutes globales Maximum über das gesamte gewählte Volumen finden
global_max = np.max(mip_3d)

# 3. Schwellenwert nach Stelter et al. anwenden (7,5% = 0.075)
threshold_percentage = 0.075
mask = mip_3d > (threshold_percentage * global_max)



##------- Verbesserte Breast Maske-----------##
mask_mip = mask.copy()  # Rohmaske (7,5 %-MIP-Schwelle) für den Vergleich aufheben

if BREAST_MASK_ENABLED:
    print("Verfeinere Maske zur Brustmaske...")
    os.makedirs(output_dir, exist_ok=True)

    if BM_POLYGON_MODE == "single":
        polygon = parse_polygon(BM_POLYGON) if BM_POLYGON else None
        polygon_keyframes = None

    elif BM_POLYGON_MODE == "interpolated":
        polygon = None
        polygon_keyframes = parse_polygon_keyframes(BM_POLYGON_KEYFRAMES)

    else:
        raise ValueError(
            f"Unbekannter BM_POLYGON_MODE: {BM_POLYGON_MODE}"
        )

    mask = refine_hmrgc_mask(
        mask_mip,
        mip_3d,
        crop=parse_crop(BM_CROP) if BM_CROP else None,
        polygon=polygon,
        polygon_keyframes=polygon_keyframes,
        open_r=BM_OPEN_RADIUS,
        close_r=BM_CLOSE_RADIUS,
        fill_slices=BM_FILL_SLICES,
        qc_png=os.path.join(output_dir, "breast_mask_qc.png"),
        # qc_slices=[110, 118, 250],
    )

    if MASK_PREVIEW_ONLY:
        print("MASK_PREVIEW_ONLY aktiv: QC-Bilder prüfen. Beende.")
        sys.exit(0)

## --- AUTOMATISCHE MASKE ERZEUGEN ---
## Wir erstellen eine Maske basierend auf der Signalstärke im Betragsbild
#mask = np.zeros((rows, columns, num_slices), dtype=bool)
#for s_idx in range(num_slices):
#    # Nutze das erste Echo als Referenz für die Körperkontur
#    if (s_idx, 0) in mag_dict:
 #       mag_slice = mag_dict[(s_idx, 0)]
  #      # Schwellenwert: Alles was heller als z.B. 3% vom Maximalwert ist, gehört zum Gewebe
  #      thresh = 0.03 * np.max(mag_slice)
   #     mask[:, :, s_idx] = mag_slice > thresh

# ==========================================
# 5. HMRGC AUSFÜHREN
# ==========================================
print("Initialisiere MultiEcho und starte Graph-Cut...")

g = MultiEcho(signal, mask, params)
g.r2star_correction = False   # Bei Bedarf auf True setzen

# Algorithmus starten
g.perform()

# ==========================================
# 6. ERGEBNISSE ABRUFEN
# ==========================================
print("Verfügbare Bilder im Ergebnis:", g.images.keys())

fieldmap = g.fieldmap
waterimg = g.images['water']  # Das sollte da sein


# Wasserbild auf Datentyp und komplexe Werte untersuchen
print("\n--- Wasserbild-Inspektion ---")
print(f"Datentyp: {waterimg.dtype}")
print(f"Komplex: {np.iscomplexobj(waterimg)}")

if np.iscomplexobj(waterimg):
    print(f"Max. Realteil: {np.max(np.abs(waterimg.real)):.4f}")
    print(f"Max. Imaginärteil: {np.max(np.abs(waterimg.imag)):.4f}")
    print(f"Max. Betrag: {np.max(np.abs(waterimg)):.4f}")
else:
    print(f"Max. Wert: {np.max(np.abs(waterimg)):.4f}")


print("Berechnung erfolgreich abgeschlossen!")
print(f"Shape der Feldkarte: {fieldmap.shape}")
print(f"Shape des Wasser-Bildes: {waterimg.shape}")


# ==========================================
# 7. DATEN-TEST & INSPEKTION
# ==========================================
# print("\n--- Daten-Inspektion ---")
# print(f"Shape des Signal-Arrays: {signal.shape}")
# print(f"Datentyp: {signal.dtype}")
# print(f"Min-Wert im Signal: {np.min(signal)}")
# print(f"Max-Wert im Signal: {np.max(signal)}")
# print(f"Enthält das Array Nicht-Null-Werte? {not np.all(signal == 0)}")



# ==========================================
# 8. Exemplarische Feldkarte plotten
# ==========================================
# Mittlere Schicht aus dem Test-Ausschnitt auswählen 
slice_idx = 5

plt.figure(figsize=(12, 6))

# 1. Feldkarte plotten
plt.subplot(1, 2, 1)
plt.imshow(fieldmap[:, :, slice_idx], cmap='gray', vmin=-100, vmax=100)
plt.title(f"Feldkarte (Schicht {slice_idx})")
plt.colorbar(label="Hz")
plt.axis('off')

# 2. Wasser-Bild (Magnitude) plotten
plt.subplot(1, 2, 2)
plt.imshow(np.abs(waterimg[:, :, slice_idx]), cmap='gray')
plt.title(f"InPhase-Bild (Schicht {slice_idx})")
plt.colorbar(label="Signalstärke")
plt.axis('off')

plt.tight_layout()
plt.show()



# ==========================================
# 9. ERGEBNISSE SPEICHERN 
# ==========================================
import datetime
os.makedirs(output_dir, exist_ok=True)

# 1. Feldkarte in ppm umrechnen & Arrays auf float32 optimieren (Halbiert die Dateigröße & RAM)
center_freq_hz = params['centerFreq_Hz']
fieldmap_hz_f32 = fieldmap.astype(np.float32)
fieldmap_ppm_f32 = ((fieldmap / center_freq_hz) * 1e6).astype(np.float32)
inphase_img_f32 = np.abs(waterimg).astype(np.float32) #DS
mask_bool = mask.astype(bool)  # Maske kompakt als Boolean

# 2. Geometrie- und Positionsdaten aufbereiten
orientation = np.array(ref_ds.ImageOrientationPatient, dtype=float)
patient_position = str(getattr(ref_ds, "PatientPosition", "unbekannt"))
slice_spacing = float(np.median(np.diff(all_sorted_slices))) if len(all_sorted_slices) > 1 else float(getattr(ref_ds, "SliceThickness", 1.0))

# Voxelgröße anpassen, damit der z-Wert exakt mit dem echten Schichtabstand übereinstimmt
voxel_size = list(params['voxelSize_mm'])
voxel_size[2] = slice_spacing
voxel_size_arr = np.array(voxel_size, dtype=float)

slice_positions_mm = np.array(sorted_slices, dtype=float)
axis_order = np.array(["row", "col", "slice"])
creation_date = datetime.datetime.now().isoformat()

# 3. Alles gebündelt als .npz speichern (inklusive aller Metadaten)
np.savez_compressed(
    os.path.join(output_dir, "qsm_fieldmap_bundle.npz"),
    # Bilddaten & Maske (kompakt & in float32)
    fieldmap_hz=fieldmap_hz_f32,
    fieldmap_ppm=fieldmap_ppm_f32,
    inphase_img=inphase_img_f32,
    mask=mask_bool,
    # Grundlegende Messparameter
    TE_s=params['TE_s'],
    centerFreq_Hz=center_freq_hz,
    voxelSize_mm=voxel_size_arr,
    fieldStrength_T=params['fieldStrength_T'],
    # Geometrie & Raumkoordinaten
    image_orientation=orientation,
    patient_position=patient_position,
    slice_spacing=slice_spacing,
    slice_positions_mm=slice_positions_mm,
    # Reproduzierbarkeits-Metadaten
    axis_order=axis_order,
    signal_model='W',
    mask_threshold=0.075,
    r2star_correction=False,
    creation_date=creation_date
)

print(f"Optimiertes QSM-Bundle erfolgreich gespeichert unter: {output_dir}")



# ==========================================
# 10. FIELDMAP UND MASKE ALS NIFTI SPEICHERN
# ==========================================

print("\n--- Erzeuge NIfTI-Dateien für qsmwrap ---")

from pathlib import Path

# Ordner mit den ursprünglichen dcm2niix-NIfTI-Dateien
nifti_source_dir = Path(output_dir) / "nifti_baseline"

# Referenz: erstes Echo, Magnitude (keine Phasendatei)
reference_candidates = [
    p for p in nifti_source_dir.glob("*_1_*.nii.gz")
    if not p.name.endswith("_ph.nii.gz")
]

if len(reference_candidates) != 1:
    raise RuntimeError(
        f"Erwartet wurde genau eine Referenz-NIfTI-Datei, "
        f"gefunden: {len(reference_candidates)}"
    )

reference_img = nib.load(str(reference_candidates[0]))

# Referenz-NIfTI auf gültige Dimensionen prüfen
if len(reference_img.shape) != 3:
    raise RuntimeError(
        f"Referenz-NIfTI muss 3D sein, gefunden: {reference_img.shape}"
    )

print(f"Referenz-NIfTI Dimensionen: {reference_img.shape}")
print(f"Referenz-NIfTI Voxelgröße: {reference_img.header.get_zooms()[:3]}")

# Die hmrGC-Schichtpositionen auf die NIfTI-Schichtindizes abbilden
affine = reference_img.affine

if not np.isclose(affine[2, 0], 0) or not np.isclose(affine[2, 1], 0):
    raise RuntimeError("Die NIfTI-Z-Achse ist nicht wie erwartet ausgerichtet.")

z_origin = affine[2, 3]
z_spacing = affine[2, 2]

if np.isclose(z_spacing, 0):
    raise RuntimeError("Ungültiger NIfTI-Schichtabstand.")

slice_positions = np.asarray(sorted_slices, dtype=float)

slice_indices = np.rint(
    (slice_positions - z_origin) / z_spacing
).astype(int)

# Prüfen, ob die Schichtpositionen zur Referenz-NIfTI passen
reconstructed_positions = z_origin + slice_indices * z_spacing

if not np.all(np.abs(reconstructed_positions - slice_positions) < 0.1):
    raise RuntimeError(
        "DICOM-Schichtpositionen passen nicht zur NIfTI-Geometrie. "
        "NIfTI-Export abgebrochen."
    )

if np.any(slice_indices < 0) or np.any(slice_indices >= reference_img.shape[2]):
    raise RuntimeError("Schichtindex liegt außerhalb der Referenz-NIfTI.")

if not np.all(np.diff(slice_indices) == 1):
    raise RuntimeError("Die ausgewählten NIfTI-Schichten sind nicht zusammenhängend.")

start_idx = int(slice_indices[0])
end_idx = int(slice_indices[-1]) + 1

print(f"Verwendete NIfTI-Schichten: {start_idx} bis {end_idx - 1}")

# Referenz-NIfTI auf exakt dieselben Schichten zuschneiden
reference_crop = reference_img.slicer[:, :, start_idx:end_idx]

# hmrGC-Achsen in NIfTI-Orientierung transformieren
fieldmap_nifti = np.flip(
    np.transpose(fieldmap_hz_f32, (1, 0, 2)),
    axis=(0, 1)
).copy()

mask_nifti = np.flip(
    np.transpose(mask_bool, (1, 0, 2)),
    axis=(0, 1)
).copy()

# In-Plane-Dimensionen müssen übereinstimmen
if fieldmap_nifti.shape[:2] != reference_img.shape[:2]:
    raise RuntimeError(
        f"In-Plane-Dimensionen stimmen nicht überein: "
        f"Fieldmap {fieldmap_nifti.shape[:2]} vs. "
        f"Referenz {reference_img.shape[:2]}"
    )

# Dimensionsprüfung
if fieldmap_nifti.shape != reference_crop.shape:
    raise RuntimeError(
        f"Fieldmap-Dimensionen {fieldmap_nifti.shape} "
        f"passen nicht zur Referenz {reference_crop.shape}"
    )

if mask_nifti.shape != reference_crop.shape:
    raise RuntimeError(
        f"Masken-Dimensionen {mask_nifti.shape} "
        f"passen nicht zur Referenz {reference_crop.shape}"
    )

# NIfTI-Dateien mit Referenz-Geometrie erzeugen
header = reference_crop.header.copy()

fieldmap_img = nib.Nifti1Image(
    fieldmap_nifti.astype(np.float32),
    reference_crop.affine,
    header=header.copy()
)

mask_img = nib.Nifti1Image(
    mask_nifti.astype(np.uint8),
    reference_crop.affine,
    header=header.copy()
)

# qform und sform explizit von der Referenz übernehmen
qform, qcode = reference_crop.get_qform(coded=True)
sform, scode = reference_crop.get_sform(coded=True)

fieldmap_img.set_qform(qform, int(qcode))
fieldmap_img.set_sform(sform, int(scode))

mask_img.set_qform(qform, int(qcode))
mask_img.set_sform(sform, int(scode))

# Dateien speichern
fieldmap_path = Path(output_dir) / "fieldmap_hz.nii.gz"
mask_path = Path(output_dir) / "hmrGC_mask.nii.gz"

nib.save(fieldmap_img, str(fieldmap_path))
nib.save(mask_img, str(mask_path))

print("\nNIfTI-Export erfolgreich:")
print(f"Fieldmap: {fieldmap_path}")
print(f"Maske:    {mask_path}")
print(f"Dimensionen: {fieldmap_img.shape}")
print(f"Voxelgröße: {fieldmap_img.header.get_zooms()[:3]}")
print(f"Orientierung: {nib.aff2axcodes(fieldmap_img.affine)}")
