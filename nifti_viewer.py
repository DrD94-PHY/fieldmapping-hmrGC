import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


# ==========================================
# KONFIGURATION
# ==========================================
npy_path = r"C:\QSM\fieldmapping-hmrGC\output_320 slices\fieldmap_full.npy"

# NumPy-Datei laden
print("Lade NumPy-Datei...")
data = np.load(npy_path)

# WICHTIG: Da es ein komplexes Bild ist, nehmen wir den Betrag für die Darstellung!
if np.iscomplexobj(data):
    print("Komplexes Array erkannt – konvertiere zu Betragsbild (Magnitude)...")
    data = np.abs(data)

print(f"Daten erfolgreich geladen! Shape: {data.shape}")

# ==========================================
# VISUALISIERUNG MIT SLIDER
# ==========================================
fig, ax = plt.subplots(figsize=(8, 8))
plt.subplots_adjust(bottom=0.2)  # Platz für den Slider schaffen

# Mittlere Schicht als Startwert
initial_slice = data.shape[2] // 2

# Perzentile für ein sauberes Auto-Windowing (schützt vor Ausreißern im Rauschen)
vmin, vmax = np.percentile(data[data != 0], (1, 99))

# Axialen Schnitt anzeigen
im = ax.imshow(data[:, :, initial_slice], cmap='gray', vmin=vmin, vmax=vmax)
ax.set_title(f"NIfTI Viewer - Schicht {initial_slice}")
ax.axis('off')
fig.colorbar(im, ax=ax, label="Feldkarte (Hz)")

# Slider-Achse definieren
ax_slider = plt.axes([0.2, 0.1, 0.6, 0.03])
slice_slider = Slider(
    ax=ax_slider,
    label='Schicht',
    valmin=0,
    valmax=data.shape[2] - 1,
    valinit=initial_slice,
    valfmt='%d'
)

# Update-Funktion beim Bewegen des Sliders
def update(val):
    s_idx = int(slice_slider.val)
    im.set_data(data[:, :, s_idx])
    ax.set_title(f"NIfTI Viewer - Schicht {s_idx}")
    fig.canvas.draw_idle()

slice_slider.on_changed(update)

plt.show()