#!/usr/bin/env python
"""
breast_mask.py - hmrGC-Maske zu einer Brustmaske nachbearbeiten und kontrollieren.

Schritte (in dieser Reihenfolge):
  1. Zuschnitt per Box (--crop) und/oder Polygon in der Schichtebene (--polygon)
  2. optional Opening (--open-radius), um dünne Verbindungen (z. B. Arm-Thorax) zu trennen
  3. größte zusammenhängende Komponente behalten (26er-Nachbarschaft, 3D)
  4. Binary Closing (3D, Kugel) schließt kleine Löcher (--close-radius)
  5. Löcher füllen (3D, optional zusätzlich je Schicht mit --fill-slices)
  6. NIfTI speichern + QC-PNG (vorher/nachher/Differenz)

Koordinaten: Achsen = Array-Achsen (i, j, k) der NIfTI-Datei. Das QC-Bild zeigt
data[:, :, k].T mit origin="lower" (x-Achse = i, y-Achse = j). Das ist eine Annahme,
passend zu den bisherigen Overview-Plots - bitte einmal gegen deine Plots pruefen.

Beispiel:
  python breast_mask.py --mask hmrGC_mask_40slices_transformed.nii.gz ^
      --mag <magnitude_echo1>.nii.gz --out breast_mask.nii.gz ^
      --crop 120:700,300:800, --close-radius 2 --fill-slices
"""
# Todo: Ergänze sagitale und koronale Maske

import argparse

import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
import matplotlib

import matplotlib.pyplot as plt
from matplotlib.path import Path


def ball(r):
    g = np.arange(-r, r + 1)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    return (x**2 + y**2 + z**2) <= r**2


def parse_crop(text):
    """'i0:i1,j0:j1,k0:k1' -> Tuple aus slices; leere Teile = ganze Achse."""
    parts = text.split(",")
    if len(parts) != 3:
        raise ValueError("--crop erwartet drei Teile: i0:i1,j0:j1,k0:k1")
    out = []
    for p in parts:
        if p.strip() == "":
            out.append(slice(None))
            continue
        a, b = p.split(":")
        out.append(slice(int(a) if a else None, int(b) if b else None))
    return tuple(out)


def parse_polygon(text):
    """'i,j;i,j;i,j;...' -> Array (N, 2) in Voxelkoordinaten (i, j)."""
    return np.array([[float(v) for v in p.split(",")] for p in text.split(";")])



def parse_polygon_keyframes(keyframes):
    """Liest und validiert Polygone für definierte Schichtindizes."""
    if len(keyframes) < 2:
        raise ValueError(
            "Für die Interpolation werden mindestens zwei Stützpolygone benötigt."
        )

    parsed = {}

    for key, value in keyframes.items():
        idx = int(key)

        if idx in parsed:
            raise ValueError(f"Doppelter Schichtindex: {idx}")

        poly = parse_polygon(value)

        if poly.ndim != 2 or poly.shape[1] != 2 or poly.shape[0] < 3:
            raise ValueError(
                f"Polygon auf Schicht {idx} muss mindestens "
                "drei Eckpunkte mit jeweils zwei Koordinaten enthalten."
            )

        if not np.all(np.isfinite(poly)):
            raise ValueError(
                f"Polygon auf Schicht {idx} enthält ungültige Koordinaten."
            )

        parsed[idx] = poly

    indices = sorted(parsed)

    vertex_counts = {parsed[k].shape[0] for k in indices}

    if len(vertex_counts) != 1:
        raise ValueError(
            "Alle Stützpolygone müssen gleich viele Eckpunkte haben."
        )

    return {k: parsed[k] for k in indices}

def polygon_mask(shape_ij, poly):
    ii, jj = np.meshgrid(np.arange(shape_ij[0]), np.arange(shape_ij[1]), indexing="ij")
    pts = np.column_stack([ii.ravel(), jj.ravel()])
    return Path(poly).contains_points(pts).reshape(shape_ij)


def largest_component(m):
    lab, n = ndi.label(m, structure=ndi.generate_binary_structure(3, 3))
    if n == 0:
        return m
    sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def process(mask, crop=None, polygon=None, polygon_keyframes=None, open_r=0, close_r=2, fill_slices=False):
    log = []
    m = mask > 0
    log.append(("Eingang", int(m.sum())))

    if crop is not None:
        keep = np.zeros_like(m)
        keep[crop] = True
        m &= keep
        log.append(("nach Box-Zuschnitt", int(m.sum())))

    if polygon is not None and polygon_keyframes is not None:
        raise ValueError(
            "Einzelpolygon und interpolierte Polygone können "
            "nicht gleichzeitig verwendet werden."
        )

    if polygon is not None:
        m &= polygon_mask(m.shape[:2], polygon)[:, :, None]
        log.append(("nach Einzelpolygon", int(m.sum())))

    elif polygon_keyframes is not None:
        indices = sorted(polygon_keyframes)

        if indices[0] < 0 or indices[-1] >= m.shape[2]:
            raise ValueError(
                "Ein Polygon-Stützpunkt liegt außerhalb des Volumens."
            )

        if len({p.shape[0] for p in polygon_keyframes.values()}) != 1:
            raise ValueError("Die Stützpolygone haben unterschiedliche Eckpunktzahlen.")

        for k in range(m.shape[2]):
            if k <= indices[0]:
                poly = polygon_keyframes[indices[0]]

            elif k >= indices[-1]:
                poly = polygon_keyframes[indices[-1]]

            else:
                upper_pos = next(
                    i for i, idx in enumerate(indices) if idx >= k
                )
                lower_idx = indices[upper_pos - 1]
                upper_idx = indices[upper_pos]

                fraction = (k - lower_idx) / (upper_idx - lower_idx)

                poly = (
                    polygon_keyframes[lower_idx] * (1 - fraction)
                    + polygon_keyframes[upper_idx] * fraction
                )

            m[:, :, k] &= polygon_mask(m.shape[:2], poly)

        log.append(("nach interpolierten Polygonen", int(m.sum())))

    if not m.any():
        raise ValueError(
            "Maske nach Polygon-Zuschnitt leer – "
            "Schichtindizes und Polygone prüfen."
        )

    if open_r > 0:
        m = ndi.binary_opening(m, structure=ball(open_r))
        log.append((f"nach Opening (r={open_r})", int(m.sum())))

    m = largest_component(m)
    log.append(("nach größter Komponente", int(m.sum())))

    if not m.any():
        raise ValueError(
            "Maske nach Auswahl der größten Komponente leer."
        )

    if close_r > 0:
        pad = close_r + 1  # Nullrand, damit das Closing am Volumenrand nichts abträgt
        mp = np.pad(m, pad)
        mp = ndi.binary_closing(mp, structure=ball(close_r))
        m = mp[pad:-pad, pad:-pad, pad:-pad]
        log.append((f"nach Closing (r={close_r})", int(m.sum())))

    m = ndi.binary_fill_holes(m)
    log.append(("nach 3D-Lochfüllung", int(m.sum())))

    if fill_slices:
        for k in range(m.shape[2]):
            m[:, :, k] = ndi.binary_fill_holes(m[:, :, k])
        log.append(("nach Lochfüllung je Schicht", int(m.sum())))

    return m, log



def qc_grid(mag, before, after, slices, out_png):
    """Erstellt Kontaktbögen mit maximal 40 Schichten pro Bild."""

    pos = mag[mag > 0]
    vmax = np.percentile(pos, 99) if pos.size else 1.0

    slices_per_page = 40
    base = out_png.rsplit(".", 1)[0]

    for page_start in range(0, len(slices), slices_per_page):
        page_slices = slices[page_start:page_start + slices_per_page]

        fig, axes = plt.subplots(8, 5, figsize=(20, 24))
        axes = np.asarray(axes)

        for idx, k in enumerate(page_slices):
            ax = axes.flat[idx]

            img = mag[:, :, k].T
            ax.imshow(
                img,
                cmap="gray",
                origin="lower",
                vmin=0,
                vmax=vmax
            )

            ax.contour(
                before[:, :, k].T,
                levels=[0.5],
                colors="r",
                linewidths=0.6
            )

            ax.contour(
                after[:, :, k].T,
                levels=[0.5],
                colors="c",
                linewidths=0.6
            )

            ax.set_title(f"Schicht {k}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

        # Nicht benötigte Felder ausblenden
        for idx in range(len(page_slices), len(axes.flat)):
            axes.flat[idx].axis("off")

        fig.suptitle(
            f"Brustmasken-QC: Schichten "
            f"{page_slices[0]}–{page_slices[-1]}",
            fontsize=14
        )

        fig.tight_layout(rect=[0, 0, 1, 0.97])

        page_number = page_start // slices_per_page + 1
        page_path = f"{base}_{page_number:02d}.png"

        fig.savefig(page_path, dpi=150)
        plt.close(fig)

        print("QC-Kontaktbogen gespeichert:", page_path)



def to_nifti_orient(a):
    """hmrGC-Achsen (row, col, slice) -> NIfTI-Orientierung (gleiche Transformation wie im Export-Block)."""
    return np.flip(np.transpose(a, (1, 0, 2)), axis=(0, 1)).copy()


def from_nifti_orient(a):
    """Umkehrung von to_nifti_orient."""
    return np.transpose(np.flip(a, axis=(0, 1)), (1, 0, 2)).copy()


def refine_hmrgc_mask(mask_hm, mag_hm, crop=None, polygon=None, polygon_keyframes=None, open_r=0,
                      close_r=2, fill_slices=True, qc_png=None, qc_slices=None):
    """
    Für den Einbau ins Feldkarten-Skript.
    Eingabe: Maske und Magnitude (z. B. MIP) in hmrGC-Reihenfolge (row, col, slice).
    crop/polygon beziehen sich auf die NIfTI-Orientierung (wie in den QC-Plots).
    Rückgabe: bool-Maske in hmrGC-Reihenfolge.
    """
    mask_n = to_nifti_orient(np.asarray(mask_hm, dtype=bool))
    mag_n = to_nifti_orient(np.asarray(mag_hm, dtype=np.float32))
    m_n, log = process(
        mask_n,
        crop=crop,
        polygon=polygon,
        polygon_keyframes=polygon_keyframes,
        open_r=open_r,
        close_r=close_r,
        fill_slices=fill_slices,
    )
    for name, n in log:
        print(f"  {name:32s} {n:>12,d} Voxel")
    if qc_png:
        nz = m_n.shape[2]
        slices = qc_slices if qc_slices is not None else list(range(nz))
        qc_grid(mag_n, mask_n, m_n, slices, qc_png)
        print("  QC-Bild:", qc_png)
    return from_nifti_orient(m_n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mask", required=True, help="Eingangsmaske (NIfTI)")
    ap.add_argument("--mag", required=True, help="Magnitude Echo 1 (NIfTI) für das QC-Bild")
    ap.add_argument("--out", required=True, help="Ausgabe-NIfTI der Brustmaske")
    ap.add_argument("--crop", default=None, help="Box 'i0:i1,j0:j1,k0:k1' (leer = ganze Achse)")
    ap.add_argument("--polygon", default=None, help="Polygon 'i,j;i,j;...' in Voxelkoordinaten")
    ap.add_argument("--open-radius", type=int, default=0)
    ap.add_argument("--close-radius", type=int, default=2)
    ap.add_argument("--fill-slices", action="store_true", help="zusätzlich Löcher je Schicht füllen")
    ap.add_argument("--qc-slices", type=int, nargs="*", default=None, help="Schichtindizes für das QC-Bild")
    ap.add_argument("--qc-png", default=None, help="Pfad für das QC-Bild (Standard: <out>_qc.png)")
    args = ap.parse_args()

    mask_img = nib.load(args.mask)
    mask = np.asarray(mask_img.dataobj)
    mag = np.asarray(nib.load(args.mag).dataobj, dtype=np.float32)
    if mag.ndim == 4:
        mag = mag[..., 0]
    if mask.shape != mag.shape:
        raise SystemExit(f"Shape passt nicht: Maske {mask.shape} vs. Magnitude {mag.shape}")

    crop = parse_crop(args.crop) if args.crop else None
    polygon = parse_polygon(args.polygon) if args.polygon else None

    m, log = process(
    mask,
    crop=crop,
    polygon=polygon,
    open_r=args.open_radius,
    close_r=args.close_radius,
    fill_slices=args.fill_slices
)
    for name, n in log:
        print(f"{name:32s} {n:>12,d} Voxel")

    hdr = mask_img.header.copy()
    hdr.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(m.astype(np.uint8), mask_img.affine, hdr), args.out)
    print("gespeichert:", args.out)

    nz = m.shape[2]
    slices = args.qc_slices if args.qc_slices else sorted(set(np.linspace(0, nz - 1, 5).astype(int).tolist()))
    png = args.qc_png or args.out.replace(".nii.gz", "").replace(".nii", "") + "_qc.png"
    qc_grid(mag, mask > 0, m, slices, png)
    print("QC-Bild:", png)


if __name__ == "__main__":
    main()