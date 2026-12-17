#!/usr/bin/env python
"""
check_fieldmap_wraps.py - Feldkarte aus dem hmrGC-Bundle auf Wrap-Fehler prüfen.

Idee: Aus zwei Echos ist die Feldkarte nur modulo einer Periode 1/dTE bestimmt.
Ein Entfaltungsfehler verschiebt ein zusammenhängendes Gebiet um ein ganzzahliges
Vielfaches dieser Periode. Das Zwei-Echo-Residuum kann das NICHT erkennen (es ist
selbst periodisch). Erkennbar sind solche Fehler nur räumlich: als Sprünge der Feldkarte
zwischen Nachbarvoxeln von etwa einer Periode.

Gemeldet werden:
  - Periode in Hz und ppm
  - Anteil der maskierten Voxel mit |f| > Periode/2 (Information, kein Fehler an sich)
  - Anzahl und Anteil der Nachbarpaare mit Sprung > frac * Periode
  - zusammenhängende Cluster markierter Voxel (große, flächige Cluster sind verdächtiger
    als vereinzelte Rauschvoxel)
  - QC-Bilder (Feldkarte, markierte Voxel) und Histogramm

Aufruf:
  python check_fieldmap_wraps.py --bundle C:\\QSM\\fieldmapping-hmrGC\\output\\qsm_fieldmap_bundle.npz
"""
import argparse
import os

import numpy as np
from scipy import ndimage as ndi
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def jump_flags(f, mask, thresh_hz):
    """Markiert Voxel, die an einem Sprung > thresh_hz zu einem Nachbarn (beide in der Maske) beteiligt sind."""
    flagged = np.zeros(f.shape, bool)
    n_pairs = 0
    n_bad = 0
    for ax in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[ax] = slice(0, -1)
        b[ax] = slice(1, None)
        a, b = tuple(a), tuple(b)
        both = mask[a] & mask[b]
        bad = both & (np.abs(f[b] - f[a]) > thresh_hz)
        n_pairs += int(both.sum())
        n_bad += int(bad.sum())
        flagged[a] |= bad
        flagged[b] |= bad
    return flagged, n_pairs, n_bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True, help="qsm_fieldmap_bundle.npz")
    ap.add_argument("--frac", type=float, default=0.5, help="Sprungschwelle als Anteil der Periode (Standard 0,5)")
    ap.add_argument("--min-cluster", type=int, default=50, help="Mindestgröße für gemeldete Cluster (Voxel)")
    ap.add_argument("--slices", type=int, nargs="*", default=None, help="Schichtindizes für das QC-Bild")
    ap.add_argument("--out-prefix", default=None, help="Präfix für die Ausgabedateien (Standard: neben dem Bundle)")
    ap.add_argument("--hmrgc-view", action="store_true",
                    help="in hmrGC-Achsenreihenfolge anzeigen statt in NIfTI-Orientierung")
    args = ap.parse_args()

    B = np.load(args.bundle, allow_pickle=True)
    f = B["fieldmap_hz"].astype(np.float32)
    mask = B["mask"].astype(bool)
    te = np.asarray(B["TE_s"], dtype=float)
    center = float(B["centerFreq_Hz"])
    if te.size < 2:
        raise SystemExit("Mindestens zwei Echozeiten nötig.")
    dte = float(te[1] - te[0])
    period = 1.0 / dte
    thresh = args.frac * period

    print(f"TE (ms): {np.round(te * 1e3, 3).tolist()}  ->  dTE = {dte * 1e3:.3f} ms")
    print(f"Periode 1/dTE = {period:.1f} Hz = {period / center * 1e6:.2f} ppm (Mittenfrequenz {center / 1e6:.2f} MHz)")
    print(f"eindeutiger Bereich ohne Entfaltung: +/- {period / 2:.1f} Hz")

    fm = f[mask]
    p = np.percentile(fm, [0.1, 50, 99.9])
    print(f"Feldkarte in Maske: 0,1 %-Perzentil {p[0]:.1f} Hz, Median {p[1]:.1f} Hz, 99,9 %-Perzentil {p[2]:.1f} Hz")
    outside = np.mean(np.abs(fm) > period / 2)
    print(f"Anteil Maskenvoxel mit |f| > Periode/2: {outside * 100:.3f} %  (nur Information)")

    flagged, n_pairs, n_bad = jump_flags(f, mask, thresh)
    print(f"Nachbarpaare mit Sprung > {args.frac:.2f} x Periode ({thresh:.1f} Hz): "
          f"{n_bad:,d} von {n_pairs:,d} ({100 * n_bad / max(n_pairs, 1):.4f} %)")

    lab, n = ndi.label(flagged, structure=ndi.generate_binary_structure(3, 2))
    if n:
        sizes = np.asarray(ndi.sum(flagged, lab, index=np.arange(1, n + 1)))
        big = np.where(sizes >= args.min_cluster)[0]
        print(f"markierte Cluster: {n}, davon >= {args.min_cluster} Voxel: {big.size}")
        for idx in big[np.argsort(-sizes[big])][:5]:
            com = ndi.center_of_mass(flagged, lab, idx + 1)
            print(f"  Cluster {idx + 1}: {int(sizes[idx])} Voxel, Schwerpunkt (row, col, slice) = "
                  f"({com[0]:.0f}, {com[1]:.0f}, {com[2]:.0f})")
    per_slice = flagged.sum(axis=(0, 1))
    worst = np.argsort(-per_slice)[:5]
    print("Schichten mit den meisten markierten Voxeln:",
          ", ".join(f"{int(k)} ({int(per_slice[k])})" for k in worst))

    prefix = args.out_prefix or os.path.splitext(args.bundle)[0] + "_wrapcheck"

    # Darstellung
    if args.hmrgc_view:
        fv, mv, flv = f, mask, flagged
        extent_lbl = ("col", "row")
        show = lambda a, k: a[:, :, k]
        origin = "upper"
    else:
        from breast_mask import to_nifti_orient
        fv, mv, flv = to_nifti_orient(f), to_nifti_orient(mask), to_nifti_orient(flagged)
        extent_lbl = ("i (Voxel)", "j (Voxel)")
        show = lambda a, k: a[:, :, k].T
        origin = "lower"

    nz = f.shape[2]
    slices = args.slices if args.slices else sorted(set(np.linspace(0, nz - 1, 4).astype(int).tolist()))
    fig, axes = plt.subplots(len(slices), 2, figsize=(11, 5 * len(slices)))
    axes = np.atleast_2d(axes)
    for r, k in enumerate(slices):
        img = np.where(show(mv, k), show(fv, k), np.nan)
        im = axes[r, 0].imshow(img, cmap="RdBu_r", vmin=-period / 2, vmax=period / 2, origin=origin)
        axes[r, 0].set_title(f"Feldkarte (Hz), Schicht {k}, Skala +/- Periode/2")
        fig.colorbar(im, ax=axes[r, 0], fraction=0.046)
        axes[r, 1].imshow(np.where(show(mv, k), 0.5, 0.0), cmap="gray", vmin=0, vmax=1, origin=origin)
        ys, xs = np.nonzero(show(flv, k))
        axes[r, 1].scatter(xs, ys, s=2, c="r")
        axes[r, 1].set_title(f"Sprünge > {args.frac:.2f} x Periode (rot), Schicht {k}")
        for c in range(2):
            axes[r, c].set_xlabel(extent_lbl[0])
            axes[r, c].set_ylabel(extent_lbl[1])
    fig.tight_layout()
    fig.savefig(prefix + "_slices.png", dpi=110)
    plt.close(fig)

    plt.figure(figsize=(8, 4))
    plt.hist(fm, bins=200)
    for v in (-period / 2, period / 2):
        plt.axvline(v, color="r", ls="--")
    plt.yscale("log")
    plt.xlabel("Feldkarte (Hz)")
    plt.ylabel("Voxel (log)")
    plt.title("Histogramm der Feldkarte in der Maske (rot: +/- Periode/2)")
    plt.tight_layout()
    plt.savefig(prefix + "_hist.png", dpi=110)
    plt.close()
    print("QC-Bilder:", prefix + "_slices.png", "und", prefix + "_hist.png")


if __name__ == "__main__":
    main()