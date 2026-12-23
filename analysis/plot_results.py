"""
plot_results.py
===============
Reads your 3 results.csv files, generates all individual metric plots
in the Ultralytics style, then saves everything into result1/, result2/, result3/.

WHERE TO PUT YOUR FILES
-----------------------
Put this script in the SAME folder as your 3 CSV files:

    your_folder/
        plot_results.py       <- this script
        results1.csv          <- your 3 CSVs (any name, sorted A to Z = result1, 2, 3)
        results2.csv
        results3.csv

Then run:
    python plot_results.py

Or pass the folder path as a CLI argument:
    python plot_results.py /path/to/your/csvs

OUTPUT
------
    result1/
        results.csv           (copy of your first CSV)
        Train_Box_Loss.png
        Train_Cls_Loss.png
        Train_DFL_Loss.png
        Precision.png
        Recall.png
        Val_Box_Loss.png
        Val_Cls_Loss.png
        Val_DFL_Loss.png
        mAP@0.5.png
        mAP@0.5_0.95.png
        results_combined.png  (full 2x5 Ultralytics-style grid)
    result2/  (same structure)
    result3/  (same structure)

REQUIREMENTS
------------
    pip install pandas matplotlib numpy
"""

import os, sys, glob, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.ticker as mticker

# ── Style constants (Ultralytics palette) ───────────────────────────────────
BLUE       = "#1a56db"
ORANGE     = "#f97316"
GREEN      = "#16a34a"
SMOOTH_WIN = 9

# ── Column name | filename | display title | is_map_metric ───────────────────
METRICS = [
    ("train/box_loss",       "Train_Box_Loss.png",  "train/box_loss",        False),
    ("train/cls_loss",       "Train_Cls_Loss.png",  "train/cls_loss",        False),
    ("train/dfl_loss",       "Train_DFL_Loss.png",  "train/dfl_loss",        False),
    ("metrics/precision(B)", "Precision.png",        "metrics/precision(B)", False),
    ("metrics/recall(B)",    "Recall.png",           "metrics/recall(B)",    False),
    ("val/box_loss",         "Val_Box_Loss.png",    "val/box_loss",          False),
    ("val/cls_loss",         "Val_Cls_Loss.png",    "val/cls_loss",          False),
    ("val/dfl_loss",         "Val_DFL_Loss.png",    "val/dfl_loss",          False),
    ("metrics/mAP50(B)",     "mAP@0.5.png",         "metrics/mAP50(B)",     True),
    ("metrics/mAP50-95(B)",  "mAP@0.5_0.95.png",    "metrics/mAP50-95(B)",  True),
]

GRID_FILES = [m[1] for m in METRICS]


def smooth(arr, w=9):
    out = np.empty(len(arr), dtype=float)
    for i in range(len(arr)):
        sl = arr[max(0, i - w + 1):i + 1]
        out[i] = float(sl.mean())
    return out


def style_ax(ax):
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
        spine.set_color("#d1d5db")
    ax.tick_params(labelsize=8, colors="#6b7280", length=2, width=0.5)
    ax.grid(True, linewidth=0.4, color="#e5e7eb", zorder=0)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(5, integer=True))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(4))


def plot_metric(ax, epochs, raw, title, is_map, add_legend=False):
    smth = smooth(raw, SMOOTH_WIN)

    # blue raw line
    ax.plot(epochs, raw, color=BLUE, linewidth=1.5, zorder=2, label="results")

    # orange dots every 4th epoch
    mask = (np.arange(len(epochs)) % 4 == 0)
    ax.scatter(epochs[mask], raw[mask],
               color=ORANGE, s=14, zorder=3, linewidths=0)

    # orange dashed smooth line
    ax.plot(epochs, smth, color=ORANGE, linewidth=1.3,
            linestyle=(0, (5, 4)), zorder=2, label="smooth")

    # best.pt vertical cutline on mAP panels
    if is_map:
        bi   = int(np.argmax(raw))
        bval = float(raw[bi])
        xmax = float(epochs[-1])

        ax.axvline(x=epochs[bi], color=GREEN, linewidth=1.5,
                   linestyle=(0, (4, 3)), zorder=4)

        ylo, yhi = ax.get_ylim()
        if epochs[bi] > xmax * 0.75:
            lx, ha = epochs[bi] - xmax * 0.015, "right"
        else:
            lx, ha = epochs[bi] + xmax * 0.015, "left"

        ax.text(lx, ylo + (yhi - ylo) * 0.05,
                f"best.pt\n{bval:.3f}",
                fontsize=7.5, color=GREEN, ha=ha, va="bottom", zorder=5,
                bbox=dict(boxstyle="round,pad=0.25", fc="white",
                          ec=GREEN, lw=0.6, alpha=0.88))

    ax.set_title(title, fontsize=9, pad=5, color="#374151")
    ax.set_xlim(0, epochs[-1])
    style_ax(ax)

    if add_legend:
        ax.legend(fontsize=7.5, loc="upper right",
                  framealpha=0.9, edgecolor="#d1d5db",
                  handlelength=1.8, handletextpad=0.4)


def save_individual_pngs(df, dest_dir, epochs):
    for col, fname, title, is_map in METRICS:
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor("white")

        if col in df.columns:
            raw = df[col].to_numpy(dtype=float)
            plot_metric(ax, epochs, raw, title, is_map, add_legend=True)
        else:
            ax.text(0.5, 0.5, "column not found in CSV",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=9, color="#9ca3af")
            ax.set_title(title, fontsize=9, color="#374151", pad=5)
            style_ax(ax)

        fig.tight_layout()
        fig.savefig(os.path.join(dest_dir, fname), dpi=150,
                    bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"      {fname}")


def save_combined_grid(dest_dir, run_label):
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.patch.set_facecolor("white")
    plt.subplots_adjust(hspace=0.08, wspace=0.05,
                        left=0.005, right=0.995, top=0.93, bottom=0.01)

    for ax, fname in zip(axes.flat, GRID_FILES):
        ax.axis("off")
        p = os.path.join(dest_dir, fname)
        if os.path.isfile(p):
            ax.imshow(mpimg.imread(p), aspect="auto")

    fig.suptitle(run_label, fontsize=13, y=0.995,
                 color="#111827", fontweight="normal")

    out = os.path.join(dest_dir, "results_combined.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"   -> results_combined.png")


def process_one(csv_path, dest_dir, run_label):
    os.makedirs(dest_dir, exist_ok=True)

    # copy the CSV into the result folder
    shutil.copy2(csv_path, os.path.join(dest_dir, "results.csv"))

    # read CSV — Ultralytics adds leading spaces to column names
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    epochs = np.arange(1, len(df) + 1)

    print(f"\n  [{run_label}]  source: {os.path.basename(csv_path)}")
    print(f"   {len(df)} epochs detected")
    print(f"   Generating PNGs:")
    save_individual_pngs(df, dest_dir, epochs)
    save_combined_grid(dest_dir, run_label)


def main():
    # resolve source folder
    if len(sys.argv) > 1:
        src = os.path.abspath(sys.argv[1])
    else:
        src = os.path.dirname(os.path.abspath(__file__))

    if not os.path.isdir(src):
        print(f"ERROR: '{src}' is not a directory.")
        sys.exit(1)

    csv_files = sorted(glob.glob(os.path.join(src, "*.csv")))

    if not csv_files:
        print(f"No .csv files found in: {src}")
        print("Make sure your results CSV files are in the same folder as this script.")
        sys.exit(1)

    print(f"\nFound {len(csv_files)} CSV file(s):")
    for f in csv_files:
        print(f"  {os.path.basename(f)}")
    print("─" * 60)

    base = os.path.dirname(os.path.abspath(__file__))

    for idx, csv_path in enumerate(csv_files, start=1):
        dest_dir = os.path.join(base, f"result{idx}")
        process_one(csv_path, dest_dir, f"Result {idx}")

    print("\n" + "─" * 60)
    print("All done! Output structure:")
    for idx in range(1, len(csv_files) + 1):
        print(f"\n  result{idx}/")
        print(f"    results.csv")
        for _, fname, _, _ in METRICS:
            print(f"    {fname}")
        print(f"    results_combined.png")


if __name__ == "__main__":
    main()