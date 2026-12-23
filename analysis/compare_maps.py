"""
compare_maps.py
===============
Reads your 3 results CSV files, then produces a single image with:

  LEFT  — mAP50    chart  (all 3 runs overlaid, best.pt cutline per run)
  MIDDLE — mAP50-95 chart (all 3 runs overlaid, best.pt cutline per run)
  RIGHT — comparison table (best value, best epoch, final value per run)

WHERE TO PUT YOUR FILES
-----------------------
Same folder as your 3 CSV files:

    your_folder/
        compare_maps.py
        resultsV1.0.csv
        resultsV1.1.csv
        resultsV1.2.csv

Then run:
    python compare_maps.py

Or pass the folder path:
    python compare_maps.py /path/to/your/csvs

OUTPUT
------
    map_comparison.png   (saved next to this script)

REQUIREMENTS
------------
    pip install pandas matplotlib numpy
"""

import os, sys, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec

# ── Config ───────────────────────────────────────────────────────────────────
SMOOTH_WIN  = 9
COL_M50     = "metrics/mAP50(B)"
COL_M95     = "metrics/mAP50-95(B)"

# Colors per run  (blue / orange-red / green)
RUN_COLORS  = ["#1a56db", "#e05c00", "#16a34a"]
SMOOTH_ALPHA = 0.45

# ── Helpers ──────────────────────────────────────────────────────────────────
def smooth(arr, w=9):
    out = np.empty(len(arr), dtype=float)
    for i in range(len(arr)):
        sl = arr[max(0, i - w + 1):i + 1]
        out[i] = float(sl.mean())
    return out


def read_csv(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def plot_map_axis(ax, runs_data, col, title, colors):
    """
    Draw overlaid curves for all runs on one axis.
    runs_data: list of (label, df)
    """
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("#d1d5db")
    ax.grid(True, linewidth=0.4, color="#e5e7eb", zorder=0)

    for (label, df), color in zip(runs_data, colors):
        if col not in df.columns:
            continue

        epochs = np.arange(1, len(df) + 1)
        raw    = df[col].to_numpy(dtype=float)
        smth   = smooth(raw, SMOOTH_WIN)
        bi     = int(np.argmax(raw))
        bval   = float(raw[bi])

        # raw line + orange dots every 4th epoch
        ax.plot(epochs, raw, color=color, linewidth=1.6,
                zorder=3, label=label)
        mask = (np.arange(len(epochs)) % 4 == 0)
        ax.scatter(epochs[mask], raw[mask],
                   color="#f97316", s=12, zorder=4, linewidths=0)

        # smooth dashed
        ax.plot(epochs, smth, color=color, linewidth=1.1,
                linestyle=(0, (5, 4)), alpha=SMOOTH_ALPHA, zorder=2)

        # best.pt vertical cutline
        ax.axvline(x=epochs[bi], color=color, linewidth=1.3,
                   linestyle=(0, (4, 3)), zorder=5, alpha=0.85)

        # best.pt label
        xmax   = float(epochs[-1])
        ylo, yhi = ax.get_ylim()
        lx = epochs[bi] + xmax * 0.015
        ha = "left"
        if epochs[bi] > xmax * 0.72:
            lx, ha = epochs[bi] - xmax * 0.015, "right"

        ax.text(lx, ylo + (yhi - ylo) * 0.04,
                f"best.pt\n{bval:.4f}",
                fontsize=7, color=color, ha=ha, va="bottom", zorder=6,
                bbox=dict(boxstyle="round,pad=0.22", fc="white",
                          ec=color, lw=0.6, alpha=0.9))

    ax.set_title(title, fontsize=10, pad=6, color="#111827")
    ax.tick_params(labelsize=8, colors="#6b7280", length=2, width=0.5)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(5, integer=True))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(5))
    ax.set_xlabel("Epoch", fontsize=8, color="#6b7280", labelpad=3)

    # legend (lines only, no dots)
    handles = [mpatches.Patch(color=c, label=l)
               for (l, _), c in zip(runs_data, colors)]
    ax.legend(handles=handles, fontsize=7.5, loc="lower right",
              framealpha=0.92, edgecolor="#d1d5db",
              handlelength=1.4, handletextpad=0.5)


def build_table(ax, runs_data, colors):
    """
    Draw a clean comparison table on ax.
    Columns: Run | mAP50 best | @epoch | mAP50-95 best | @epoch | final mAP50 | final mAP50-95
    """
    ax.axis("off")

    col_labels = [
        "Run",
        "mAP50\nbest",
        "@ ep",
        "mAP50-95\nbest",
        "@ ep",
        "mAP50\nfinal",
        "mAP50-95\nfinal",
    ]

    rows = []
    best_m50_val  = -1
    best_m95_val  = -1
    best_m50_row  = -1
    best_m95_row  = -1

    for ridx, (label, df) in enumerate(runs_data):
        row = [label]
        for col in [COL_M50, COL_M95]:
            if col in df.columns:
                raw  = df[col].to_numpy(dtype=float)
                bi   = int(np.argmax(raw))
                bval = float(raw[bi])
                row.append(f"{bval:.4f}")
                row.append(str(bi + 1))
                if col == COL_M50 and bval > best_m50_val:
                    best_m50_val = bval
                    best_m50_row = ridx
                if col == COL_M95 and bval > best_m95_val:
                    best_m95_val = bval
                    best_m95_row = ridx
            else:
                row += ["—", "—"]
        # final epoch values
        for col in [COL_M50, COL_M95]:
            if col in df.columns:
                row.append(f"{float(df[col].iloc[-1]):.4f}")
            else:
                row.append("—")
        rows.append(row)

    n_cols = len(col_labels)
    n_rows = len(rows)

    # table geometry
    col_w  = [0.18, 0.13, 0.08, 0.15, 0.08, 0.13, 0.15]
    x_pos  = []
    cx = 0.0
    for w in col_w:
        x_pos.append(cx + w / 2)
        cx += w

    total_w = sum(col_w)
    row_h   = 0.13
    header_y = 0.88

    # ── header background ──
    ax.add_patch(mpatches.FancyBboxPatch(
        (0, header_y - row_h * 0.5), total_w, row_h,
        boxstyle="square,pad=0", fc="#f3f4f6", ec="#d1d5db", lw=0.6,
        transform=ax.transData, zorder=1))

    for xi, label in zip(x_pos, col_labels):
        ax.text(xi, header_y, label, ha="center", va="center",
                fontsize=7.5, color="#374151", fontweight="bold",
                transform=ax.transData, zorder=2)

    # ── data rows ──
    for ridx, row in enumerate(rows):
        ry = header_y - row_h * (ridx + 1)
        bg = "#fafafa" if ridx % 2 == 0 else "white"
        ax.add_patch(mpatches.FancyBboxPatch(
            (0, ry - row_h * 0.5), total_w, row_h,
            boxstyle="square,pad=0", fc=bg, ec="#e5e7eb", lw=0.4,
            transform=ax.transData, zorder=1))

        for cidx, (xi, cell) in enumerate(zip(x_pos, row)):
            # highlight best mAP50 and mAP50-95 cells
            is_best = (
                (cidx == 1 and ridx == best_m50_row) or
                (cidx == 3 and ridx == best_m95_row)
            )
            fc = colors[ridx] if cidx == 0 else "none"
            txt_color = "white" if cidx == 0 else (
                colors[ridx] if is_best else "#111827"
            )
            fw = "bold" if (cidx == 0 or is_best) else "normal"

            if cidx == 0:
                ax.add_patch(mpatches.FancyBboxPatch(
                    (xi - col_w[0] / 2 + 0.004, ry - row_h * 0.42),
                    col_w[0] - 0.008, row_h * 0.84,
                    boxstyle="round,pad=0.005", fc=fc, ec="none",
                    transform=ax.transData, zorder=2))

            ax.text(xi, ry, cell, ha="center", va="center",
                    fontsize=7.5, color=txt_color, fontweight=fw,
                    transform=ax.transData, zorder=3)

    # ── border around whole table ──
    ax.add_patch(mpatches.FancyBboxPatch(
        (0, header_y - row_h * (n_rows + 0.5)), total_w, row_h * (n_rows + 1),
        boxstyle="round,pad=0.005", fc="none", ec="#d1d5db", lw=0.8,
        transform=ax.transData, zorder=0))

    ax.set_xlim(-0.01, total_w + 0.01)
    ax.set_ylim(header_y - row_h * (n_rows + 0.6), header_y + row_h * 0.8)

    # note under table
    ax.text(total_w / 2, header_y - row_h * (n_rows + 0.55),
            "Bold = best across all runs   |   @ ep = epoch of best value",
            ha="center", va="top", fontsize=6.5, color="#9ca3af",
            transform=ax.transData)

    ax.set_title("Comparison summary", fontsize=10, pad=6, color="#111827")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    src = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 \
          else os.path.dirname(os.path.abspath(__file__))

    if not os.path.isdir(src):
        print(f"ERROR: '{src}' is not a directory.")
        sys.exit(1)

    csv_files = sorted(glob.glob(os.path.join(src, "*.csv")))
    if not csv_files:
        print(f"No .csv files found in: {src}")
        sys.exit(1)

    print(f"Found {len(csv_files)} CSV file(s):")
    for f in csv_files:
        print(f"  {os.path.basename(f)}")

    runs_data = []
    for idx, path in enumerate(csv_files, start=1):
        df    = read_csv(path)
        label = f"Result {idx}  ({os.path.basename(path)})"
        runs_data.append((label, df))
        print(f"  Result {idx}: {len(df)} epochs")

    colors = RUN_COLORS[:len(runs_data)]

    # ── Layout: 2 charts + 1 table ───────────────────────────────────────────
    fig = plt.figure(figsize=(18, 5.5))
    fig.patch.set_facecolor("white")
    gs  = GridSpec(1, 3, figure=fig,
                   left=0.05, right=0.97, top=0.88, bottom=0.13,
                   wspace=0.32)

    ax_m50  = fig.add_subplot(gs[0, 0])
    ax_m95  = fig.add_subplot(gs[0, 1])
    ax_tbl  = fig.add_subplot(gs[0, 2])

    plot_map_axis(ax_m50, runs_data, COL_M50,  "metrics/mAP50(B)",    colors)
    plot_map_axis(ax_m95, runs_data, COL_M95,  "metrics/mAP50-95(B)", colors)
    build_table(ax_tbl, runs_data, colors)

    fig.suptitle("mAP Comparison — All 3 Results", fontsize=13,
                 color="#111827", fontweight="normal", y=0.97)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "map_comparison.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
