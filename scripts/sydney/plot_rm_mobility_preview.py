"""Plot and tabulate paired RM mobility results saved by the preview evaluator."""

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "sydney-mpl-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "sydney-xdg-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-users", type=int, default=1024)
    args = parser.parse_args()

    stem = config.OUTPUTS_DIR / "mobility" / "rm_fixed_position" / f"sydney_rm_fixed_position_mobility_n{args.n_users}"
    report = json.loads(stem.with_suffix(".json").read_text())
    rows = report["rows"]
    with np.load(stem.with_suffix(".npz")) as saved:
        rm = saved["rm_se"]
        optimum = saved["optimal_se"]
        user_ids = saved["user_ids"]
    if rm.shape != optimum.shape or rm.shape != (len(rows), len(user_ids)):
        raise ValueError("Summary and per-user result shapes do not match")

    speeds = report["conditions"]["speeds_m_s"]
    offsets = report["conditions"]["slot_offsets"]
    row_index = {(row["speed_m_s"], row["slot_offset"]): i for i, row in enumerate(rows)}
    if len(row_index) != len(rows):
        raise ValueError("Duplicate speed/slot result")

    table = []
    for speed in speeds:
        for offset in offsets:
            index = row_index[(speed, offset)]
            stationary_index = row_index[(0.0, offset)]
            paired_change = rm[index] - rm[stationary_index]
            mean_rm = float(rm[index].mean())
            mean_optimum = float(optimum[index].mean())
            table.append({
                "speed_m_s": speed,
                "slot_offset": offset,
                "time_since_position_report_ms": rows[index]["data_time_ms"],
                "rm_mean_bps_hz": mean_rm,
                "stationary_rm_mean_bps_hz": float(rm[stationary_index].mean()),
                "paired_mean_change_bps_hz": float(paired_change.mean()),
                "paired_change_se_bps_hz": float(paired_change.std(ddof=1) / np.sqrt(len(user_ids))),
                "paired_change_p10_bps_hz": float(np.quantile(paired_change, 0.10)),
                "paired_change_median_bps_hz": float(np.median(paired_change)),
                "paired_change_p90_bps_hz": float(np.quantile(paired_change, 0.90)),
                "data_time_optimal_mean_bps_hz": mean_optimum,
                "rm_percent_of_data_time_optimal": float(100 * mean_rm / mean_optimum),
            })

    csv_path = stem.with_name(stem.name + "_comparison.csv")
    with csv_path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    # Each cell shows the RM mean and its paired change from 0 m/s at that time.
    md_lines = [
        f"# Fixed-position RM: {len(user_ids)} held-out Sydney users",
        "",
        "One saved RM beam per user from the old noisy position. Data-time channels use",
        "DeepMIMO fixed-path Doppler along +x. Cells show mean RM SE in bps/Hz",
        "and the paired mean change from stationary users at the same data time.",
        "The time axis is since the position report; RM receives no pilots.",
        "",
        "| Speed | " + " | ".join(
            f"Slot {offset} ({rows[row_index[(0.0, offset)]]['data_time_ms']:.3f} ms)"
            for offset in offsets
        ) + " |",
        "| ---: | " + " | ".join("---:" for _ in offsets) + " |",
    ]
    for speed in speeds:
        cells = []
        for offset in offsets:
            entry = next(item for item in table if item["speed_m_s"] == speed and item["slot_offset"] == offset)
            cells.append(f"{entry['rm_mean_bps_hz']:.3f} ({entry['paired_mean_change_bps_hz']:+.3f})")
        md_lines.append(f"| {speed:g} m/s | " + " | ".join(cells) + " |")
    md_lines.extend([
        "",
        "The mean changes are small and do not fall steadily with speed. Individual",
        "user changes can be much larger; see the paired 10th/90th percentiles in",
        f"`{csv_path.name}`. This preview uses one direction, no new position",
        "report, no added random fading, and the saved static RM model. It is not a",
        "physical trajectory or a comparison with RP, integration, or SVM.",
        "",
    ])
    markdown_path = stem.with_name(stem.name + "_comparison.md")
    markdown_path.write_text("\n".join(md_lines))

    colors = {0.0: "#374151", 1.5: "#0072B2", 5.0: "#009E73", 15.0: "#E69F00", 30.0: "#CC79A7"}
    fig, (ax_rate, ax_change) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for speed in speeds:
        items = [item for item in table if item["speed_m_s"] == speed]
        time_ms = [item["time_since_position_report_ms"] for item in items]
        rate = [item["rm_mean_bps_hz"] for item in items]
        change = [item["paired_mean_change_bps_hz"] for item in items]
        error = [item["paired_change_se_bps_hz"] for item in items]
        label = f"{speed:g} m/s" if speed else "0 m/s (stationary)"
        ax_rate.plot(time_ms, rate, marker="o", linewidth=2, color=colors[speed], label=label)
        ax_change.errorbar(time_ms, change, yerr=error, marker="o", linewidth=1.6,
                           capsize=3, color=colors[speed], label=label)

    ax_rate.set_title("RM rate with the old position\n(y-axis zoomed)")
    ax_rate.set_ylabel("Mean spectral efficiency (bps/Hz)")
    ax_rate.set_xlabel("Time since position report (ms)")
    ax_rate.set_xticks([item["time_since_position_report_ms"] for item in table if item["speed_m_s"] == 0])
    ax_rate.grid(alpha=0.25)
    ax_rate.legend(frameon=False, fontsize=9)

    ax_change.axhline(0, color="black", linewidth=1, alpha=0.65)
    ax_change.set_title("Change from stationary, same users\n(error bars: ±1 SE across users)")
    ax_change.set_ylabel("Paired mean RM rate change (bps/Hz)")
    ax_change.set_xlabel("Time since position report (ms)")
    ax_change.set_xticks(ax_rate.get_xticks())
    ax_change.grid(alpha=0.25)

    fig.suptitle(f"Fixed-position RM under local Doppler · {len(user_ids):,} held-out users · +x motion")
    for extension in ("png", "pdf"):
        path = stem.with_name(stem.name + f"_comparison.{extension}")
        fig.savefig(path, dpi=220, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)

    full_fig, full_ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for speed in speeds:
        items = [item for item in table if item["speed_m_s"] == speed]
        full_ax.plot(
            [item["time_since_position_report_ms"] for item in items],
            [item["rm_mean_bps_hz"] for item in items],
            marker="o", linewidth=2, color=colors[speed],
            label=f"{speed:g} m/s" if speed else "0 m/s (stationary)",
        )
    full_ax.set_ylim(0, 8)
    full_ax.set_xticks([item["time_since_position_report_ms"] for item in table if item["speed_m_s"] == 0])
    full_ax.set_xlabel("Time since position report (ms)")
    full_ax.set_ylabel("Mean spectral efficiency (bps/Hz)")
    full_ax.set_title(f"Fixed-position RM under local Doppler · {len(user_ids):,} held-out users")
    full_ax.grid(alpha=0.25)
    full_ax.legend(frameon=False, fontsize=9, loc="lower left")
    for extension in ("png", "pdf"):
        path = stem.with_name(stem.name + f"_full_scale.{extension}")
        full_fig.savefig(path, dpi=220, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(full_fig)
    print(f"Saved {csv_path} and {markdown_path}")


if __name__ == "__main__":
    main()
