"""Save a compact RM/RP mobility comparison from paired per-user results."""

import argparse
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
    stem = config.OUTPUTS_DIR / "mobility" / "rp_fixed_pilots" / f"sydney_rp_fixed_pilots_mobility_n{args.n_users}"
    report = json.loads(stem.with_suffix(".json").read_text())
    rows = report["rows"]
    with np.load(stem.with_suffix(".npz")) as saved:
        rp_raw = saved["rp_raw_se"]
        rm = saved["rm_se"]
        user_ids = saved["user_ids"]
    if rp_raw.shape != rm.shape or rp_raw.shape != (len(rows), len(user_ids)):
        raise AssertionError("Per-user arrays do not match the result rows")
    speeds = report["conditions"]["speeds_m_s"]
    offsets = report["conditions"]["slot_offsets"]
    row_index = {(row["speed_m_s"], row["slot_offset"]): i for i, row in enumerate(rows)}

    lines = [
        f"# Moving reduced pilots: {len(user_ids):,} paired Sydney users",
        "",
        "The saved RP model receives 16 antenna values from 8 cells in slot 0:",
        "4 cells at 0.179 ms and 4 cells at 0.821 ms (two antennas per cell).",
        "then holds one beam. RM uses one noisy position report at time 0.",
        "All rates use the same held-out users and data-time channels.",
        "",
        "| Speed | Data time | RM raw | RP raw | RP with 8-cell 4.76% penalty |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for speed in speeds:
        for offset in offsets:
            row = rows[row_index[(speed, offset)]]
            lines.append(
                f"| {speed:g} m/s | {row['data_time_ms']:.3f} ms | "
                f"{row['rm_mean_se_bps_hz']:.3f} | {row['rp_raw_mean_se_bps_hz']:.3f} | "
                f"{row['rp_paper_penalty_mean_se_bps_hz']:.3f} |"
            )
    last_offset = offsets[-1]
    stationary = rp_raw[row_index[(0.0, last_offset)]]
    moving = rp_raw[row_index[(speeds[-1], last_offset)]]
    difference = moving - stationary
    lines.extend([
        "",
        f"At {speeds[-1]:g} m/s and {rows[row_index[(speeds[-1], last_offset)]]['data_time_ms']:.3f} ms, "
        f"the paired RP raw change from stationary is {difference.mean():+.3f} bps/Hz "
        f"(descriptive SE {difference.std(ddof=1) / np.sqrt(len(difference)):.3f}).",
        "",
        "The net column uses a fixed per-slot penalty for comparison. Pilots were",
        "actually sampled only in slot 0, so these numbers are not a measured",
        "multi-slot throughput. Each of 8 cells has two antenna channel values",
        "under ideal orthogonal-code recovery; the code waveform is not simulated.",
        "No new pilot occasion or",
        "ray tracing along the path is simulated.",
        "",
    ])
    stem.with_name(stem.name + "_comparison.md").write_text("\n".join(lines))

    colors = {0.0: "#374151", 1.5: "#0072B2", 5.0: "#009E73", 15.0: "#E69F00", 30.0: "#CC79A7"}
    fig, (ax_rate, ax_change) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for speed in speeds:
        indices = [row_index[(speed, offset)] for offset in offsets]
        times = [rows[i]["data_time_ms"] for i in indices]
        ax_rate.plot(times, [rows[i]["rp_raw_mean_se_bps_hz"] for i in indices], marker="o", color=colors[speed], label=f"RP {speed:g} m/s")
        changes = [float((rp_raw[i] - rp_raw[row_index[(0.0, offset)]]).mean()) for i, offset in zip(indices, offsets)]
        ax_change.plot(times, changes, marker="o", color=colors[speed], label=f"{speed:g} m/s")
    rm_indices = [row_index[(0.0, offset)] for offset in offsets]
    ax_rate.plot([rows[i]["data_time_ms"] for i in rm_indices], [rows[i]["rm_mean_se_bps_hz"] for i in rm_indices],
                 linestyle="--", color="black", label="RM, stationary")
    ax_rate.set_title("RP raw SE by speed")
    ax_rate.set_ylabel("Mean spectral efficiency (bps/Hz)")
    ax_rate.legend(frameon=False, fontsize=8)
    ax_change.set_title("RP change from stationary on the same users")
    ax_change.set_ylabel("Paired mean change (bps/Hz)")
    ax_change.axhline(0, color="black", linewidth=1)
    for ax in (ax_rate, ax_change):
        ax.set_xlabel("Time since initial position report (ms)")
        ax.grid(alpha=0.25)
        ax.set_xticks([rows[i]["data_time_ms"] for i in rm_indices])
    for extension in ("png", "pdf"):
        fig.savefig(stem.with_name(stem.name + f"_comparison.{extension}"), dpi=220, bbox_inches="tight")
    ax_rate.set_ylim(0, 8)
    for extension in ("png", "pdf"):
        fig.savefig(stem.with_name(stem.name + f"_full_scale.{extension}"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved RP comparison table and plots beside {stem}.json")


if __name__ == "__main__":
    main()
