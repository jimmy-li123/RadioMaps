"""Plot the saved, matched Sydney static baseline comparison for slides."""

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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config


def main():
    folder = config.OUTPUTS_DIR / "static" / "evaluations"
    stem = folder / "sydney_15khz_seed1_n1000_static"
    report = json.loads(stem.with_suffix(".json").read_text())
    methods = report["methods"]
    conditions = report["conditions"]
    labels = {
        "RM": "Radio map (RM)",
        "RP_net": "Reduced pilots (RP), net",
        "integration_net": "Integration, net",
        "SVM_net": "SVM selector, net",
        "GBM": "Geometry beamforming (GBM)",
        "CKM": "Channel knowledge map (CKM)",
    }
    colors = {
        "RM": "#4E79A7", "RP_net": "#F28E2B", "integration_net": "#E15759",
        "SVM_net": "#B07AA1", "GBM": "#59A14F", "CKM": "#76B7B2",
    }
    keys = list(labels)
    optimum = float(conditions["optimal_mean_se_bps_hz"])
    values = [float(methods[key]["mean_se_bps_hz"]) for key in keys]
    fig, ax = plt.subplots(figsize=(10, 5.4), constrained_layout=True)
    y = np.arange(len(keys))
    ax.barh(y, values, color=[colors[key] for key in keys], height=0.66)
    ax.axvline(optimum, color="#222222", linestyle="--", linewidth=1.6)
    ax.set_yticks(y, [labels[key] for key in keys])
    ax.invert_yaxis()
    ax.set_xlim(0, optimum * 1.11)
    ax.set_xlabel("Mean spectral efficiency (bps/Hz)")
    ax.set_title("Sydney static baseline comparison · 1,000 training / 5,561 test users")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.text(optimum + 0.09, 2.5, f"Perfect CSI: {optimum:.3f}", rotation=90,
            va="center", ha="left", fontsize=9)
    for position, value in zip(y, values):
        ax.text(value + 0.06, position, f"{value:.3f}", va="center", fontsize=10)
    for extension in ("png", "pdf"):
        fig.savefig(folder / f"static_method_mean_se.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.4), constrained_layout=True)
    x = np.arange(len(keys))
    los = [float(methods[key]["los_percent_optimal"]) for key in keys]
    nlos = [float(methods[key]["nlos_percent_optimal"]) for key in keys]
    ax.bar(x - 0.19, los, 0.38, label="LoS", color="#4E79A7")
    ax.bar(x + 0.19, nlos, 0.38, label="NLoS", color="#F28E2B")
    ax.set_xticks(x, ["RM", "RP net", "Integration net", "SVM net", "GBM", "CKM"], rotation=20, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Mean SE as % of matching perfect-CSI mean")
    ax.set_title("Sydney static baseline · LoS and NLoS users")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    for extension in ("png", "pdf"):
        fig.savefig(folder / f"static_method_los_nlos.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    with (folder / "static_method_summary.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("method", "mean_se_bps_hz", "percent_optimal", "los_percent_optimal", "nlos_percent_optimal"))
        for key in keys:
            item = methods[key]
            writer.writerow((labels[key], item["mean_se_bps_hz"], item["percent_optimal"],
                             item["los_percent_optimal"], item["nlos_percent_optimal"]))
    print(f"Saved two static comparison figures and CSV to {folder}")


if __name__ == "__main__":
    main()
