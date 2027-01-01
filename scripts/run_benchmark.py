"""Single-command CLI runner and summary reporter for the MGAP 3D Radio-Map Benchmark.

Examples:
  arch -arm64 .venv/bin/python scripts/run_benchmark.py --stage summary
  arch -arm64 .venv/bin/python scripts/run_benchmark.py --stage test
  arch -arm64 .venv/bin/python scripts/run_benchmark.py --stage web
  arch -arm64 .venv/bin/python scripts/run_benchmark.py --stage closed_loop
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

STAGE_COMMANDS: dict[str, list[list[str]]] = {
    "static": [[PY, "scripts/experiments/ablate_sf_radio_map.py"]],
    "noisy": [[PY, "scripts/experiments/evaluate_mobility_sf_noisy.py"]],
    "ageing": [[PY, "scripts/experiments/analyse_sf_beam_ageing.py"]],
    "baselines": [[PY, "scripts/experiments/evaluate_sf_baselines.py"]],
    "trigger": [[PY, "scripts/experiments/evaluate_sf_trigger_robustness.py"]],
    "rigour": [[PY, "scripts/experiments/check_sf_rigour_and_physics.py"]],
    "sample_eff": [
        [PY, "scripts/experiments/evaluate_sf_sample_efficiency.py"],
        [PY, "scripts/experiments/train_sf_final_rm.py"],
    ],
    "bus": [[PY, "scripts/experiments/evaluate_sf_bus_blocker.py", "evaluate"]],
    "mmwave": [
        [PY, "scripts/experiments/evaluate_sf_mmwave_28ghz.py", "train_static"],
        [PY, "scripts/experiments/evaluate_sf_mmwave_28ghz.py", "eval_mobility"],
    ],
    "munich": [[PY, "scripts/experiments/evaluate_munich_pipeline.py", "train_eval"]],
    "closed_loop": [[PY, "scripts/experiments/evaluate_sf_closed_loop.py", "evaluate"]],
    "ood_gnss": [[PY, "scripts/experiments/evaluate_sf_ood_and_adaptive_gnss.py"]],
    "web": [[PY, "scripts/export_web_data.py"]],
    "test": [[PY, "-m", "unittest", "discover", "-s", "tests", "-v"]],
}


def print_summary():
    """Print the consolidated headline table directly from saved verified JSON artefacts."""
    print("=" * 84)
    print("  MGAP (Map-Guided Adaptive Pilot Triggering) — Consolidated Benchmark Summary")
    print("=" * 84)

    p_abl = ROOT / "outputs/static/sf_rm_ablation_seed1/summary.json"
    p_28 = ROOT / "outputs/mmwave_28ghz/static/static_results.json"
    p_mun = ROOT / "outputs/munich_3p5ghz/munich_results.json"
    if p_abl.exists() and p_28.exists() and p_mun.exists():
        v35 = json.loads(p_abl.read_text())["variants"]
        r28 = json.loads(p_28.read_text())["results_28ghz"]
        rmn = json.loads(p_mun.read_text())["static_munich"]
        print("\n1. Static Cross-Band & Cross-City Generalisation (% of Optimal Rate):")
        print(f"  {'Regime':<22s} | {'Baseline NLoS':>13s} | {'Fourier NLoS':>12s} | {'Hybrid All (0%p)':>16s} | {'RP 50% All':>10s}")
        print("  " + "-" * 80)
        b_sf = json.loads((ROOT / "outputs/mobility/sf_baselines_seed1/results.json").read_text())["static"]
        print(f"  {'SF 3.5 GHz (FR1)':<22s} | {v35['baseline']['static']['NLoS']['rate_percent']:12.2f}% | {v35['fourier_clean']['static']['NLoS']['rate_percent']:11.2f}% | {b_sf['Hybrid']['overall']['rate_percent']:15.2f}% | {b_sf['RP_net']['overall']['rate_percent']:9.2f}%")
        print(f"  {'SF 28 GHz (FR2)':<22s} | {r28['baseline_noisy']['nlos']:12.2f}% | {r28['fourier_clean']['nlos']:11.2f}% | {r28['hybrid_static']['all']:15.2f}% | {r28['rp_50_net']['all']:9.2f}%")
        print(f"  {'Munich 3.5 GHz (71%N)':<22s} | {rmn['baseline_noisy']['nlos']:12.2f}% | {rmn['fourier_clean']['nlos']:11.2f}% | {rmn['hybrid_static']['all']:15.2f}% | {rmn['rp_50_net']['all']:9.2f}%")

    p_m28 = ROOT / "outputs/mmwave_28ghz/mobility/mobility_and_bus_28ghz.json"
    p_bus35 = ROOT / "outputs/mobility/sf_bus_blocker_seed1/results.json"
    if p_bus35.exists() and p_m28.exists():
        b35 = json.loads(p_bus35.read_text())
        b28 = json.loads(p_m28.read_text())["bus_blocker_28ghz"]
        print("\n2. Dynamic 3D Metal Bus Blocker (60 Frames, 17 Blocked, 4.5 dB Beam-SNR Trigger):")
        print(f"  SF 3.5 GHz: Static GBM {b35['blocked_frames_percent_opt']['bus_gbm_hybrid']:.2f}% -> MGAP {b35['threshold_sweep_db']['4.5dB']['blocked_percent_opt']:.2f}% blocked (full {b35['threshold_sweep_db']['4.5dB']['all_percent_opt']:.2f}%, {100*b35['threshold_sweep_db']['4.5dB']['pilot_fraction']:.1f}% pilots)")
        print(f"  SF 28 GHz : Static GBM {b28['blocked_frames']['bus_gbm_hybrid']:.2f}% -> MGAP {b28['threshold_sweep_db']['4.5dB']['blocked_rp50']:.2f}% blocked (full {b28['threshold_sweep_db']['4.5dB']['all_rp50']:.2f}% > Always-Pilot {b28['all_frames']['bus_rp50_net']:.2f}%, {100*b28['threshold_sweep_db']['4.5dB']['pilot_fraction']:.1f}% pilots)")

    p_cl = ROOT / "outputs/mobility/sf_closed_loop_seed1/results.json"
    if p_cl.exists():
        cl = json.loads(p_cl.read_text())
        m = cl["methods"]
        print(f"\n3. Closed-Loop 30 s City Drives ({cl['n_total_frames']} Frames, Causal 1-Frame Lag + Hysteresis):")
        print(f"  {'Method':<22s} | {'All':>7s} | {'Turns':>7s} | {'Bus Blk':>7s} | {'Outage<1':>8s} | {'p10/p5':>11s} | {'Pilots':>6s}")
        print("  " + "-" * 80)
        for k, lbl in [
            ("always_map_cv", "Always-Map (CV)"),
            ("always_map_pf", "Always-Map (PF Hybrid)"),
            ("mgap_unified_rp50", "Unified MGAP (RP 50%)"),
            ("mgap_unified_rp100", "Unified MGAP (RP 100%)"),
            ("always_pilot_rp50", "Always-Pilot (RP 50%)"),
            ("always_pilot_rp100", "Always-Pilot (RP 100%)"),
        ]:
            r = m[k]
            print(f"  {lbl:<22s} | {r['all_percent_opt']:6.2f}% | {r['turn_percent_opt']:6.2f}% | {r['bus_blocked_percent_opt']:6.2f}% | {r['outage_lt1_usable_pct']:7.2f}% | {r['p10_usable_bps_hz']:4.2f} / {r['p5_usable_bps_hz']:4.2f} | {r['pilot_pct']:5.1f}%")

    p_ood = ROOT / "outputs/static/sf_ood_adaptive_gnss/results.json"
    if p_ood.exists():
        od = json.loads(p_ood.read_text())
        ob = od["ood_failsafe"]["baselines"]
        sw8 = od["ood_failsafe"]["threshold_sweep"]["8m"]
        ag = od["adaptive_gnss"]["adaptive_0p5_2p0hz"]
        print("\n4. Failsafe 3 (Unseen Streets) & Dynamic Adaptive GNSS (0.5 <-> 2.0 Hz):")
        print(f"  Unseen Streets (272) : Fourier {ob['fourier_clean']['all']:.2f}% -> MGAP OOD (8m, RP100) {sw8['mgap_ood_rp100']['all']:.2f}% > Always-RP100 {ob['rp_100_net']['all']:.2f}% ({sw8['mapped_false_trigger_pct']:.2f}% mapped FP)")
        print(f"  Adaptive 0.5<->2.0Hz : All {ag['all_pct']:.2f}% | Turns {ag['turn_pct']:.2f}% | Pilots {ag['pilot_pct']:.1f}% (-91.5%) | Outage {ag['outage_lt1_pct']:.2f}% | GNSS {ag['gnss_fixes_per_30s']:.1f}/30s ({ag['gnss_saved_vs_1hz_pct']:+.1f}% vs 1Hz)")
    print("=" * 84)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["summary", *STAGE_COMMANDS.keys()],
        default="summary",
        help="Benchmark stage to run (default: summary)",
    )
    args = parser.parse_args()
    if args.stage == "summary":
        print_summary()
        return
    for cmd in STAGE_COMMANDS[args.stage]:
        print("Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
