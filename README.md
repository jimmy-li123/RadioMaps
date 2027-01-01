# MGAP: Map-Guided Adaptive Pilot Triggering for Mobility-Aware Urban Beamforming

A 5G/6G MIMO beamforming Taste of Research (2026) codebase and interactive web visualiser investigating when a learned urban Radio Map (RM) with road-constrained tracking can replace bandwidth-expensive pilots for moving vehicles, and when pilots must be triggered. Additionally, this project analyses when and how failsafe pilots can self-heal the Radio Map in a potential real-world deployment.

- **Interactive Web Explorer:** Zero-dependency static HTML/JS dashboard in [`web/`](web/) — mobile-ready with touch pan & pinch-zoom across **8 interactive experiment tabs**, auto-deployed via GitHub Pages ([`https://jimmy-li123.github.io/RadioMaps/`](https://jimmy-li123.github.io/RadioMaps/)).
- **Ray-Tracing Engine:** Coherent 3D electromagnetic simulations via **Sionna RT 2.2.0** (`PathSolver`, specular reflection + diffraction + Lambertian diffuse scattering $S=0.2$) on OpenStreetMap road networks in **San Francisco (North Beach)** and **Munich (Old Town)**, alongside DeepMIMO **Sydney CBD** baselines.

---

## Core Architecture: Unified Self-Healing MGAP

Building on Yang et al. (2025) [[1]](#ref-1), *"Radio Map-Based Beamforming Assisted With Reduced Pilots"*, **MGAP** (*Map-Guided Adaptive Pilot triggering*) combines six components:

1. **Map-Switched 0%-Pilot Hybrid Predictor:**
   - **LoS:** Closed-form 3D Geometry-Based Method (**3D GBM**) steering directly to the predicted vehicle position.
   - **NLoS:** **Fourier Radio Map** (`FourierRadioMapNet`, 6-octave Fourier coordinate encoding trained on clean channels with $1.5\text{–}2.0\text{ m}$ GPS regularisation) capturing rich multipath reflections without pilot overhead.
2. **Road-Constrained OSM Particle Filter + Adaptive GNSS (`0.5 ↔ 2.0 Hz`):** Fuses Gauss–Markov correlated GNSS with $10\text{ Hz}$ wheel-speed odometry on the directed OSM road graph (including a stationary wheel-speed guard at red lights), sleeping GNSS to `0.5 Hz` on straight roads and bursting to `2.0 Hz` when particles split across forks.
3. **Failsafe 1 — Proactive Beam-Divergence Turn Trigger:** At upcoming forks, compares the Hybrid beams predicted on each plausible outgoing branch. When inter-branch beam overlap drops below `0.50` and at least one candidate branch has direct 3D map-LoS (staying on 0%-pilot `Fourier RM` when all branches are NLoS behind buildings, where noisy pilots underperform the map), MGAP proactively requests a fresh position-independent **Reduced Pilot (RP)** slot.
4. **Failsafe 2 — Reactive Beam-SNR Blocker Trigger (Schmitt-Trigger Hysteresis):** Monitors serving beam SNR against a causal rolling 5-frame temporal median (or cell-level EWMA baseline $S_{\text{cell}}$ in self-healing mode). A $> 4.5\text{ dB}$ drop latches pilots ON (minimum 2-frame hold) to recover surviving reflections around unmapped dynamic obstacles (e.g. a 3D metal bus), then releases back to 0%-pilot Hybrid using a free direct-LoS probe once LoS recovers within $< 2.0\text{ dB}$.
5. **Failsafe 3 — Unseen-Road Out-of-Distribution (OOD) Guard:** Checks nearest surveyed road distance; unmapped LoS roads stay on 0%-pilot `3D GBM` (`93.5%`), while unmapped NLoS roads ($d_{\text{train}} > 8\text{ m}$) safely fall back to pure `RP 100%` (`0.33%` false triggers on mapped streets).
6. **Two-Timescale Self-Healing Online Radio Map:** Recycles the exact `RP 100%` snapshots already triggered by Failsafes 2 & 3 into a sparse $2\text{ m}\times 2\text{ m}$ **3×3 Gaussian EWMA covariance grid** (`R_cell`, `W_cell`, adaptive `S_cell`), serving repaired beams same-day at `0%` pilots once graduated ($W_{\text{eff}} \ge 3$) and consolidating nightly (3 AM) back into `Fourier RM` via phase-invariant covariance loss (`CovSELoss`) gated by `15%` held-out real validation cars — plus a rare **Staleness Probe** (`> +4.5 dB` fast-reset) to recover once permanent blockages clear.

---

## Key Benchmark Results

Unless otherwise stated, results are evaluated on a $1 \times 32$ half-wavelength ULA ($N_c = 12$ subcarriers, $15\text{ dB}$ linear-mean reference SNR, net of $4.76\%$ / $9.52\%$ pilot overhead for $\eta = 50\%$ / $100\%$ per 3GPP TS 38.211 [[6]](#ref-6)):

### 1. Static Cross-Band & Cross-City Generalisation *(Web Explorer Tab 1)*

| Scenario | LoS / NLoS Split | Baseline NLoS | Fourier RM NLoS | **Hybrid (0% Pilot) All** | Always-Pilot `RP 50%` (net) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **San Francisco 3.5 GHz (FR1, 15 kHz)** | 44% / 56% | 45.47% | **65.68%** | **87.90%** | 75.93% |
| **San Francisco 28 GHz (FR2, 120 kHz)**\* | 44% / 56% | 51.29% | **66.18%** | **87.18%** | 74.61% |
| **Munich Old Town 3.5 GHz (FR1, 15 kHz)** | 30% / 70% | 50.61% | **73.19%** | **87.39%** | 79.24% |

*\*At 28 GHz / 120 kHz FR2, staggered pilot subcarriers span $1.08\text{ MHz}$ ($> 180^\circ$ propagation-delay phase skew at $150\text{ m}$), crashing staggered `RP 50%` by $-14.3\text{ pp}$ (`60.3%`); switching to same-subcarrier CDM pilots (5G NR DMRS) restores `RP 50%` to `74.61%`.*

### 2. Mobility Turns & Dynamic 3D Metal Bus Blocker *(Web Explorer Tabs 2–6)*

- **Curved-road turn triggering (Munich `3.5 GHz`, 71% NLoS, *Tab 5*):** Following the primary curved OSM continuation lifts 0%-pilot `Always-Map` by `+11–17 pp`, and `MGAP (OSM Road + RP 100%)` beats Always-Pilot `RP 50%` across **all 6/6** Munich speed/GPS regimes (`87.89%` at `2 m / 15 m`; `84.69%` at `2 m / 30 m`) with **71–88% fewer pilots**.
- **Dynamic 3D Metal Bus Blocker (San Francisco `3.5 & 28 GHz`, 60 frames, 17 blocked, $4.5\text{ dB}$ Beam-SNR trigger, *Tab 6*):**

| Band (San Francisco) | Mean / Max Beam-SNR Drop | Static `Hybrid` (Blocked) | **MGAP Trigger (Blocked / Full)** | Always-Pilot `RP 50%` (Full) | MGAP Pilots |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SF 3.5 GHz** | $7.19 / 14.70\text{ dB}$ | 60.07% | **85.20% / 87.56%** | 88.11% | **28.3%** |
| **SF 28 GHz** | $9.08 / 15.28\text{ dB}$ | 63.02% | **86.20% / 88.06%** | 87.88% | **28.3%** |

### 3. Closed-Loop 30 s City Drives — San Francisco `3.5 GHz` *(Web Explorer Tab 7)*

3 continuous 30 s San Francisco drives × 3 GNSS seeds (`2,700` frames at `10 Hz`), evaluating Unified MGAP with Adaptive `0.5 ↔ 2.0 Hz` GNSS:

| Method | All Frames | Turns | **Bus Blocked** | Outage (`<1 bps/Hz`) | `p10` / `p5` Tail (`bps/Hz`) | Pilot Usage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Always-Map (CV, 1 Hz)` | 82.28% | 79.28% | 59.60% | 4.42% | 2.24 / 1.15 | 0.0% |
| `Always-Map (PF Hybrid)` | 89.39% | 88.75% | 60.54% | 4.15% | 2.42 / 1.23 | 0.0% |
| **`Unified MGAP (RP 50%)`** | **89.67%** | **88.96%** | **87.18%** | 4.15% | **2.47** / 1.23 | **9.4%** |
| **`Unified MGAP (RP 100%)`** | **90.03%** | **89.64%** | **86.41%** | **3.97%** | **2.47 / 1.38** | **9.4%** *(−14.4% GNSS)* |
| `Always-Pilot (RP 50% net)` | 80.41% | 79.11% | 87.90% | 8.62% | 1.67 / 0.50 | 100.0% |
| `Always-Pilot (RP 100% net)` | 84.34% | 84.84% | 87.19% | 7.11% | 2.26 / 0.71 | 100.0% |

Unified MGAP (`Adaptive 0.5 ↔ 2.0 Hz GNSS + RP 100%`) finishes **#1 on every metric simultaneously** — **`90.03%`** overall (`+5.7 pp` over `RP 100%`, `+9.6 pp` over `RP 50%`), **`3.97%`** outage (**`−54%`** vs `RP 50%`), **`2.47 / 1.38 bps/Hz`** `p10/p5` tail (**2.8×** `RP 50%`'s worst-5% tail), **`90.6%` pilot-free frames**, and **`14.4%` fewer uplink GNSS fixes** than fixed `1 Hz`.

### 4. `28 GHz` Massive 2D UPA Hardware Scaling — San Francisco FR2 *(Web Explorer Tab 1)*

Scaling from a $1 \times 32$ ULA to realistic rooftop 2D Uniform Planar Arrays (`4×8`, `8×8`, `8×16`; `32 → 64 → 128` elements, $\sigma_{\text{GPS}} = 2\text{ m}$) shows that `1×32` closed-loop gains are a conservative lower bound as pilot overhead scales with array size:

| 2D UPA Panel ($N_t$) | Oracle (`bps/Hz`) | **0%-Pilot Hybrid MGAP (`2 m` GPS)** | Always-Pilot `RP 50%` (net) | Always-Pilot `RP 100%` (net)\* | MGAP Lead vs `RP 50%` / `RP 100%` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`4×8` (`32` ant)** | 6.15 | **91.38%** (`5.62 bps/Hz`) | 84.37% (`5.19 bps/Hz`, `4.8%` ovh) | 82.05% (`5.04 bps/Hz`, `9.5%` ovh) | **`+7.0 pp` / `+9.3 pp`** |
| **`8×8` (`64` ant)** | 6.98 | **91.12%** (`6.36 bps/Hz`) | 80.52% (`5.62 bps/Hz`, `9.5%` ovh) | 73.63% (`5.14 bps/Hz`, `19.1%` ovh) | **`+10.6 pp` / `+17.5 pp`** |
| **`8×16` (`128` ant)** | 7.87 | **88.52%** (`6.96 bps/Hz`) | 71.13% (`5.60 bps/Hz`, `19.1%` ovh) | 55.79% (`4.39 bps/Hz`, `38.1%` ovh) | **`+17.4 pp` / `+32.7 pp`** (**`+58.7%` bit-rate**) |

*\*Pilot baselines model full-digital orthogonal CSI-RS scaling linearly at $0.5\text{ RE/port/RB}$. Practical 5G NR FR2 panels cap CSI-RS at 32 ports (3GPP TS 38.211 [[6]](#ref-6)) and use hybrid analogue phase-shifter beam sweeping, whose training slot overhead grows similarly with array size.*

### 5. Unseen Streets & Two-Timescale Self-Healing Online RM — San Francisco `3.5 GHz` *(Web Explorer Tab 8)*

Strictly causal evaluation under $\sigma_{\text{GPS}} = 2\text{ m}$ (every car scored against noiseless ground-truth CSI *before* its noisy pilot updates the `3×3` EWMA grid):

- **Permanent Scaffolding & Post-Clear Recovery — Failsafe 2 (`39` mapped canyon spots: `25` LoS + `14` NLoS, `10 / 30 / 30` passes):**

| System | Normal (`P1–10`) | **Healed Scaffolding (`P21–40`)** | Scaff Pilots (`Total` / `FS2`) | **Post-Clear (`P56–70`)** | Post-Clear Pilots |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Full (EWMA + S_cell + Probe + Fast-Reset)`** | 91.4% | **84.4%** (`+12.6 pp` vs Static) | **12.6% / 5.9%** (`−93.4%` FS2) | **90.0%** (`+19.8 pp` vs No-Probe) | **4.6%** |
| `No S_cell (Fixed SNR Baseline)` | 91.4% | 80.3% | 64.7% / 60.5% | 91.5% | 5.6% |
| `No EWMA (Equal-Weight Avg)` | 91.4% | 79.2% | 75.3% / 71.9% | 92.9% | 8.2% |
| `No Staleness Probe (p = 0)` | 91.5% | 83.8% | 3.8% / 3.8% | **70.2%** *(trapped)* | 1.0% |
| `Static Map (Failsafe 2 Only)` | 90.3% | **71.8%** | 89.6% / 89.6% | 89.8% | 4.6% |

- **Static Failsafe 3 OOD Guard — Tab 1 (`Vallejo & Powell St`, $n = 272$):** Lifts pure `Fourier RM` (`36.56%`) to **`58.49%`**, beating leak-free Always-Pilot `RP 100%` (`57.32%`) and `RP 50%` (`49.46%`) with only `0.33%` false triggers on mapped roads.
- **Unseen Street Bootstrapping — Failsafe 3 (`Vallejo & Powell St`, `91%` NLoS, 218 traffic / 54 held-out exam spots):**
  - Online `3×3` EWMA buffer (`raw_pilot_cov`, $W_{\min} = 3$) climbs **`58.8% → 64.6%`** (vs Always-Pilot `RP 100%` `57.5%`, NLoS `46.1%`).
  - Consolidated standalone **`0%`-pilot `Fourier RM`** on the **20% held-out exam** heals **`39.65% → 63.02%`** (unseen NLoS **`20.55% → 51.97%`**, **`+31.4 pp`**, beating Always-`RP 100%` by Pass 5) with **`−0.03 pp` forgetting** on 200 old mapped SF streets (`89.15% → 89.12%`), passing all 4 nightly `15%` real-car validation gates.

---

## Quick Start

### 1. Launch the Interactive Web Explorer (No Build Step)

```bash
python3 -m http.server 8000 --directory web
```
Then open `http://localhost:8000` in any browser. Explore **8 interactive tabs** covering Static RM (with `28 GHz` 2D UPA `4×8 / 8×8 / 8×16` array toggles), Correlated GNSS, Baselines vs Pilots, MGAP Turn Trigger, 3D Metal Bus Blocker, 30 s Closed-Loop Drives, and **Tab 8: Self-Healing Online RM** (live `2 m` EWMA cells, `3×3` Gaussian stencil, interactive Car Drive replay, and Scaffolding ablations). `⌘/Ctrl-click` or tap `↗` on `San Francisco` / `Munich` to open the real site in Google Maps.

### 2. Inspect Consolidated Benchmarks & Run Automated Tests

```bash
# Print the consolidated cross-band / cross-city / closed-loop summary
python scripts/run_benchmark.py --stage summary

# Run all 89 automated unit & black-box specification tests
python -m unittest discover -s tests -v
```

### 3. Re-run Individual Pipeline Stages

```bash
# Examples (see `python scripts/run_benchmark.py --help` for benchmark stages)
python scripts/run_benchmark.py --stage static                    # SF 3.5 GHz static RM ablation
python scripts/run_benchmark.py --stage trigger                   # SF LOREN + MGAP Turn Trigger
python scripts/run_benchmark.py --stage bus                       # SF 3D Metal Bus Blocker (evaluate)
python scripts/run_benchmark.py --stage mmwave                    # SF 28 GHz mmWave (train + evaluate)
python scripts/run_benchmark.py --stage munich                    # Munich 3.5 GHz (train + evaluate)
python scripts/run_benchmark.py --stage closed_loop               # 30 s Unified MGAP Closed-Loop
python scripts/run_benchmark.py --stage ood_gnss                  # Failsafe 3 (OOD) & Adaptive GNSS
python scripts/experiments/evaluate_sf_upa_scaling_28ghz.py       # 28 GHz 2D UPA scaling (4x8..8x16)
python scripts/experiments/evaluate_sf_self_healing.py            # Two-Timescale Self-Healing Online RM
python scripts/run_benchmark.py --stage web                       # Re-export web/data/ JSON bundle
```

---

## Repository Structure

```text
radio_maps_tor/
├── README.md                       # Project overview, benchmark tables, and CLI guide
├── config.py                       # Central MIMO, carrier, and path configuration
├── requirements.txt                # Python dependencies (PyTorch, NumPy, SciPy, scikit-learn, Pydantic)
├── models/                         # PyTorch architectures & algorithmic baselines
│   ├── radio_map.py                # RadioMapNet, WiderRadioMapNet, and FourierRadioMapNet
│   ├── reduced_pilot.py            # ReducedPilotNet ResNet (sparse pilot CSI -> beam)
│   ├── integrate.py                # RM + RP integration fusion CNN
│   ├── svm_selector.py             # Dynamic SVM selector
│   └── baseline/                   # Closed-form GBM and phase-safe CKM baselines
├── utils/                          # Core physics, tracking, and evaluation utilities
│   ├── metrics.py                  # Spectral efficiency (SE), normalisation, fading, SELoss
│   ├── tracking.py                 # Correlated Gauss-Markov GNSS, OSM route projection & advancement
│   └── sf_explorer_data.py         # Explorer bundle contract
├── scripts/
│   ├── run_benchmark.py            # Single-command benchmark runner & summary printer
│   ├── export_web_data.py          # Exports compact JSON + PNG bundle into web/data/
│   ├── experiments/                # Active SF (3.5/28 GHz, UPA, Self-Healing) & Munich MGAP pipelines
│   ├── checks/                     # Sionna scene, OSM alignment, LoS & coverage utilities
│   └── sydney/                     # Legacy DeepMIMO Sydney CBD static & mobility baselines
├── tests/                          # 89 automated unit & black-box specification tests
│   ├── test_core_invariants.py
│   ├── test_core_metrics_and_models_spec.py
│   ├── test_road_pf_ood_gnss_spec.py
│   ├── test_self_healing_spec.py
│   ├── test_terrain_los_spec.py
│   └── test_upa_28ghz_spec.py
└── web/                            # Self-contained static HTML/JS interactive MGAP explorer (8 tabs)
    ├── index.html
    ├── style.css
    ├── app.js
    └── data/                       # Pre-exported lightweight JSON/PNG data (~4.0 MB incl. self_healing.json)
```

---

## Setup (Local Development)

```bash
git clone https://github.com/jimmy-li123/RadioMaps.git MGAP_explorer
cd MGAP_explorer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> [NOTE]
> Heavy raw ray-tracing outputs (`outputs/`), DeepMIMO datasets (`data/sydney/`), and local notes (`docs/`, `research_notes/`) are gitignored. Pre-exported visualiser data (`web/data/`) is tracked so the interactive web explorer works immediately after cloning.

---

## Acknowledgements

Developed as part of the **UNSW Sydney Year 3 Taste of Research** program, **School of Electrical Engineering and Telecommunications (EET)**, under the supervision of **Prof. Wei Zhang** and co-supervision of **Bin Yang**.

---

## References

1. <a id="ref-1"></a>B. Yang, W. Wang, and W. Zhang, *"Radio Map-Based Beamforming Assisted With Reduced Pilots,"* *IEEE Transactions on Wireless Communications*, vol. 24, no. 10, pp. 8878–8891, Oct. 2025. ([IEEE Xplore](https://ieeexplore.ieee.org/search/searchresult.jsp?newsearch=true&queryText=Radio+Map-Based+Beamforming+Assisted+With+Reduced+Pilots+Bin+Yang))
2. <a id="ref-2"></a>Y. Zeng and X. Xu, *"Toward Environment-Aware 6G Communications via Channel Knowledge Map,"* *IEEE Wireless Communications*, vol. 28, no. 3, pp. 84–91, June 2021. ([arXiv:2007.09332](https://arxiv.org/abs/2007.09332))
3. <a id="ref-3"></a>R. Du, Z. Wei, Z. Yang, L. Yang, Y. Zeng, D. W. K. Ng, and J. Yuan, *"Channel Knowledge Map-Assisted Dual-Domain Tracking and Predictive Beamforming for High-Mobility Wireless Networks,"* June 2025. ([arXiv:2506.22796](https://arxiv.org/abs/2506.22796))
4. <a id="ref-4"></a>W. Chen, J. Chen, and S. Cui, *"Self-Localizing MIMO Beam Mapping with Continuously Evolving Channel Memory,"* Nov. 2025. ([arXiv:2511.17007](https://arxiv.org/abs/2511.17007))
5. <a id="ref-5"></a>F. Jaensch, G. Caire, and B. Demir, *"Beam Index Map Prediction in Unseen Environments from Geospatial Data,"* *IEEE Wireless Communications Letters*, 2025. ([arXiv:2510.17738](https://arxiv.org/abs/2510.17738))
6. <a id="ref-6"></a>3GPP TS 38.211, *"NR; Physical Channels and Modulation,"* Release 17/18. ([3GPP Portal](https://portal.3gpp.org/desktopmodules/Specifications/SpecificationDetails.aspx?specificationId=3213))
