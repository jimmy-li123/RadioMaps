"""Road-constrained vehicle trajectories in Sionna San Francisco.

Builds a directed street graph from the OSM ways (aligned to the scene by
sf_osm_roads.py): drivable surface ways only, ways joined where they share a
coordinate, one-way tags respected. Each vehicle starts at a random point on a
random drivable edge inside the --radius-m ring around the BS, drives at the
way's OSM speed limit (`maxspeed`, default 25 mph = SF's default), and at every
intersection takes a random allowed turn (no U-turns unless at a dead end). It
stops when it leaves the ring or after --max-duration-s.

Simplifications: point vehicle on the way centreline (no lanes), constant
speed per way with instant speed and heading changes at intersections, no
traffic. Positions are stored every --dt-s with their arc length, so the same
paths can be re-timed at any speed later (the speed sweep).

Each sample is tagged with ground-following height (UE 1.5 m above ground),
terrain-aware geometric LoS to the BS, distance to the BS, heading, speed limit
and whether a turn (heading change > --turn-deg) happens within ±1 s.
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.checks.compare_sionna_scenes import BUILDING_MIN_M, rasterise_by_mesh, scene_xml
from scripts.checks.los_ring_maps import los_with_terrain
from scripts.checks.munich_overlay import UE_HEIGHT_M, to_index
from scripts.checks.overlay_munich_osm_roads import gps_to_east_north, line_coordinates

SCENE_DIR = ROOT / "outputs/sionna/scene"
OUT_DIR = ROOT / "outputs/sionna/routes"
DRIVABLE = {"primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link",
            "residential", "unclassified", "service"}
DEFAULT_MPH = 25.0
MPH = 0.44704


def speed_limit_ms(tag):
    match = re.match(r"\s*(\d+(?:\.\d+)?)\s*(mph)?", tag or "")
    if not match:
        return DEFAULT_MPH * MPH
    value = float(match.group(1))
    return value * MPH if match.group(2) else value / 3.6


def is_drivable(props):
    return (props.get("highway") in DRIVABLE and not props.get("tunnel") and props.get("indoor") != "yes"
            and props.get("layer") in (None, "0") and props.get("access") not in ("no", "private"))


def build_graph(roads_path, transform_path):
    """Directed graph: node -> list of (next node, way index); node positions in scene metres."""
    fit = json.loads(transform_path.read_text())
    origin_gps = tuple(fit["origin_lat_lon"])
    rotation = np.asarray(fit["rotation_east_north_to_scene"])
    translation = np.asarray(fit["translation_scene_m"])
    node_id, node_xy, ways = {}, [], []
    out_edges = defaultdict(list)
    for feature in json.loads(roads_path.read_text())["features"]:
        props = feature.get("properties", {})
        if not is_drivable(props):
            continue
        for coords in line_coordinates(feature.get("geometry") or {}):
            lon_lat = np.asarray(coords, dtype=float)[:, :2]
            if len(lon_lat) < 2:
                continue
            xy = gps_to_east_north(lon_lat, origin_gps) @ rotation + translation
            ids = []
            for key, point in zip(map(tuple, np.round(lon_lat, 7)), xy):
                if key not in node_id:
                    node_id[key] = len(node_xy)
                    node_xy.append(point)
                ids.append(node_id[key])
            way = len(ways)
            ways.append({"id": props.get("@id"), "name": props.get("name"), "highway": props.get("highway"),
                         "speed_ms": speed_limit_ms(props.get("maxspeed")), "maxspeed_tag": props.get("maxspeed")})
            oneway = props.get("oneway")
            for a, b in zip(ids[:-1], ids[1:]):
                if a == b:
                    continue
                if oneway != "-1":
                    out_edges[a].append((b, way))
                if oneway not in ("yes", "true", "1", "-1"):
                    out_edges[b].append((a, way))
                elif oneway == "-1":
                    out_edges[b].append((a, way))
    return np.asarray(node_xy), out_edges, ways


def drive(rng, start_edge, node_xy, out_edges, ways, bs_xy, radius, max_duration, dt, return_segments=False):
    """Random drive from a random point on start_edge; returns per-sample arrays."""
    a, b, way = start_edge
    xy, t, s, speed, heading, way_of = [], [], [], [], [], []
    segments = []

    def result():
        samples = (xy, t, s, speed, heading, way_of)
        return (*samples, segments) if return_segments else samples
    seg_start = node_xy[a] + rng.uniform(0, 1) * (node_xy[b] - node_xy[a])
    clock, arc, next_sample = 0.0, 0.0, 0.0
    prev = a
    while clock <= max_duration:
        seg = node_xy[b] - seg_start
        length = float(np.linalg.norm(seg))
        v = ways[way]["speed_ms"]
        direction = seg / length if length > 0 else np.zeros(2)
        seg_time = length / v
        segments.append((clock, clock + seg_time, seg_start.copy(), node_xy[b].copy(), way))
        while next_sample <= clock + seg_time and next_sample <= max_duration:
            p = seg_start + direction * v * (next_sample - clock)
            if np.linalg.norm(p - bs_xy) > radius:
                return result()
            xy.append(p)
            t.append(next_sample)
            s.append(arc + v * (next_sample - clock))
            speed.append(v)
            heading.append(np.degrees(np.arctan2(direction[1], direction[0])))
            way_of.append(way)
            next_sample += dt
        clock += seg_time
        arc += length
        options = [(n, w) for n, w in out_edges[b] if n != prev]
        if not options:
            options = out_edges[b]          # dead end: U-turn
        if not options:
            break
        prev, seg_start = b, node_xy[b]
        b, way = options[rng.integers(len(options))]
    return result()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bs", type=float, nargs=3, default=[322.0, -257.0, 25.0], metavar=("X", "Y", "H"))
    parser.add_argument("--radius-m", type=float, default=200.0)
    parser.add_argument("--n-trajectories", type=int, default=300)
    parser.add_argument("--max-duration-s", type=float, default=60.0)
    parser.add_argument("--min-length-m", type=float, default=50.0, help="Discard shorter drives (redrawn)")
    parser.add_argument("--dt-s", type=float, default=0.1)
    parser.add_argument("--turn-deg", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    node_xy, out_edges, ways = build_graph(SCENE_DIR / "sf_osm_roads.geojson", SCENE_DIR / "sf_osm_roads_overlay.json")
    heights, origin, ground = rasterise_by_mesh(scene_xml("san_francisco"), return_ground=True)
    cx, cy = to_index(np.asarray(args.bs[:2]), origin)
    bs = np.r_[args.bs[:2], ground[cy, cx] + args.bs[2]]
    edges = [(a, b, w) for a, outs in out_edges.items() for b, w in outs
             if np.linalg.norm((node_xy[a] + node_xy[b]) / 2 - bs[:2]) <= args.radius_m]
    lengths = np.array([np.linalg.norm(node_xy[b] - node_xy[a]) for a, b, _ in edges])
    print(f"graph: {len(node_xy)} nodes, {sum(map(len, out_edges.values()))} directed edges, "
          f"{len(edges)} inside {args.radius_m:g} m ({lengths.sum() / 1000:.1f} km of lanes)")

    columns = defaultdict(list)
    kept, tries = 0, 0
    while kept < args.n_trajectories and tries < 20 * args.n_trajectories:
        tries += 1
        start = edges[rng.choice(len(edges), p=lengths / lengths.sum())]    # uniform over road length
        xy, t, s, speed, heading, way_of = drive(rng, start, node_xy, out_edges, ways, bs[:2], args.radius_m,
                                                 args.max_duration_s, args.dt_s)
        if len(s) < 2 or s[-1] - s[0] < args.min_length_m:
            continue
        for name, values in (("xy", xy), ("t", t), ("s", np.asarray(s) - s[0]), ("speed", speed),
                             ("heading", heading), ("way", way_of)):
            columns[name].extend(values)
        columns["traj"].extend([kept] * len(t))
        kept += 1
    data = {k: np.asarray(v) for k, v in columns.items()}
    xy = data["xy"]
    ix, iy = to_index(xy, origin).T
    data["z"] = ground[iy, ix] + UE_HEIGHT_M
    data["los"] = los_with_terrain(bs, xy, ground + heights, ground, origin)
    data["dist_bs"] = np.linalg.norm(np.c_[xy, data["z"]] - bs, axis=1)
    data["on_building"] = heights[iy, ix] > BUILDING_MIN_M

    # Turn flag: heading change > turn_deg within ±1 s on the same trajectory.
    turn = np.zeros(len(xy), bool)
    window = int(round(1.0 / args.dt_s))
    for k in range(kept):
        idx = np.flatnonzero(data["traj"] == k)
        h = data["heading"][idx]
        change = np.abs((np.diff(h) + 180) % 360 - 180) > args.turn_deg
        for j in np.flatnonzero(change):
            turn[idx[max(j - window, 0):j + window + 2]] = True
    data["near_turn"] = turn

    # LoS<->NLoS switches and per-trajectory stats.
    switches, durations, lengths_m = [], [], []
    for k in range(kept):
        idx = np.flatnonzero(data["traj"] == k)
        switches.append(int(np.sum(data["los"][idx][1:] != data["los"][idx][:-1])))
        durations.append(float(data["t"][idx][-1]))
        lengths_m.append(float(data["s"][idx][-1]))
    switches, durations, lengths_m = map(np.asarray, (switches, durations, lengths_m))
    speeds = data["speed"]
    summary = {
        "bs_xyz_m": bs.round(2).tolist(), "radius_m": args.radius_m, "n_trajectories": kept, "seed": args.seed,
        "dt_s": args.dt_s, "n_samples": int(len(xy)), "max_duration_s": args.max_duration_s,
        "graph": {"nodes": int(len(node_xy)), "edges_in_ring": len(edges), "lane_km_in_ring": float(lengths.sum() / 1000)},
        "speed_ms": {"values": {f"{v:.2f}": float(np.mean(speeds == v)) for v in np.unique(speeds)},
                     "mean": float(speeds.mean())},
        "los_share": float(data["los"].mean()), "near_turn_share": float(turn.mean()),
        "on_building_share": float(data["on_building"].mean()),
        "per_trajectory": {"duration_s_median": float(np.median(durations)), "length_m_median": float(np.median(lengths_m)),
                           "los_nlos_switches_median": float(np.median(switches)),
                           "share_with_switch": float(np.mean(switches > 0)),
                           "share_all_los": float(np.mean([data["los"][data["traj"] == k].all() for k in range(kept)])),
                           "share_all_nlos": float(np.mean([(~data["los"][data["traj"] == k]).all() for k in range(kept)]))},
        "simplifications": "centreline point vehicle, constant speed per way at the OSM limit (25 mph default), "
                           "instant turns, random turn choice, no traffic",
    }
    print(json.dumps({k: summary[k] for k in ("n_trajectories", "n_samples", "los_share", "near_turn_share",
                                              "on_building_share", "per_trajectory")}, indent=1))
    print("speed limits (m/s: share of samples):", {k: round(v, 3) for k, v in summary["speed_ms"]["values"].items()})

    # Figure: all trajectories on the map (LoS/NLoS), a few highlighted, and the speed / switch histograms.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / f"sf_road_trajectories_r{args.radius_m:g}_n{kept}_seed{args.seed}"
    building = heights > BUILDING_MIN_M
    extent = (origin[0], origin[0] + heights.shape[1], origin[1], origin[1] + heights.shape[0])
    fig = plt.figure(figsize=(18, 8.5), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, width_ratios=[1.2, 1.2, 0.8])
    for col, (title, show) in enumerate((("all trajectories (points every 0.5 s)", None), ("6 example drives", 6))):
        ax = fig.add_subplot(grid[:, col])
        ax.imshow(np.where(building, 1.0, np.nan), extent=extent, origin="lower", cmap="Greys", vmin=0, vmax=2.5,
                  interpolation="nearest")
        if show is None:
            pick = np.arange(len(xy))[::5]
            ax.scatter(*xy[pick][~data["los"][pick]].T, s=2, c="#ff7f0e", lw=0, label="NLoS")
            ax.scatter(*xy[pick][data["los"][pick]].T, s=2, c="#1f77b4", lw=0, label="LoS")
        else:
            examples = rng.choice(kept, size=min(show, kept), replace=False)
            for k in examples:
                idx = np.flatnonzero(data["traj"] == k)
                ax.scatter(*xy[idx].T, s=3, c=np.where(data["los"][idx], "#1f77b4", "#ff7f0e"), lw=0)
                ax.annotate(f"{k}", xy[idx[0]], fontsize=8, color="black", weight="bold")
                ax.plot(*xy[idx[-1]], marker="x", color="black", ms=6)
        ax.scatter(*bs[:2], marker="^", s=160, c="red", edgecolors="black", zorder=5)
        ax.add_patch(plt.Circle(bs[:2], args.radius_m, fill=False, ls="--", lw=1, color="black"))
        ax.set_xlim(bs[0] - args.radius_m - 30, bs[0] + args.radius_m + 30)
        ax.set_ylim(bs[1] - args.radius_m - 30, bs[1] + args.radius_m + 30)
        ax.set_aspect("equal")
        ax.set_title(title + ("  (number = start, x = end; blue LoS, orange NLoS)" if show else ""), fontsize=10)
        if show is None:
            ax.legend(loc="lower left", markerscale=4, fontsize=8)
    hx = fig.add_subplot(grid[0, 2])
    values, counts = np.unique(np.round(speeds, 1), return_counts=True)
    hx.bar(values, counts / counts.sum(), width=0.6)
    hx.set_xlabel("speed limit (m/s)")
    hx.set_ylabel("share of samples")
    sx = fig.add_subplot(grid[1, 2])
    sx.hist(switches, bins=np.arange(-0.5, switches.max() + 1.5, 1))
    sx.set_xlabel("LoS↔NLoS switches per trajectory")
    sx.set_ylabel("trajectories")
    fig.suptitle(f"SF road-constrained vehicles: {kept} drives, ≤ {args.max_duration_s:g} s, inside {args.radius_m:g} m of the BS "
                 f"({summary['los_share']:.0%} of samples LoS)")
    fig.savefig(f"{stem}.png", dpi=120)
    plt.close(fig)
    Path(f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(f"{stem}.npz", **data, ways_speed_ms=np.array([w["speed_ms"] for w in ways]),
                        ways_name=np.array([w["name"] or "" for w in ways]), bs_xyz=bs)
    print(f"Saved {stem}.png, .json and .npz")


if __name__ == "__main__":
    main()
