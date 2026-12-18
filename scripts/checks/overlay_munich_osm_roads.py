"""Overlay an exported OSM road GeoJSON on the Sionna Munich coordinate map.

First run plot_munich_topdown.py. Export roads as GeoJSON from Overpass Turbo,
then pass a JSON file of matching GPS and Sionna-local landmarks. One landmark
gives an approximate, unrotated preview; two or more fit rotation/translation.
--refine then searches rotation/shift so that surface streets (no tunnels,
indoor or underground ways, no footways/steps) sit on the mesh's open ground,
and reports each landmark's error under that fit as an independent check.
"""

import argparse
import json
from pathlib import Path

import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
SCENE_OUTPUT = ROOT / "outputs/sionna/scene"
EARTH_RADIUS_M = 6_378_137.0
# Ways a vehicle or pedestrian can travel outdoors; used for --refine and drawn bold.
STREET_TYPES = {"primary", "secondary", "secondary_link", "tertiary", "unclassified",
                "residential", "living_street", "pedestrian", "service"}


def is_surface_street(properties):
    return (properties.get("highway") in STREET_TYPES and not properties.get("tunnel")
            and properties.get("indoor") != "yes" and properties.get("layer") in (None, "0"))


def resample(points, step_m=2.0):
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    targets = np.arange(0, distance[-1] + 1e-9, step_m)
    return np.stack([np.interp(targets, distance, points[:, k]) for k in range(2)], axis=1)


def refine_transform(street_en, rotation, translation):
    """Grid-search rotation and shift so street samples avoid the mesh's buildings."""
    root = str(ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from scipy.ndimage import distance_transform_edt
    from scripts.checks.munich_overlay import GROUND_MAX_M, munich_xml, rasterise

    heights, ground, origin = rasterise(munich_xml())
    building = heights > GROUND_MAX_M
    depth = np.minimum(distance_transform_edt(building), 10)      # metres inside a building
    open_ground = ground & ~building
    centre = street_en.mean(axis=0)
    base_angle = np.arctan2(rotation[0, 1], rotation[0, 0])
    anchor = centre @ rotation + translation

    def apply(angle, shift):
        c, s = np.cos(angle), np.sin(angle)
        r = np.array([[c, s], [-s, c]])
        return r, anchor + shift - centre @ r

    def cost(angle, shift):
        r, t = apply(angle, shift)
        ix, iy = np.floor((street_en @ r + t - origin)).astype(int).T
        inside = (ix >= 0) & (iy >= 0) & (ix < depth.shape[1]) & (iy < depth.shape[0])
        return depth[iy[inside], ix[inside]].mean(), open_ground[iy[inside], ix[inside]].mean()

    best = (np.inf, 0.0, base_angle, np.zeros(2))
    for angle_step, shift_step, half in ((1.0, 4.0, (12, 40)), (0.25, 1.0, (1, 4))):
        angle0, shift0 = best[2], best[3]
        for angle in angle0 + np.radians(np.arange(-half[0], half[0] + 1e-9, angle_step)):
            for dx in np.arange(-half[1], half[1] + 1e-9, shift_step):
                for dy in np.arange(-half[1], half[1] + 1e-9, shift_step):
                    shift = shift0 + [dx, dy]
                    mean_depth, on_open = cost(angle, shift)
                    if mean_depth < best[0]:
                        best = (mean_depth, on_open, angle, shift)
    r, t = apply(best[2], best[3])
    return r, t, {"mean_depth_into_buildings_m": float(best[0]), "street_samples_on_open_ground": float(best[1]),
                  "landmark_fit_score": dict(zip(("mean_depth_into_buildings_m", "street_samples_on_open_ground"),
                                                 map(float, cost(base_angle, np.zeros(2))))),
                  "rotation_deg": float(np.degrees(best[2])), "shift_from_landmark_fit_m": best[3].tolist()}


def gps_to_east_north(lon_lat, origin_lat_lon):
    """Local tangent-plane approximation suitable for this ~1.5 km scene."""
    points = np.asarray(lon_lat, dtype=float)
    latitude, longitude = origin_lat_lon
    east = np.deg2rad(points[..., 0] - longitude) * EARTH_RADIUS_M * np.cos(np.deg2rad(latitude))
    north = np.deg2rad(points[..., 1] - latitude) * EARTH_RADIUS_M
    return np.stack((east, north), axis=-1)


def fit_transform(landmarks):
    if not landmarks:
        raise ValueError("Provide at least one matching GPS/local landmark")
    first = landmarks[0]
    origin = (float(first["lat"]), float(first["lon"]))
    gps = gps_to_east_north([[point["lon"], point["lat"]] for point in landmarks], origin)
    scene = np.asarray([[point["x"], point["y"]] for point in landmarks], dtype=float)
    if len(landmarks) == 1:
        rotation = np.eye(2)
    else:
        centered_gps = gps - gps.mean(axis=0)
        centered_scene = scene - scene.mean(axis=0)
        if np.linalg.norm(centered_gps) < 1 or np.linalg.norm(centered_scene) < 1:
            raise ValueError("Landmarks must span distinct positions")
        u, _, vt = np.linalg.svd(centered_gps.T @ centered_scene)
        correction = np.diag([1.0, np.linalg.det(u @ vt)])
        rotation = u @ correction @ vt
    translation = scene.mean(axis=0) - gps.mean(axis=0) @ rotation
    residual = gps @ rotation + translation - scene
    return origin, rotation, translation, float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))


def line_coordinates(geometry):
    kind = geometry.get("type")
    if kind == "LineString":
        yield geometry["coordinates"]
    elif kind == "MultiLineString":
        yield from geometry["coordinates"]
    elif kind == "GeometryCollection":
        for item in geometry["geometries"]:
            yield from line_coordinates(item)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roads", type=Path, required=True, help="OSM roads exported as GeoJSON")
    parser.add_argument("--landmarks", type=Path, required=True,
                        help="JSON list: {name, lat, lon, x, y} for each matched landmark")
    parser.add_argument("--base", type=Path, default=SCENE_OUTPUT / "munich_topdown_coordinates.png")
    parser.add_argument("--output", type=Path, default=SCENE_OUTPUT / "munich_osm_roads_overlay.png")
    parser.add_argument("--points", type=Path, default=None, help="Optional GeoJSON of points to mark (e.g. OSM masts)")
    parser.add_argument("--refine", action="store_true", help="Fit streets to the mesh's open ground (see docstring)")
    parser.add_argument("--bs-candidates", type=Path, default=None,
                        help="munich_bs_candidates.json; every site is marked, --highlight ones get labels and a crop")
    parser.add_argument("--highlight", nargs="*", default=[], metavar="OSM_ID:MAST_M",
                        help="Candidate sites to label, e.g. node/13720996301:6")
    parser.add_argument("--bs-search", type=Path, default=None,
                        help="munich_bs_search_h*.json; its top fabricated sites are marked #1.. with a crop around them")
    parser.add_argument("--zoom", type=float, nargs=4, default=[-330, 120, -260, 150], metavar=("X0", "X1", "Y0", "Y1"),
                        help="Local-metre window for the zoomed copy")
    args = parser.parse_args()

    features = json.loads(args.roads.read_text(encoding="utf-8"))
    if features.get("type") != "FeatureCollection":
        parser.error("--roads must be an exported GeoJSON FeatureCollection")
    anchors = json.loads(args.landmarks.read_text(encoding="utf-8"))
    landmarks = anchors["landmarks"] if isinstance(anchors, dict) else anchors
    origin, rotation, translation, rms_m = fit_transform(landmarks)
    refinement = None
    if args.refine:
        streets = [resample(gps_to_east_north(np.asarray(coords, dtype=float)[:, :2], origin))
                   for feature in features["features"] if is_surface_street(feature.get("properties", {}))
                   for coords in line_coordinates(feature.get("geometry") or {}) if len(coords) >= 2]
        rotation, translation, refinement = refine_transform(np.concatenate(streets), rotation, translation)
    landmark_errors = {}
    for point in landmarks:
        local = gps_to_east_north([[point["lon"], point["lat"]]], origin) @ rotation + translation
        landmark_errors[point["name"]] = float(np.linalg.norm(local[0] - [point["x"], point["y"]]))
    rms_m = float(np.sqrt(np.mean(np.square(list(landmark_errors.values())))))
    view = json.loads(args.base.with_suffix(".view.json").read_text(encoding="utf-8"))

    image = Image.open(args.base).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    def to_pixel(xy):
        x, y = np.asarray(xy).T
        px = view["left_px"] + (x - view["x_min"]) / (view["x_max"] - view["x_min"]) * (view["right_px"] - view["left_px"])
        py = view["top_px"] + (view["y_max"] - y) / (view["y_max"] - view["y_min"]) * (view["bottom_px"] - view["top_px"])
        return np.stack((px, py), axis=-1)

    count = 0
    for feature in features["features"]:
        for coords in line_coordinates(feature.get("geometry") or {}):
            if len(coords) < 2:
                continue
            local = gps_to_east_north(np.asarray(coords, dtype=float)[:, :2], origin) @ rotation + translation
            pixels = to_pixel(local)
            street = is_surface_street(feature.get("properties", {}))
            draw.line([tuple(map(float, point)) for point in pixels],
                      fill=(14, 96, 210, 200) if street else (120, 120, 140, 110), width=4 if street else 1, joint="curve")
            count += 1
    for point in landmarks:
        # Ring = tower in the mesh; dot = where the OSM coordinate lands.
        px, py = to_pixel([[float(point["x"]), float(point["y"])]])[0]
        draw.ellipse((px - 11, py - 11, px + 11, py + 11), outline=(210, 24, 80, 255), width=3)
        gx, gy = to_pixel(gps_to_east_north([[point["lon"], point["lat"]]], origin) @ rotation + translation)[0]
        draw.ellipse((gx - 6, gy - 6, gx + 6, gy + 6), fill=(210, 24, 80, 255), outline="white", width=2)
    n_points = 0
    if args.points:
        for feature in json.loads(args.points.read_text(encoding="utf-8"))["features"]:
            geometry = feature.get("geometry") or {}
            if geometry.get("type") != "Point":
                continue
            px, py = to_pixel(gps_to_east_north([geometry["coordinates"][:2]], origin) @ rotation + translation)[0]
            draw.rectangle((px - 7, py - 7, px + 7, py + 7), fill=(130, 30, 180, 255), outline="white", width=2)
            n_points += 1
    sites, labels = {}, []
    if args.bs_candidates:
        for cand in json.loads(args.bs_candidates.read_text(encoding="utf-8"))["candidates"]:
            if cand["osm_id"].startswith("node/"):
                sites.setdefault(cand["osm_id"], cand)
                key = f"{cand['osm_id']}:{cand['mast_m']:g}"
                if key in args.highlight:
                    labels.append(cand)
        labels.sort(key=lambda c: args.highlight.index(f"{c['osm_id']}:{c['mast_m']:g}"))   # A, B, ... in --highlight order
        for site in sites.values():
            px, py = to_pixel([site["xy_m"]])[0]
            big = any(c["osm_id"] == site["osm_id"] for c in labels)
            r = 22 if big else 12
            draw.polygon([(px, py - r), (px - r, py + 0.8 * r), (px + r, py + 0.8 * r)],
                         fill=(225, 20, 20, 255) if big else (240, 140, 140, 230), outline="black", width=3 if big else 2)
    search = json.loads(args.bs_search.read_text(encoding="utf-8")) if args.bs_search else None
    if search:
        for pick in search["picks"]:
            px, py = to_pixel([pick["xy_m"]])[0]
            r = 22 if pick["rank"] <= 2 else 16
            draw.polygon([(px, py - r), (px - r, py + 0.8 * r), (px + r, py + 0.8 * r)],
                         fill=(255, 200, 0, 255), outline="black", width=3)
    image = Image.alpha_composite(image, overlay).convert("RGB")
    font = ImageFont.load_default(size=24)
    if search:
        key = f"los_share_within_{search['radius_m']:g}m"
        for pick in search["picks"]:
            px, py = to_pixel([pick["xy_m"]])[0]
            where = f"roof {pick['roof_m']:g} m" if pick["on_roof"] else "ground"
            ImageDraw.Draw(image).multiline_text(
                (px + 24, py - 22), f"#{pick['rank']} ({pick['xy_m'][0]:.0f}, {pick['xy_m'][1]:.0f}) {where}\n"
                f"{search['height_m']:g} m BS, street LoS {pick[key]:.0%}", fill=(120, 70, 0), font=font,
                stroke_width=4, stroke_fill="white")
    for k, cand in enumerate(labels):
        px, py = to_pixel([cand["xy_m"]])[0]
        text = (f"{'ABCDEFG'[k]}: {cand['osm_id']}  h {cand['bs_height_m']:g} m (roof {cand['roof_m']:g} + {cand['mast_m']:g})\n"
                f"street LoS within {json.loads(args.bs_candidates.read_text())['radius_m']:g} m: "
                f"{cand['los_share_within_300m']:.0%}")
        ImageDraw.Draw(image).multiline_text((px + 26, py - 20), text, fill=(150, 0, 0), font=font,
                                             stroke_width=4, stroke_fill="white")
    caption = (f"OSM: bold blue = surface streets, thin grey = footways/steps/underground | pink ring = mesh tower, dot = OSM "
               f"coordinate (RMS {rms_m:.1f} m) | purple = OSM masts | red triangles = OSM BS sites (big = picked) | yellow = fabricated BS search top 5 | {'road-fitted' if refinement else 'landmark-fitted'}"
               " | © OpenStreetMap contributors")
    if len(landmarks) == 1:
        caption += " | rotation UNVERIFIED"
    # Bottom-left margin, clear of the base plot's title.
    ImageDraw.Draw(image).text((12, image.height - 30), caption, fill=(20, 40, 80), font=ImageFont.load_default(size=17))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    corners = to_pixel([[args.zoom[0], args.zoom[3]], [args.zoom[1], args.zoom[2]]])
    image.crop(tuple(int(v) for v in corners.ravel())).save(args.output.with_name(args.output.stem + "_zoom.png"))
    if search:
        xy = np.array([p["xy_m"] for p in search["picks"]] + [search["reference"]["xy_m"]])
        corners = to_pixel([[xy[:, 0].min() - 150, xy[:, 1].max() + 120], [xy[:, 0].max() + 250, xy[:, 1].min() - 120]])
        box = np.clip(corners.ravel(), 0, [image.width, image.height] * 2).astype(int)
        image.crop(tuple(box)).save(args.output.with_name(f"{args.output.stem}_bs_search.png"))
    for k, cand in enumerate(labels):
        x, y = cand["xy_m"]
        corners = to_pixel([[x - 300, y + 300], [x + 300, y - 300]])
        box = np.clip(corners.ravel(), 0, [image.width, image.height] * 2).astype(int)
        image.crop(tuple(box)).save(args.output.with_name(f"{args.output.stem}_bs_{'ABCDEFG'[k]}.png"))
    metadata = {
        "roads_file": str(args.roads), "landmarks_file": str(args.landmarks),
        "origin_lat_lon": origin, "rotation_east_north_to_scene": rotation.tolist(),
        "translation_scene_m": translation.tolist(), "landmark_rms_m": rms_m,
        "line_segments_drawn": count, "points_drawn": n_points,
        "landmark_errors_m": landmark_errors, "refinement": refinement,
        "status": "approximate preview; verify roads against streets/buildings before route use",
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output} (+ _zoom.png); drew {count} road lines, {n_points} points; landmark RMS {rms_m:.1f} m")
    if refinement:
        print(f"Road fit: {refinement['street_samples_on_open_ground']:.1%} of street samples on open ground "
              f"(landmark-only fit: {refinement['landmark_fit_score']['street_samples_on_open_ground']:.1%}); "
              f"rotation {refinement['rotation_deg']:.2f} deg")
    for name, error in landmark_errors.items():
        print(f"  {name}: {error:.1f} m")
    if len(landmarks) == 1:
        print("Only translation was fitted. Rotation and map alignment remain unverified.")


if __name__ == "__main__":
    main()
