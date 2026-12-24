#!/usr/bin/env python3
"""
Compile pixel-calibrated OpenStreetMap (merged export + wide v6 Overpass) +
AWS Terrarium Z15 DEM + Esri World Imagery Z17 canopy-extraction reference +
real photo ground-truth data for Henan Agricultural University Longzihu Campus
(河南农业大学龙子湖校区) into:
  1. data/campus_data.json          (v6 full precision for Blender 4.2 Cycles Colab)
  2. web-studio/campus_compact.json (compact summary)

v6 upgrades over v5:
- Embeds real bare-earth smoothed AWS Terrarium Z15 DEM (96x88 grid, datum 83.5m ASL).
- Merges wide Overpass bbox (4,760+ nodes, 573+ ways), expanding context buildings &
  roads to X=[-1420,+920], Y=[-1000,+1000] (Longzihu Wisdom Island 17-31F skyline).
- Adds Jialu Branch River (贾鲁支河/魏河, ~52m clean CCW ribbon) and East Pond.
- Adds elevated viaducts (东四环, 北三环东延, 京港澳高速, 明理路, river bridges).
- Recovers all OSM amenity=parking lots inside [-600..600, -500..620].
- Detects arterial & campus_main road intersections with crosswalk metadata.
- Adds groundParcels (buildingAprons, avenueMedians, parkMounds, restPads,
  westCourtyards, nwCourtyard), enriched culturalHill, and perimeterFences.
"""
import argparse
from collections import Counter
import json
import math
import os
import random

try:
    from PIL import Image
except ImportError:
    Image = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
RAW_PATH = os.path.join(BASE_DIR, "raw", "export.json")
RAW_WIDE_PATH = os.path.join(BASE_DIR, "raw", "overpass_v6_wide.json")
DEM_PATH = os.path.join(BASE_DIR, "elevation_dem.json")
OUT_FULL = os.path.join(BASE_DIR, "campus_data.json")
OUT_COMPACT = os.path.join(PROJECT_DIR, "web-studio", "campus_compact.json")

LAT0 = 34.7995
LON0 = 113.8160
COS_LAT = math.cos(math.radians(LAT0))


def to_local(lat, lon):
    return [(lon - LON0) * 111320.0 * COS_LAT, (lat - LAT0) * 110540.0]


def bbox(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), max(xs), min(ys), max(ys)


def centroid(pts):
    p = pts[:-1] if len(pts) > 1 and pts[0] == pts[-1] else pts
    return [sum(a[0] for a in p) / len(p), sum(a[1] for a in p) / len(p)]


def pip(x, y, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def dp_simplify(pts, eps=1.4):
    if len(pts) <= 2:
        return pts
    ax, ay = pts[0]
    bx, by = pts[-1]
    dx, dy = bx - ax, by - ay
    seg_len2 = dx * dx + dy * dy
    max_d = -1.0
    idx = 0
    for i in range(1, len(pts) - 1):
        px, py = pts[i]
        if seg_len2 < 1e-9:
            d = math.hypot(px - ax, py - ay)
        else:
            t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len2))
            d = math.hypot(px - (ax + t * dx), py - (ay + t * dy))
        if d > max_d:
            max_d = d
            idx = i
    if max_d > eps:
        left = dp_simplify(pts[: idx + 1], eps)
        right = dp_simplify(pts[idx:], eps)
        return left[:-1] + right
    return [pts[0], pts[-1]]


def clean_ring(pts):
    if len(pts) < 3:
        return []
    closed = abs(pts[0][0] - pts[-1][0]) < 1e-3 and abs(pts[0][1] - pts[-1][1]) < 1e-3
    body = pts[:-1] if closed else pts
    out = []
    for p in body:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > 0.35:
            out.append(p)
    if len(out) < 3:
        return []
    area = 0.0
    n = len(out)
    for i in range(n):
        x1, y1 = out[i]
        x2, y2 = out[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    if area < 0:
        out.reverse()
    return out


def point_to_seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def clip_polygon_rect(poly, xmin, xmax, ymin, ymax):
    def clip_edge(pts, inside_fn, intersect_fn):
        if not pts:
            return []
        out = []
        s = pts[-1]
        for e in pts:
            if inside_fn(e):
                if not inside_fn(s):
                    out.append(intersect_fn(s, e))
                out.append(e)
            elif inside_fn(s):
                out.append(intersect_fn(s, e))
            s = e
        return out

    def ix_x(s, e, xval):
        t = (xval - s[0]) / ((e[0] - s[0]) or 1e-12)
        return [xval, s[1] + t * (e[1] - s[1])]

    def ix_y(s, e, yval):
        t = (yval - s[1]) / ((e[1] - s[1]) or 1e-12)
        return [s[0] + t * (e[0] - s[0]), yval]

    pts = list(poly)
    pts = clip_edge(pts, lambda p: p[0] >= xmin, lambda s, e: ix_x(s, e, xmin))
    pts = clip_edge(pts, lambda p: p[0] <= xmax, lambda s, e: ix_x(s, e, xmax))
    pts = clip_edge(pts, lambda p: p[1] >= ymin, lambda s, e: ix_y(s, e, ymin))
    pts = clip_edge(pts, lambda p: p[1] <= ymax, lambda s, e: ix_y(s, e, ymax))
    return clean_ring(pts)


def make_ellipse_ring(cx, cy, rx, ry, n=20, angle_deg=0.0):
    a = math.radians(angle_deg)
    ca, sa = math.cos(a), math.sin(a)
    return [
        [round(cx + rx * math.cos(2.0 * math.pi * k / n) * ca - ry * math.sin(2.0 * math.pi * k / n) * sa, 2),
         round(cy + rx * math.cos(2.0 * math.pi * k / n) * sa + ry * math.sin(2.0 * math.pi * k / n) * ca, 2)]
        for k in range(n)
    ]


def offset_closed_ring(poly, dist_m):
    """Outward-offset a CCW polygon roughly by dist_m for shoreline footpaths."""
    n = len(poly)
    out = []
    for i in range(n):
        p_prev = poly[(i - 1) % n]
        p_curr = poly[i]
        p_next = poly[(i + 1) % n]
        dx1, dy1 = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        dx2, dy2 = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        l1 = math.hypot(dx1, dy1) or 1.0
        l2 = math.hypot(dx2, dy2) or 1.0
        # Right-hand outward normal for CCW ring: (dy, -dx)
        nx = (dy1 / l1 + dy2 / l2) * 0.5
        ny = (-dx1 / l1 - dx2 / l2) * 0.5
        nl = math.hypot(nx, ny) or 1.0
        out.append([round(p_curr[0] + nx / nl * dist_m, 2), round(p_curr[1] + ny / nl * dist_m, 2)])
    out.append(out[0])
    return out


def clip_segment_rect(ax, ay, bx, by, xmin, xmax, ymin, ymax):
    """Liang-Barsky segment clipping against axis-aligned rectangle."""
    dx = bx - ax
    dy = by - ay
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, ax - xmin),
        (dx, xmax - ax),
        (-dy, ay - ymin),
        (dy, ymax - ay),
    ):
        if abs(p) < 1e-12:
            if q < 0.0:
                return None
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    return (ax + t0 * dx, ay + t0 * dy), (ax + t1 * dx, ay + t1 * dy)


def clip_polyline_rect(pts, xmin, xmax, ymin, ymax):
    """Clip a polyline to rect, returning a list of contiguous clipped polylines."""
    if len(pts) < 2:
        return []
    chains = []
    cur = []
    for i in range(len(pts) - 1):
        res = clip_segment_rect(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], xmin, xmax, ymin, ymax)
        if res is None:
            if len(cur) >= 2:
                chains.append(cur)
            cur = []
        else:
            p0, p1 = res
            if not cur:
                cur = [[p0[0], p0[1]], [p1[0], p1[1]]]
            elif math.hypot(p0[0] - cur[-1][0], p0[1] - cur[-1][1]) < 0.25:
                if math.hypot(p1[0] - cur[-1][0], p1[1] - cur[-1][1]) > 0.25:
                    cur.append([p1[0], p1[1]])
            else:
                if len(cur) >= 2:
                    chains.append(cur)
                cur = [[p0[0], p0[1]], [p1[0], p1[1]]]
    if len(cur) >= 2:
        chains.append(cur)
    return chains


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def seg_seg_intersection(a, b, c, d):
    """Return intersection point [x, y] if segments ab and cd properly intersect or touch."""
    d1 = _orient(c, d, a)
    d2 = _orient(c, d, b)
    d3 = _orient(a, b, c)
    d4 = _orient(a, b, d)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        denom = (a[0] - b[0]) * (c[1] - d[1]) - (a[1] - b[1]) * (c[0] - d[0])
        if abs(denom) > 1e-9:
            t = ((a[0] - c[0]) * (c[1] - d[1]) - (a[1] - c[1]) * (c[0] - d[0])) / denom
            return [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
    return None


def is_simple_polygon(poly):
    """Check closed ring (without repeated final vertex) has no non-adjacent edge intersections."""
    n = len(poly)
    if n < 3:
        return False
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c, d = poly[j], poly[(j + 1) % n]
            if seg_seg_intersection(a, b, c, d) is not None:
                return False
    return True


def make_river_ribbon(centerline, half_width=26.0):
    """Build a clean CCW polygon ribbon of width ~2*half_width along a polyline."""
    pts = [list(p) for p in centerline]
    n = len(pts)
    if n < 2:
        return []
    left, right = [], []
    for i in range(n):
        if i == 0:
            dx, dy = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
            l = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / l, dx / l
            scale = 1.0
        elif i == n - 1:
            dx, dy = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
            l = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / l, dx / l
            scale = 1.0
        else:
            dx1, dy1 = pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]
            dx2, dy2 = pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]
            l1 = math.hypot(dx1, dy1) or 1.0
            l2 = math.hypot(dx2, dy2) or 1.0
            n1x, n1y = -dy1 / l1, dx1 / l1
            n2x, n2y = -dy2 / l2, dx2 / l2
            mx, my = n1x + n2x, n1y + n2y
            ml = math.hypot(mx, my) or 1.0
            nx, ny = mx / ml, my / ml
            dot = max(0.45, nx * n1x + ny * n1y)
            scale = 1.0 / dot
        left.append([pts[i][0] + nx * half_width * scale, pts[i][1] + ny * half_width * scale])
        right.append([pts[i][0] - nx * half_width * scale, pts[i][1] - ny * half_width * scale])
    return clean_ring(left + list(reversed(right)))


def parse_float_tag(val, default=None):
    if val is None:
        return default
    s = str(val).strip().lower().replace("m", "").replace("meters", "").strip()
    try:
        return float(s)
    except ValueError:
        return default


def parse_int_tag(val, default=None):
    if val is None:
        return default
    try:
        return int(float(str(val).strip()))
    except ValueError:
        return default


def rects_overlap(a, b, pad=0.0):
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def load_merged_osm(base_path, wide_path):
    """Merge export.json and overpass_v6_wide.json, preferring richer tag sets on conflict."""
    nodes = {}
    ways = {}
    sources_used = []
    for path in (base_path, wide_path):
        if not os.path.exists(path):
            continue
        sources_used.append(os.path.basename(path))
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for el in raw.get("elements", []):
            t = el.get("type")
            if t == "node":
                nodes[el["id"]] = (el["lat"], el["lon"])
            elif t == "way":
                wid = el["id"]
                if wid not in ways:
                    ways[wid] = el
                else:
                    old_tags = ways[wid].get("tags", {})
                    new_tags = el.get("tags", {})
                    if len(new_tags) > len(old_tags) or (len(new_tags) == len(old_tags) and path == wide_path):
                        merged_tags = dict(old_tags)
                        merged_tags.update(new_tags)
                        w_copy = dict(el)
                        w_copy["tags"] = merged_tags
                        if len(el.get("nodes", [])) < len(ways[wid].get("nodes", [])):
                            w_copy["nodes"] = ways[wid]["nodes"]
                        ways[wid] = w_copy
                    else:
                        merged_tags = dict(new_tags)
                        merged_tags.update(old_tags)
                        ways[wid]["tags"] = merged_tags
    return nodes, ways, sources_used


def main():
    ap = argparse.ArgumentParser(description="Build HENAU Longzihu v6 campus_data.json (DEM + Wide OSM)")
    ap.add_argument("--sat_image", default="/tmp/sat_v6_ref.jpg")
    ap.add_argument("--sat_meta", default="/tmp/sat_v6_ref.json")
    ap.add_argument("--max_trees", type=int, default=3600)
    args = ap.parse_args()

    nodes, ways, osm_sources = load_merged_osm(RAW_PATH, RAW_WIDE_PATH)
    print(f"[v6] Merged OSM ({', '.join(osm_sources)}): {len(nodes)} nodes, {len(ways)} ways")

    elevation_grid = None
    if os.path.exists(DEM_PATH):
        with open(DEM_PATH, "r", encoding="utf-8") as f:
            elevation_grid = json.load(f)
        print(
            f"[v6] Loaded DEM {elevation_grid['nx']}x{elevation_grid['ny']} "
            f"datum={elevation_grid['datumAsl']}m ASL"
        )
    else:
        print(f"[v6] WARNING: {DEM_PATH} missing; elevationGrid will be null")

    def way_pts(wid):
        w = ways.get(wid)
        if not w:
            return []
        return [to_local(*nodes[n]) for n in w.get("nodes", []) if n in nodes]

    campus_poly = clean_ring(way_pts(545129410))
    assert len(campus_poly) >= 6, "Invalid campus boundary"

    HERO_MAP = {
        574091419: ("第一实验楼", "neoclassical_hero_quad", 4, 17.5, True, "south"),
        1079679065: ("第二实验楼(中)", "neoclassical_lakeside_palace", 4, 17.0, True, "west"),
        1079679066: ("第二实验楼(北)", "neoclassical_lakeside_wing", 4, 16.5, False, "west"),
        1079679067: ("第二实验楼(南)", "neoclassical_lakeside_wing", 4, 16.5, False, "west"),
        574091418: ("行政综合楼", "neoclassical_hero_dome", 5, 20.5, True, "south"),
        574091420: ("图书馆", "neoclassical_library", 5, 22.0, True, "south"),
        545129412: ("繁塔楼A区", "neoclassical_fanta", 4, 16.5, False, "west"),
        545129413: ("繁塔楼B区", "neoclassical_fanta", 4, 16.5, False, "west"),
        545129414: ("繁塔楼C区", "neoclassical_fanta_center", 4, 18.0, True, "west"),
        1079770663: ("繁塔楼D区", "neoclassical_fanta", 4, 16.5, False, "west"),
        1079770664: ("繁塔楼E区", "neoclassical_fanta", 4, 16.5, False, "west"),
        574392449: ("英林讲堂", "grand_auditorium", 4, 28.5, False, "south"),
        1079679064: ("创新大厦", "innovation_twin_towers", 5, 21.0, False, "west"),
        574091417: ("运动馆", "gymnasium", 2, 19.5, False, "west"),
        1079770665: ("南门", "south_gate", 1, 10.5, False, "south"),
        574091416: ("第一餐厅", "canteen", 3, 14.5, False, "west"),
        1079770647: ("第二餐厅", "canteen", 3, 14.0, False, "east"),
    }

    DORM_COURTYARDS = {
        574091402, 574091409, 574091414, 574091415,
        1079770654, 1079770655, 1079770656, 1079770660,
    }
    COURTYARD_PAVILIONS = {
        1079770648, 1079770649, 1079770650, 1079770651,
        1079770652, 1079770653, 1079770657, 1079770658, 1079770659,
    }

    rng_h = random.Random(20261223)
    buildings = []
    for wid, w in sorted(ways.items()):
        tags = w.get("tags", {})
        if "building" not in tags:
            continue
        pts = clean_ring(way_pts(wid))
        if len(pts) < 3:
            continue
        cx, cy = centroid(pts)
        x0, x1, y0, y1 = bbox(pts)
        in_campus = pip(cx, cy, campus_poly)

        if not in_campus:
            if not (-1420.0 <= cx <= 920.0 and -1000.0 <= cy <= 1000.0):
                continue
            if (x1 - x0) * (y1 - y0) < 120:
                continue

        ele_val = parse_float_tag(tags.get("ele"))
        if wid in HERO_MAP:
            name, style, levels, height, has_dome, facing = HERO_MAP[wid]
        elif wid in DORM_COURTYARDS:
            name = tags.get("name", f"东区公寓_{wid}")
            style, levels, height, has_dome, facing = "dorm_courtyard", 6, 19.5, False, "west"
        elif wid in COURTYARD_PAVILIONS:
            name = tags.get("name", "园亭")
            style, levels, height, has_dome, facing = "courtyard_pavilion", 2, 7.5, False, "west"
        elif in_campus:
            name = tags.get("name", "")
            if cx < -180 and cy > -200:
                levels = rng_h.choice([17, 18, 18, 19])
                height = round(levels * 3.05, 1)
                style, has_dome, facing = "living_block", False, "south"
            else:
                levels = parse_int_tag(tags.get("building:levels"), 4)
                height = parse_float_tag(tags.get("height"), levels * 3.5)
                style, has_dome, facing = "academic_misc", False, "south"
        else:
            name = tags.get("name", "")
            lvl_parsed = parse_int_tag(tags.get("building:levels"))
            h_parsed = parse_float_tag(tags.get("height"))
            if h_parsed is not None and lvl_parsed is None:
                levels = max(1, int(round(h_parsed / 3.2)))
            else:
                levels = lvl_parsed if lvl_parsed is not None else 6
            height = h_parsed if h_parsed is not None else levels * 3.2
            if height > 110.0:
                height = 110.0
            elif height < 4.0:
                height = 4.0
            style = "context_tower" if height >= 28.0 else "context_block"
            has_dome = False
            facing = "east"

        b_entry = {
            "id": wid,
            "name": name,
            "style": style,
            "levels": levels,
            "height": round(height, 2),
            "hasDome": has_dome,
            "facing": facing,
            "inCampus": in_campus,
            "poly": [[round(p[0], 2), round(p[1], 2)] for p in pts],
            "bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
            "center": [round(cx, 2), round(cy, 2)],
        }
        if ele_val is not None:
            b_entry["ele"] = round(ele_val, 2)
        buildings.append(b_entry)

    # 6 missing NW academic buildings west of 英林讲堂 (verified in audit_north.jpg)
    missing_nw_specs = [
        (990001, "西北教研楼A", -222, 608, -155, 628, 22.0, 6),
        (990002, "西北教研楼B", -137, 608, -72, 628, 22.0, 6),
        (990003, "西北教研楼C", -232, 550, -155, 571, 22.0, 6),
        (990004, "西北教研楼D", -232, 488, -155, 511, 22.0, 6),
        (990005, "西北实验综合楼", -136, 486, -73, 548, 20.5, 5),
        (990006, "西北附属楼", -298, 485, -258, 555, 19.5, 5),
    ]
    for wid, nm, x0, y0, x1, y1, h, lv in missing_nw_specs:
        buildings.append({
            "id": wid,
            "name": nm,
            "style": "nw_academic",
            "levels": lv,
            "height": h,
            "hasDome": False,
            "facing": "south",
            "inCampus": True,
            "poly": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
            "bbox": [x0, y0, x1, y1],
            "center": [round((x0 + x1) * 0.5, 2), round((y0 + y1) * 0.5, 2)],
        })

    # Hero landmarks (unchanged verified v3 geometry)
    hero_landmarks = {
        "exp1_palace": {
            "name": "第一实验楼",
            "bbox": [-212.0, -289.0, -37.0, -206.0],
            "height": 17.5,
            "north_wing": [-212.0, -227.0, -37.0, -206.0],
            "south_wing": [-212.0, -289.0, -37.0, -267.0],
            "west_wing": [-212.0, -267.0, -195.0, -227.0],
            "east_wing": [-54.0, -267.0, -37.0, -227.0],
            "center_spine": [-140.0, -270.0, -108.0, -225.0],
            "dome": {"cx": -124.0, "cy": -248.0, "radius": 14.5, "drum_h": 11.5},
            "corner_towers": [[-212.0, -209.0], [-212.0, -286.0], [-37.0, -209.0], [-37.0, -286.0]],
            "portico_south": {"cx": -124.0, "cy": -289.0, "width": 34.0, "depth": 9.5},
            "portico_north": {"cx": -124.0, "cy": -206.0, "width": 34.0, "depth": 9.5},
        },
        "exp2_chateau": {
            "name": "第二实验楼",
            "bbox": [-468.0, -460.0, -264.0, -282.0],
            "height": 16.5,
            "col_xs": [[-468.0, -445.0], [-378.0, -354.0], [-286.0, -264.0]],
            "row_ys": [[-460.0, -437.0], [-383.0, -360.0], [-305.0, -282.0]],
        },
        "admin_palace": {
            "name": "行政综合楼",
            "bbox": [-156.0, 31.0, 3.0, 152.0],
            "height": 19.5,
            "wings": [
                [-156.0, 33.0, -140.0, 150.0],
                [-13.0, 33.0, 3.0, 150.0],
                [-142.0, 114.0, -11.0, 134.0],
                [-142.0, 48.0, -11.0, 68.0],
                [-103.0, 74.0, -50.0, 108.0],
                [-95.0, 31.0, -58.0, 76.0],
                [-95.0, 106.0, -58.0, 148.0],
            ],
            "skylights": [
                [-138.0, 117.0, -104.0, 131.0],
                [-49.0, 117.0, -15.0, 131.0],
                [-138.0, 51.0, -98.0, 65.0],
                [-55.0, 51.0, -15.0, 65.0],
            ],
            "corner_pavilions": [
                [-157.0, 128.0, -138.0, 152.0],
                [-15.0, 128.0, 4.0, 152.0],
                [-157.0, 31.0, -138.0, 56.0],
                [-15.0, 31.0, 4.0, 56.0],
                [-110.0, 133.0, -95.0, 151.0],
                [-58.0, 133.0, -43.0, 151.0],
            ],
            "dome": {"cx": -76.5, "cy": 90.0, "radius": 13.5, "drum_h": 11.0},
            "portico_south": {"cx": -76.5, "cy": 31.0, "width": 32.0, "depth": 9.5},
        },
        "library_palace": {
            "name": "图书馆",
            "bbox": [18.0, 240.0, 130.0, 290.0],
            "height": 20.5,
            "west_pavilion": [16.0, 240.0, 32.0, 290.0],
            "east_pavilion": [116.0, 240.0, 132.0, 290.0],
            "center_pavilion": [56.0, 240.0, 92.0, 298.0],
            "west_wing": [31.0, 251.0, 57.0, 277.0],
            "east_wing": [91.0, 251.0, 117.0, 277.0],
            "skylights": [[33.0, 255.0, 55.0, 273.0], [93.0, 255.0, 115.0, 273.0]],
            "dome": {"cx": 74.0, "cy": 263.0, "radius": 12.8, "drum_h": 15.0},
            "portico_south": {"cx": 74.0, "cy": 240.0, "width": 30.0, "depth": 9.0},
            "terrace": {"cx": 74.0, "cy": 238.0, "rx": 46.0, "ry": 31.0},
        },
        "fanta_complex": {
            "name": "繁塔楼A-E",
            "bbox": [150.0, -164.0, 286.0, 122.0],
            "height": 16.5,
            "bars": [
                [150.0, 99.0, 286.0, 122.0],
                [150.0, 26.0, 286.0, 49.0],
                [162.0, -44.0, 286.0, -20.0],
                [150.0, -104.0, 286.0, -81.0],
                [150.0, -164.0, 286.0, -142.0],
            ],
            "east_spine": [262.0, -164.0, 286.0, 122.0],
            "west_spine_north": [150.0, 26.0, 168.0, 122.0],
            "west_spine_south": [150.0, -164.0, 168.0, -81.0],
            "center_dome": {"cx": 169.0, "cy": -32.0, "radius": 12.2, "drum_h": 11.8},
            "east_dome": {"cx": 272.0, "cy": -32.0, "radius": 8.0, "drum_h": 7.5},
            "portico_west": {"cx": 158.0, "cy": -32.0, "width": 26.0, "depth": 9.0},
            "portico_south": {"cx": 218.0, "cy": -164.0, "width": 34.0, "depth": 8.5},
        },
        "yinglin_auditorium": {
            "name": "英林讲堂",
            "bbox": [-32.0, 485.0, 37.0, 605.0],
            "height": 26.5,
            "stage_tower": [-20.0, 554.0, 25.0, 598.0],
            "portico_south": {"cx": 2.5, "cy": 485.0, "width": 52.0, "depth": 11.0},
        },
        "south_gate": {"name": "南大门", "bbox": [52.0, -419.0, 93.0, -404.0], "height": 11.5},
        "innovation_towers": {
            "name": "创新大厦",
            "bbox": [438.0, -322.0, 543.0, -214.0],
            "podium_h": 21.0,
            "tower_sw": [442.0, -318.0, 482.0, -278.0, 72.0],
            "tower_ne": [498.0, -258.0, 538.0, -214.0, 82.0],
        },
    }

    # --- EAST DORMITORY & CANTEEN STRUCTURED BLUEPRINTS (ZERO solid bounding boxes!) ---
    # Each wing is [x0, y0, x1, y1, height, orient('EW'|'NS'), open_side('S'|'N'|'E'|'W'), has_solar]
    east_district = {
        "dormWings": [
            # West column of courtyards (X=334..404, opening EAST onto central dorm boulevard X=423)
            # 桃李园 + 桂花园 (shared E-W middle bar at Y=285..305 — ZERO overlap!)
            {"name": "桃李园_北翼", "rect": [336.0, 339.0, 403.0, 358.0], "h": 19.5, "orient": "EW", "balc": "S", "solar": True},
            {"name": "桃李桂花_中翼", "rect": [336.0, 285.0, 404.0, 305.0], "h": 19.5, "orient": "EW", "balc": "NS", "solar": True},
            {"name": "桂花园_南翼", "rect": [336.0, 233.0, 404.0, 253.0], "h": 19.5, "orient": "EW", "balc": "N", "solar": True},
            {"name": "桃李园_西脊", "rect": [336.0, 305.2, 353.5, 338.8], "h": 19.2, "orient": "NS", "balc": "E", "solar": False},
            {"name": "桂花园_西脊", "rect": [336.0, 253.2, 354.5, 284.8], "h": 19.2, "orient": "NS", "balc": "E", "solar": False},
            # 青梅园(北) way/574091402
            {"name": "青梅北_北翼", "rect": [334.0, 134.0, 404.0, 152.0], "h": 19.5, "orient": "EW", "balc": "S", "solar": True},
            {"name": "青梅北_南翼", "rect": [334.0, 82.0, 403.0, 99.5], "h": 19.5, "orient": "EW", "balc": "N", "solar": True},
            {"name": "青梅北_西脊", "rect": [334.0, 99.7, 352.8, 133.8], "h": 19.2, "orient": "NS", "balc": "E", "solar": False},
            # 紫竹园 way/1079770654
            {"name": "紫竹园_北翼", "rect": [335.0, 25.2, 404.4, 43.3], "h": 19.5, "orient": "EW", "balc": "S", "solar": True},
            {"name": "紫竹园_南翼", "rect": [335.0, -26.4, 403.7, -9.2], "h": 19.5, "orient": "EW", "balc": "N", "solar": True},
            {"name": "紫竹园_西脊", "rect": [335.0, -9.0, 353.5, 25.0], "h": 19.2, "orient": "NS", "balc": "E", "solar": False},
            # 青梅园(南)/菊潭园 way/1079770655
            {"name": "菊潭园_北翼", "rect": [334.3, -118.1, 403.7, -100.0], "h": 19.5, "orient": "EW", "balc": "S", "solar": True},
            {"name": "菊潭园_南翼", "rect": [334.3, -169.7, 403.0, -152.5], "h": 19.5, "orient": "EW", "balc": "N", "solar": True},
            {"name": "菊潭园_西脊", "rect": [334.3, -152.3, 352.8, -118.3], "h": 19.2, "orient": "NS", "balc": "E", "solar": False},

            # East column of courtyards (X=439..510, opening WEST onto central dorm boulevard X=423)
            # 牡丹园 way/1079770656
            {"name": "牡丹园_北翼", "rect": [439.2, 237.0, 508.5, 255.0], "h": 19.5, "orient": "EW", "balc": "S", "solar": True},
            {"name": "牡丹园_南翼", "rect": [439.8, 185.3, 508.5, 202.5], "h": 19.5, "orient": "EW", "balc": "N", "solar": True},
            {"name": "牡丹园_东脊", "rect": [490.0, 202.7, 508.5, 236.8], "h": 19.2, "orient": "NS", "balc": "W", "solar": False},
            # 海棠园 + 玉兰园 way/574091415 (shared middle bar at Y=83.3..100.8)
            {"name": "海棠园_北翼", "rect": [445.0, 134.8, 508.0, 155.1], "h": 19.5, "orient": "EW", "balc": "S", "solar": True},
            {"name": "海棠玉兰_中翼", "rect": [443.4, 83.3, 508.2, 100.8], "h": 19.5, "orient": "EW", "balc": "NS", "solar": True},
            {"name": "玉兰园_南翼", "rect": [440.1, 28.0, 508.3, 49.7], "h": 19.5, "orient": "EW", "balc": "N", "solar": True},
            {"name": "海棠园_东脊", "rect": [491.0, 101.0, 508.0, 134.6], "h": 19.2, "orient": "NS", "balc": "W", "solar": False},
            {"name": "玉兰园_东脊", "rect": [490.0, 49.9, 508.2, 83.1], "h": 19.2, "orient": "NS", "balc": "W", "solar": False},
            # 兰亭园 way/574091409
            {"name": "兰亭园_北翼", "rect": [442.8, -117.3, 509.9, -99.0], "h": 19.5, "orient": "EW", "balc": "S", "solar": True},
            {"name": "兰亭园_南翼", "rect": [442.6, -168.8, 509.3, -151.4], "h": 19.5, "orient": "EW", "balc": "N", "solar": True},
            {"name": "兰亭园_东脊", "rect": [491.0, -151.2, 509.6, -117.5], "h": 19.2, "orient": "NS", "balc": "W", "solar": False},
        ],
        "gatehouses": [
            {"name": "桃李园门厅", "rect": [390.3, 311.3, 407.0, 332.8], "facing": "E", "h": 7.5},
            {"name": "桂花园门厅", "rect": [390.6, 258.8, 407.3, 280.3], "facing": "E", "h": 7.5},
            {"name": "青梅北门厅", "rect": [390.7, 105.8, 407.2, 127.2], "facing": "E", "h": 7.5},
            {"name": "紫竹园门厅", "rect": [391.0, -1.7, 407.5, 19.7], "facing": "E", "h": 7.5},
            {"name": "菊潭园门厅", "rect": [390.8, -145.7, 407.3, -124.2], "facing": "E", "h": 7.5},
            {"name": "牡丹园门厅", "rect": [437.1, 209.1, 453.8, 230.5], "facing": "W", "h": 7.5},
            {"name": "海棠园门厅", "rect": [438.4, 107.9, 454.9, 129.3], "facing": "W", "h": 7.5},
            {"name": "玉兰园门厅", "rect": [437.6, 54.1, 454.1, 75.6], "facing": "W", "h": 7.5},
            {"name": "兰亭园门厅", "rect": [438.0, -143.6, 454.5, -122.2], "facing": "W", "h": 7.5},
        ],
        "courtyardGardens": [
            [355, 307, 389, 337], [356, 255, 389, 283], [354, 101, 389, 132],
            [355, -7, 389, 23], [354, -150, 389, -120],
            [455, 204, 488, 235], [456, 102, 489, 133], [456, 51, 488, 81], [456, -150, 489, -119],
        ],
        "canteen1": {
            "name": "第一餐厅",
            "northBlock": [435.8, -31.2, 507.2, 4.7],
            "seBlock": [460.1, -75.9, 506.9, -31.2],
            "forecourt": [432.0, -76.0, 460.0, -31.2],
            "h": 14.5,
        },
        "canteen2": {
            "name": "第二餐厅",
            "mainBlock": [337.8, 173.5, 404.7, 212.2],
            "forecourt": [404.7, 173.5, 419.0, 212.2],
            "h": 14.0,
        },
        "bathhouse": {"name": "东区浴室与综合服务", "rect": [532.0, 165.0, 582.0, 212.0], "h": 9.8},
        "logistics": {"name": "东区后勤楼", "rect": [534.8, 217.5, 553.6, 261.1], "h": 12.5},
    }

    # --- WATER BODIES ---
    central_basin_poly = clean_ring([
        [32.0, 82.0], [112.0, 82.0],
        [112.0, 105.0], [122.0, 105.0], [122.0, 148.0], [140.0, 157.0],
        [176.0, 158.0], [218.0, 158.0], [244.0, 162.0],
        [255.0, 184.0], [258.0, 210.0], [248.0, 234.0], [228.0, 246.0],
        [204.0, 245.0], [176.0, 236.0], [148.0, 224.0],
        [120.0, 220.0], [108.0, 214.0], [92.0, 208.0], [74.0, 206.0],
        [56.0, 208.0], [40.0, 214.0], [28.0, 220.0],
        [0.0, 224.0], [-36.0, 228.0], [-56.0, 225.0], [-65.0, 214.0],
        [-64.0, 186.0], [-56.0, 167.0], [-20.0, 164.0], [14.0, 166.0],
        [22.0, 152.0], [22.0, 105.0], [32.0, 105.0],
    ])
    mirror_island = make_ellipse_ring(192.0, 195.0, 14.5, 19.5, n=18, angle_deg=-22.0)
    reflecting_canal_poly = clean_ring([[98.0, -142.0], [123.0, -142.0], [123.0, 8.0], [98.0, 8.0]])
    south_lake_poly = clean_ring([
        [-152.0, -356.0], [-125.0, -346.0], [-88.0, -342.0], [-42.0, -344.0],
        [-8.0, -354.0], [10.0, -372.0], [12.0, -392.0], [-6.0, -408.0],
        [-42.0, -416.0], [-95.0, -415.0], [-142.0, -406.0], [-168.0, -388.0],
        [-170.0, -370.0],
    ])
    sl_island = make_ellipse_ring(-45.0, -390.0, 15.0, 17.0, n=16, angle_deg=12.0)
    longzi_outer_raw = clean_ring(way_pts(504345916))
    longzi_clipped = clip_polygon_rect(longzi_outer_raw, -1040.0, -560.0, -665.0, 620.0)
    longzi_island_raw = clean_ring(way_pts(688572519))
    longzi_island = clip_polygon_rect(longzi_island_raw, -1040.0, -560.0, -665.0, 620.0)

    boardwalk_pts = sorted(
        [[round(p[0], 2), round(p[1], 2)] for p in longzi_clipped if -705 <= p[0] <= -590 and -520 <= p[1] <= 120],
        key=lambda p: p[1],
    )

    # Jialu Branch River (贾鲁支河/魏河): ~52m clean CCW ribbon tracing way/525008634 north/NE of campus
    canal_raw = way_pts(525008634)
    canal_seg_pts = []
    if len(canal_raw) >= 2:
        clipped_canal = clip_polyline_rect(canal_raw, -1600.0, 716.0, -1000.0, 1180.0)
        if clipped_canal:
            # Pick the main north/NE branch passing north of campus
            canal_seg_pts = max(clipped_canal, key=lambda ch: sum(math.hypot(ch[i+1][0]-ch[i][0], ch[i+1][1]-ch[i][1]) for i in range(len(ch)-1)))
    if len(canal_seg_pts) < 2:
        canal_seg_pts = [[-600.0, 1180.0], [307.9, 716.4], [716.0, 400.4]]
    river_ribbon = make_river_ribbon(canal_seg_pts, half_width=26.0)
    jialu_river_poly = clip_polygon_rect(river_ribbon, -1420.0, 719.0, -1000.0, 1020.0)
    if len(jialu_river_poly) >= 3:
        assert is_simple_polygon(jialu_river_poly), "jialu_branch_river polygon self-intersects"
        jialu_river_poly = [[round(p[0], 2), round(p[1], 2)] for p in jialu_river_poly]

    # East Pond (way/925820309) clipped cleanly to wide bounds
    east_pond_raw = clean_ring(way_pts(925820309))
    east_pond_poly = clip_polygon_rect(east_pond_raw, -1420.0, 960.0, -1000.0, 1020.0)
    if len(east_pond_poly) >= 3:
        assert is_simple_polygon(east_pond_poly), "east_pond polygon self-intersects"
        east_pond_poly = [[round(p[0], 2), round(p[1], 2)] for p in east_pond_poly]

    waters = [
        {"id": "south_lake", "name": "南湖", "tint": "jade", "poly": south_lake_poly, "islands": [sl_island]},
        {"id": "central_basin", "name": "中央镜湖", "tint": "mirror", "poly": central_basin_poly, "islands": [mirror_island]},
        {"id": "reflecting_canal", "name": "繁塔西水渠", "tint": "canal", "poly": reflecting_canal_poly, "islands": []},
        {"id": "longzi_lake", "name": "龙子湖", "tint": "lake", "poly": [[round(p[0], 2), round(p[1], 2)] for p in longzi_clipped], "islands": [longzi_island] if len(longzi_island) >= 4 else []},
    ]
    if len(jialu_river_poly) >= 4:
        waters.append({"id": "jialu_branch_river", "name": "贾鲁支河/魏河", "tint": "river", "poly": jialu_river_poly, "islands": []})
    if len(east_pond_poly) >= 4:
        waters.append({"id": "east_pond", "name": "东四环水塘", "tint": "lake", "poly": east_pond_poly, "islands": []})

    cultural_hill = {
        "name": "文化山",
        "peak_height": 18.2,
        "ridge": [
            [-142.0, 212.0, 6.2, 32.0], [-140.0, 265.0, 12.5, 36.0], [-128.0, 325.0, 16.1, 42.0],
            [-95.0, 376.0, 17.9, 46.0], [-35.0, 396.0, 18.2, 48.0], [28.0, 396.0, 17.5, 46.0],
            [86.0, 386.0, 16.1, 44.0], [138.0, 360.0, 14.0, 40.0], [178.0, 320.0, 9.9, 34.0], [210.0, 282.0, 5.7, 28.0],
        ],
        "flatten_rects": [[8.0, 200.0, 140.0, 312.0]],
        "summitPlatform": {"cx": -12.0, "cy": 392.0, "r": 11.0},
        "stairs": [
            [[42.0, 306.0], [18.0, 348.0], [-6.0, 383.0]],
            [[132.0, 355.0], [86.0, 378.0], [2.0, 390.0]],
        ],
        "retainingArcs": [
            # Curved stone retaining wall north of Library flank facing lower Cultural Hill slope
            [[14.0, 304.0], [34.0, 312.0], [58.0, 317.0], [84.0, 317.0], [110.0, 312.0], [132.0, 302.0]],
            # Lower west flank curved retaining wall hugging mountain trail above Mirror Lake NW
            [[-122.0, 268.0], [-116.0, 290.0], [-102.0, 312.0], [-82.0, 330.0], [-56.0, 342.0]],
        ],
    }

    cable_bridge = {
        "name": "平安大道斜拉桥",
        "west": [-940.0, -598.0], "east": [-580.0, -548.0],
        "width": 36.0, "deck_z": 4.2,
        "pylons": [{"x": -754.0, "y": -553.0, "height": 48.0}, {"x": -746.0, "y": -599.0, "height": 48.0}],
    }

    # --- SPORTS & GROUND FACILITIES ---
    track_poly = clean_ring(way_pts(545129417))
    tx0, tx1, ty0, ty1 = bbox(track_poly)
    # 8 tennis courts (2x4 inside [533, 14, 585, 150]), mini-soccer, 4 basketball courts (2x2)
    tennis_courts = []
    for col_i, (cx0, cx1) in enumerate(((535.0, 558.0), (561.0, 584.0))):
        for row_i in range(4):
            ry0 = 16.0 + row_i * 33.5
            tennis_courts.append([cx0, round(ry0, 1), cx1, round(ry0 + 30.5, 1)])
    basketball_courts = []
    for col_i, (cx0, cx1) in enumerate(((535.0, 558.0), (561.0, 584.0))):
        for row_i in range(2):
            ry0 = -154.0 + row_i * 22.0
            basketball_courts.append([cx0, round(ry0, 1), cx1, round(ry0 + 19.0, 1)])

    sports = {
        "track": {
            "name": "田径场",
            "cx": round((tx0 + tx1) / 2, 2),
            "cy": round((ty0 + ty1) / 2, 2),
            "width": round(tx1 - tx0, 2),
            "length": round(ty1 - ty0, 2),
            "straight": 84.0,
            "radius": 47.0,
            "grandstand": [136.0, 360.0, 152.0, 464.0],
            "poly": [[round(p[0], 2), round(p[1], 2)] for p in track_poly],
        },
        "east_courts": [
            {"id": "tennis_bank", "sport": "tennis_teal", "rect": [532.0, 12.0, 586.0, 152.0], "subcourts": tennis_courts},
            {"id": "mini_soccer", "sport": "soccer_turf", "rect": [532.0, -96.0, 586.0, 10.0]},
            {"id": "basketball_bank", "sport": "basketball_blue", "rect": [532.0, -158.0, 586.0, -110.0], "subcourts": basketball_courts},
        ],
    }

    # --- 4-TIER VEHICULAR ROADS (RECOVERING ALL 73 IN-CAMPUS OSM WAYS!) ---
    CAMPUS_MAIN_IDS = {
        968045225, 968045226, 968045227, 968045228, 968045229,
        968045243, 968045244, 968045245, 968045246, 968045247, 968045248, 968045249,
        968045250, 968045251, 1183688790, 1183688792, 1183688793, 1183688794,
    }
    ARTERIAL_TYPES = {"trunk", "primary", "secondary", "motorway", "motorway_link"}
    ROAD_TIERS = {
        "motorway": ("arterial", 20.0), "motorway_link": ("arterial", 12.0),
        "trunk": ("arterial", 18.0), "primary": ("arterial", 16.0), "secondary": ("arterial", 14.5),
        "tertiary": ("campus_main", 11.0), "residential": ("campus_main", 9.5),
        "unclassified": ("campus_main", 9.0), "living_street": ("campus_lane", 7.0),
    }

    roads = []
    footways = []

    for wid, w in sorted(ways.items()):
        t = w.get("tags", {})
        ht = t.get("highway")
        if not ht:
            continue
        pts = way_pts(wid)
        if len(pts) < 2:
            continue
        chains = clip_polyline_rect(pts, -1420.0, 950.0, -1000.0, 1000.0)
        if not chains:
            continue
        if ht in ("footway", "path"):
            if not any(-1000.0 <= p[0] <= 660.0 and -620.0 <= p[1] <= 680.0 for ch in chains for p in ch):
                continue
            for ch in chains:
                simp = dp_simplify(ch, eps=1.6)
                if len(simp) >= 2:
                    footways.append({"id": wid, "kind": "osm_" + ht, "width": 2.8, "pts": [[round(p[0], 1), round(p[1], 1)] for p in simp]})
        elif ht == "service":
            if t.get("service") == "parking_aisle":
                tier, width = "parking_aisle", 4.8
            elif wid in CAMPUS_MAIN_IDS:
                tier, width = "campus_main", 8.8
            else:
                tier, width = "campus_lane", 6.2
            for ch in chains:
                simp = dp_simplify(ch, eps=1.6)
                if len(simp) >= 2:
                    roads.append({"id": wid, "type": ht, "tier": tier, "name": t.get("name", ""), "width": width, "pts": [[round(p[0], 1), round(p[1], 1)] for p in simp]})
        elif ht in ROAD_TIERS:
            tier, width = ROAD_TIERS[ht]
            for ch in chains:
                if not any(-1420.0 <= p[0] <= 920.0 and -1000.0 <= p[1] <= 1000.0 for p in ch):
                    continue
                simp = dp_simplify(ch, eps=1.6)
                if len(simp) >= 2:
                    roads.append({"id": wid, "type": ht, "tier": tier, "name": t.get("name", ""), "width": width, "pts": [[round(p[0], 1), round(p[1], 1)] for p in simp]})

    # Elevated viaducts / river bridges (bridge=yes or layer=1 arterial/river crossings)
    # Skip 524620479 & 524620511 (Ping'an Ave bridge over Longzi Lake) since hero cableBridge renders it.
    VIADUCT_SKIP_IDS = {524620479, 524620511}
    VIADUCT_TYPES = {"trunk", "motorway", "trunk_link", "motorway_link", "secondary", "tertiary"}
    viaducts = []
    for wid, w in sorted(ways.items()):
        if wid in VIADUCT_SKIP_IDS:
            continue
        t = w.get("tags", {})
        ht = t.get("highway")
        if ht not in VIADUCT_TYPES:
            continue
        is_elev = (t.get("bridge") == "yes") or (str(t.get("layer", "")) in ("1", "2"))
        if not is_elev:
            continue
        pts = way_pts(wid)
        chains = clip_polyline_rect(pts, -1420.0, 950.0, -1000.0, 1000.0)
        for ch in chains:
            if len(ch) < 2:
                continue
            seg_len = sum(math.hypot(ch[i + 1][0] - ch[i][0], ch[i + 1][1] - ch[i][1]) for i in range(len(ch) - 1))
            if seg_len < 12.0:
                continue
            simp = dp_simplify(ch, eps=1.2)
            rpts = [[round(p[0], 1), round(p[1], 1)] for p in simp]
            if ht in ("trunk", "motorway"):
                width = 14.0 if t.get("oneway") == "yes" else 20.0
                deck_z = 7.5
            elif ht in ("trunk_link", "motorway_link"):
                width = 12.0
                deck_z = 7.5
            else:
                width = 12.0
                deck_z = 3.8
            vname = t.get("name", "") or ("河道跨桥" if ht == "tertiary" else f"{ht}_viaduct")
            viaducts.append({
                "id": wid,
                "name": vname,
                "highway": ht,
                "pts": rpts,
                "width": width,
                "deck_z": deck_z,
                "pier_spacing": 32.0,
            })

    # Add curated pedestrian-only walkways & trails (distinct pale-stone pavers!)
    curated_footways = [
        # Central Axis Twin Ceremonial Promenades (clear of twin South Gate lanes & central avenue sidewalks!)
        {"id": 910001, "kind": "promenade", "width": 3.2, "pts": [[61.0, -310.0], [61.0, 48.0]]},
        {"id": 910002, "kind": "promenade", "width": 3.2, "pts": [[86.5, -310.0], [86.5, 48.0]]},
        {"id": 910015, "kind": "promenade", "width": 3.0, "pts": [[53.5, -396.0], [53.5, -316.0]]},
        {"id": 910016, "kind": "promenade", "width": 3.0, "pts": [[92.5, -396.0], [92.5, -316.0]]},
        # Central Park natural curving S-trails between 第一实验楼 & 行政综合楼 (matches photo-7.jpg!)
        {"id": 910003, "kind": "park_trail", "width": 2.8, "pts": [[-174.0, -186.0], [-148.0, -152.0], [-126.0, -118.0], [-106.0, -88.0], [-98.0, -44.0], [-86.0, -6.0], [-77.0, 18.0]]},
        {"id": 910004, "kind": "park_trail", "width": 2.6, "pts": [[-18.0, -186.0], [6.0, -152.0], [2.0, -108.0], [18.0, -68.0], [28.0, -24.0], [16.0, 16.0]]},
        {"id": 910005, "kind": "park_trail", "width": 2.6, "pts": [[-106.0, -88.0], [-62.0, -82.0], [-18.0, -76.0], [18.0, -68.0], [59.0, -68.0]]},
        {"id": 910006, "kind": "park_trail", "width": 2.5, "pts": [[-106.0, -88.0], [-108.0, -138.0], [-115.0, -186.0]]},
        # Mirror Lake waterfront promenade hugging south & east/west dry granite banks
        {"id": 910007, "kind": "waterfront", "width": 3.8, "pts": [[24.0, 79.0], [126.0, 79.0], [126.5, 148.0], [142.0, 154.0], [218.0, 154.0], [250.0, 160.0], [263.0, 195.0], [253.0, 238.0]]},
        {"id": 910008, "kind": "waterfront", "width": 3.4, "pts": [[18.5, 81.0], [18.5, 159.5], [-20.0, 159.5], [-60.0, 164.0], [-69.5, 196.0], [-64.5, 224.0]]},
        # Blue Reflecting Canal twin stone walkways
        {"id": 910009, "kind": "waterfront", "width": 3.4, "pts": [[94.5, -155.0], [94.5, 16.0]]},
        {"id": 910010, "kind": "waterfront", "width": 3.4, "pts": [[126.5, -155.0], [126.5, 16.0]]},
        # Cultural Hill winding stone mountain trails climbing behind Library
        {"id": 910012, "kind": "hill_trail", "width": 2.6, "pts": [[-140.0, 225.0], [-134.0, 282.0], [-115.0, 344.0], [-62.0, 382.0], [0.0, 392.0], [65.0, 384.0], [122.0, 358.0], [168.0, 316.0], [202.0, 268.0]]},
        {"id": 910013, "kind": "hill_trail", "width": 2.4, "pts": [[-110.0, 290.0], [-65.0, 336.0], [12.0, 346.0], [82.0, 338.0], [136.0, 304.0]]},
        # Longzi Lake east shoreline promenade parallel to boardwalk
        {"id": 910014, "kind": "waterfront", "width": 3.6, "pts": [[-592.0, -490.0], [-592.0, 120.0]]},
        # East Dormitory Courtyard Garden Walks connecting gatehouses to wings & X=423 boulevard
        {"id": 910020, "kind": "courtyard_walk", "width": 2.8, "pts": [[354.0, 322.0], [420.0, 322.0]]},
        {"id": 910021, "kind": "courtyard_walk", "width": 2.8, "pts": [[354.0, 269.0], [420.0, 269.0]]},
        {"id": 910022, "kind": "courtyard_walk", "width": 2.8, "pts": [[353.0, 116.5], [420.0, 116.5]]},
        {"id": 910023, "kind": "courtyard_walk", "width": 2.8, "pts": [[354.0, 8.0], [420.0, 8.0]]},
        {"id": 910024, "kind": "courtyard_walk", "width": 2.8, "pts": [[353.0, -135.0], [420.0, -135.0]]},
        {"id": 910025, "kind": "courtyard_walk", "width": 2.8, "pts": [[426.0, 220.0], [490.0, 220.0]]},
        {"id": 910026, "kind": "courtyard_walk", "width": 2.8, "pts": [[426.0, 118.5], [491.0, 118.5]]},
        {"id": 910027, "kind": "courtyard_walk", "width": 2.8, "pts": [[426.0, 65.0], [490.0, 65.0]]},
        {"id": 910028, "kind": "courtyard_walk", "width": 2.8, "pts": [[426.0, -133.0], [491.0, -133.0]]},
    ]
    footways.extend(curated_footways)

    # Trimmed formal patterned granite plazas (subtle organic clearing in Central Park!)
    plazas = [
        {"name": "南门迎宾广场", "rect": [36.0, -456.0, 110.0, -396.0]},
        {"name": "镜湖南侧中央广场", "rect": [16.0, 48.0, 134.0, 82.0]},
        {"name": "中心公园园中广场", "rect": [-118.0, -98.0, -94.0, -78.0]},
        {"name": "行政楼南广场", "rect": [-152.0, 16.0, 4.0, 32.0]},
        {"name": "第一实验楼南广场", "rect": [-185.0, -306.0, -63.0, -289.0]},
        {"name": "第一实验楼北广场", "rect": [-185.0, -206.0, -63.0, -190.0]},
        {"name": "繁塔楼西轴广场", "rect": [129.0, -162.0, 150.0, 120.0]},
        {"name": "繁塔西水渠南台", "rect": [96.0, -168.0, 126.0, -142.0]},
        {"name": "英林讲堂前广场", "rect": [-46.0, 424.0, 52.0, 485.0]},
        {"name": "创新大厦西阶梯广场", "rect": [400.0, -324.0, 438.0, -220.0]},
        {"name": "南苑第一餐厅门前广场", "rect": [428.0, -80.0, 464.0, -29.0]},
        {"name": "第二餐厅东广场", "rect": [404.7, 173.5, 418.5, 212.2]},
    ]

    # Real parking lots: keep 4 curated lots and recover ALL non-overlapping OSM amenity=parking lots inside [-600..600, -500..620]
    parking_lots = [
        {"name": "英林讲堂东侧停车场", "rect": [56.0, 422.0, 148.0, 558.0], "bays": 4},
        {"name": "东区公寓西侧停车场", "osmId": 968054839, "rect": [334.0, -82.0, 406.0, -42.0], "bays": 3},
        {"name": "第一实验楼西停车场", "osmId": 968054833, "rect": [-480.0, -189.0, -268.0, -162.0], "bays": 2},
        {"name": "西区北停车场A", "osmId": 968054835, "rect": [-266.0, 358.0, -232.0, 446.0], "bays": 2},
    ]
    west_pk_idx = 0
    for wid, w in sorted(ways.items()):
        t = w.get("tags", {})
        if t.get("amenity") != "parking":
            continue
        pts = clean_ring(way_pts(wid))
        if len(pts) < 3:
            continue
        x0, x1, y0, y1 = bbox(pts)
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        if not (-600.0 <= cx <= 600.0 and -500.0 <= cy <= 620.0):
            continue
        cand_rect = [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]
        if any(pk.get("osmId") == wid or rects_overlap(cand_rect, pk["rect"], pad=-2.0) for pk in parking_lots):
            continue
        west_pk_idx += 1
        short_dim = min(x1 - x0, y1 - y0)
        bays = max(1, min(4, int(round(short_dim / 12.5))))
        p_name = t.get("name", "") or f"西生活区停车场_{west_pk_idx}"
        parking_lots.append({"name": p_name, "osmId": wid, "rect": cand_rect, "bays": bays})

    # Road intersections among arterial & campus_main roads inside [-620..620, -490..640]
    junc_roads = [r for r in roads if r["tier"] in ("arterial", "campus_main")]
    raw_hits = []
    for i in range(len(junc_roads)):
        r1 = junc_roads[i]
        p1 = r1["pts"]
        for j in range(i + 1, len(junc_roads)):
            r2 = junc_roads[j]
            if r1["id"] == r2["id"]:
                continue
            p2 = r2["pts"]
            # Quick bbox reject
            b1 = bbox(p1)
            b2 = bbox(p2)
            if b1[1] + 10.0 < b2[0] or b2[1] + 10.0 < b1[0] or b1[3] + 10.0 < b2[2] or b2[3] + 10.0 < b1[2]:
                continue
            found_pts = []
            for a_i in range(len(p1) - 1):
                a, b = p1[a_i], p1[a_i + 1]
                for b_i in range(len(p2) - 1):
                    c, d = p2[b_i], p2[b_i + 1]
                    ix = seg_seg_intersection(a, b, c, d)
                    if ix is not None:
                        found_pts.append(ix)
            if not found_pts:
                # Check near-miss vertices/segments within 10 m
                best_d = 10.01
                best_pt = None
                for v in p1:
                    for b_i in range(len(p2) - 1):
                        dist = point_to_seg_dist(v[0], v[1], p2[b_i][0], p2[b_i][1], p2[b_i + 1][0], p2[b_i + 1][1])
                        if dist < best_d:
                            best_d = dist
                            best_pt = v
                for v in p2:
                    for a_i in range(len(p1) - 1):
                        dist = point_to_seg_dist(v[0], v[1], p1[a_i][0], p1[a_i][1], p1[a_i + 1][0], p1[a_i + 1][1])
                        if dist < best_d:
                            best_d = dist
                            best_pt = v
                if best_pt is not None:
                    found_pts.append(best_pt)
            for hp in found_pts:
                if -620.0 <= hp[0] <= 620.0 and -490.0 <= hp[1] <= 640.0:
                    has_main = (r1["tier"] == "campus_main") or (r2["tier"] == "campus_main")
                    max_w = max(r1["width"], r2["width"])
                    raw_hits.append((hp[0], hp[1], has_main, max_w, {r1["id"], r2["id"]}))

    # Cluster nearby hits (<=10m) then deduplicate to >=28m spacing
    clusters = []
    for hx, hy, has_main, max_w, rids in raw_hits:
        merged = False
        for cl in clusters:
            if math.hypot(hx - cl["x"], hy - cl["y"]) <= 10.0:
                n_prev = cl["n"]
                cl["x"] = (cl["x"] * n_prev + hx) / (n_prev + 1)
                cl["y"] = (cl["y"] * n_prev + hy) / (n_prev + 1)
                cl["n"] = n_prev + 1
                cl["crosswalk"] = cl["crosswalk"] or has_main
                cl["max_w"] = max(cl["max_w"], max_w)
                cl["rids"].update(rids)
                merged = True
                break
        if not merged:
            clusters.append({"x": hx, "y": hy, "n": 1, "crosswalk": has_main, "max_w": max_w, "rids": set(rids)})

    clusters.sort(key=lambda c: (not c["crosswalk"], -len(c["rids"]), -c["max_w"]))
    intersections = []
    for cl in clusters:
        if any(math.hypot(cl["x"] - it["x"], cl["y"] - it["y"]) < 28.0 for it in intersections):
            continue
        rad = max(7.5, min(12.5, round(cl["max_w"] * 0.72, 1)))
        intersections.append({
            "x": round(cl["x"], 1),
            "y": round(cl["y"], 1),
            "r": rad,
            "crosswalk": bool(cl["crosswalk"]),
        })

    # Low clipped boxwood hedge borders (artificial Central Axis straight hedges removed per photo-7.jpg!)
    hedges = [
        # Mirror Lake South Square side planters
        [17.0, 50.0, 18.6, 79.0], [131.4, 50.0, 133.0, 79.0],
        # Admin forecourt
        [-148.0, 14.5, -100.0, 16.0], [-52.0, 14.5, 2.0, 16.0],
        # Dorm courtyard edge hedges
        [356.0, 307.0, 386.0, 308.4], [356.0, 335.5, 386.0, 336.9],
        [356.0, 255.0, 386.0, 256.4], [356.0, 281.5, 386.0, 282.9],
        [355.0, 101.0, 386.0, 102.4], [355.0, 130.5, 386.0, 131.9],
        [356.0, -7.0, 386.0, -5.6], [356.0, 21.5, 386.0, 22.9],
        [355.0, -150.0, 386.0, -148.6], [355.0, -121.5, 386.0, -120.1],
        [456.0, 204.0, 486.0, 205.4], [456.0, 233.5, 486.0, 234.9],
        [457.0, 102.0, 487.0, 103.4], [457.0, 131.5, 487.0, 132.9],
        [457.0, 51.0, 486.0, 52.4], [457.0, 79.5, 486.0, 80.9],
        [457.0, -150.0, 487.0, -148.6], [457.0, -120.5, 487.0, -119.1],
    ]

    # v5 calibrated ground features from photo-1,2,3,7
    south_gate_oval = {"cx": 72.8, "cy": -358.0, "rx": 9.5, "ry": 34.0}
    fanta_south_meadow = [146.0, -298.0, 298.0, -172.0]
    mirror_lake_balustrade = [
        # South bank facing Library + East quay edge wrapping mirror lake
        [[32.0, 82.0], [112.0, 82.0], [112.0, 105.0], [122.0, 105.0], [122.0, 148.0], [140.0, 157.0], [218.0, 158.0], [244.0, 162.0]],
        # West quay edge wrapping in front of Admin east wing
        [[32.0, 82.0], [32.0, 105.0], [22.0, 105.0], [22.0, 152.0], [14.0, 166.0], [-20.0, 164.0], [-56.0, 167.0], [-64.0, 186.0], [-65.0, 214.0]],
        # Fanta Blue Reflecting Canal twin balustrade walls
        [[98.0, -142.0], [98.0, 8.0]],
        [[123.0, -142.0], [123.0, 8.0]],
    ]

    # v6 white-pier wrought-iron perimeter fence segments flanking South Gate frontage
    # Keep clear of South Gate plaza [36..110], South Lake (y>=-416), 平安大道, and east service gate (x~214..228)
    perimeter_fences = [
        [[-210.0, -436.0], [36.0, -436.0]],
        [[110.0, -436.0], [206.0, -424.0]],
        [[230.0, -421.0], [415.0, -397.5]],
    ]

    # --- COLLISION EXCLUSION HELPERS (uses exact wings so dorm courtyards stay open!) ---
    exact_bld_rects = []
    for w in east_district["dormWings"]:
        exact_bld_rects.append(w["rect"])
    for g in east_district["gatehouses"]:
        exact_bld_rects.append(g["rect"])
    exact_bld_rects.extend([
        east_district["canteen1"]["northBlock"],
        east_district["canteen1"]["seBlock"],
        east_district["canteen2"]["mainBlock"],
        east_district["bathhouse"]["rect"],
        east_district["logistics"]["rect"],
    ])
    for k, hspec in hero_landmarks.items():
        exact_bld_rects.append(hspec["bbox"])

    skip_ids = DORM_COURTYARDS | COURTYARD_PAVILIONS | {
        574091416, 1079770647, 1079770660,
        574091419, 1079679065, 1079679066, 1079679067, 574091418, 574091420,
        545129412, 545129413, 545129414, 1079770663, 1079770664, 574392449,
        1079679064, 1079770665,
    }
    other_bld_rects = [b["bbox"] for b in buildings if b["id"] not in skip_ids]
    lib_t = hero_landmarks["library_palace"]["terrace"]

    def inside_any_building(x, y, pad=3.5):
        for x0, y0, x1, y1 in exact_bld_rects:
            if (x0 - pad) <= x <= (x1 + pad) and (y0 - pad) <= y <= (y1 + pad):
                return True
        if ((x - lib_t["cx"]) / (lib_t["rx"] + 3.5)) ** 2 + ((y - lib_t["cy"]) / (lib_t["ry"] + 3.5)) ** 2 <= 1.0 and y <= 246:
            return True
        for x0, y0, x1, y1 in other_bld_rects:
            if (x0 - pad) <= x <= (x1 + pad) and (y0 - pad) <= y <= (y1 + pad):
                return True
        return False

    def inside_any_water(x, y, pad=2.5):
        for wt in waters:
            bx0, bx1, by0, by1 = bbox(wt["poly"])
            if (bx0 - pad) <= x <= (bx1 + pad) and (by0 - pad) <= y <= (by1 + pad):
                if pip(x, y, wt["poly"]):
                    on_isl = any(pip(x, y, isl) for isl in wt.get("islands", []))
                    if not on_isl:
                        return True
                elif pad > 0:
                    poly = wt["poly"]
                    for i in range(len(poly)):
                        a, b = poly[i], poly[(i + 1) % len(poly)]
                        if point_to_seg_dist(x, y, a[0], a[1], b[0], b[1]) < pad:
                            return True
        return False

    def inside_sports_or_parking(x, y, pad=3.0):
        if (tx0 - pad - 16) <= x <= (tx1 + pad) and (ty0 - pad) <= y <= (ty1 + pad):
            return True
        for c in sports["east_courts"]:
            x0, y0, x1, y1 = c["rect"]
            if (x0 - pad) <= x <= (x1 + pad) and (y0 - pad) <= y <= (y1 + pad):
                return True
        for pk in parking_lots:
            x0, y0, x1, y1 = pk["rect"]
            if (x0 - 1.5) <= x <= (x1 + 1.5) and (y0 - 1.5) <= y <= (y1 + 1.5):
                return True
        return False

    def on_road_or_footway(x, y, extra=1.5):
        for r in roads:
            if r["tier"] == "arterial":
                continue
            hw = r["width"] * 0.5 + (2.4 if r["tier"] == "campus_main" else 0.6) + extra
            pts = r["pts"]
            for i in range(len(pts) - 1):
                if point_to_seg_dist(x, y, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) < hw:
                    return True
        for fw in footways:
            if fw["kind"] == "hill_trail":
                continue
            hw = fw["width"] * 0.5 + 1.2
            pts = fw["pts"]
            for i in range(len(pts) - 1):
                if point_to_seg_dist(x, y, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) < hw:
                    return True
        return False

    def on_plaza(x, y):
        for pl in plazas:
            x0, y0, x1, y1 = pl["rect"]
            if x0 <= x <= x1 and y0 <= y <= y1:
                return True
        return False

    # --- v6 GROUND PARCELS (verified clear of water/roads/buildings) ---
    def rect_touches_water(rc, pad=0.6):
        x0, y0, x1, y1 = rc
        mx, my = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        for px_t, py_t in (
            (x0, y0), (x1, y0), (x1, y1), (x0, y1),
            (mx, y0), (mx, y1), (x0, my), (x1, my), (mx, my),
        ):
            if inside_any_water(px_t, py_t, pad=pad):
                return True
        return False

    # 1. Building aprons (+2.4 m stone plinth pads)
    building_aprons = []
    seen_apron_keys = set()

    def add_apron(rect, pad=2.4):
        rc = [round(rect[0] - pad, 1), round(rect[1] - pad, 1), round(rect[2] + pad, 1), round(rect[3] + pad, 1)]
        key = (round(rc[0]), round(rc[1]), round(rc[2]), round(rc[3]))
        if key in seen_apron_keys:
            return
        if rect_touches_water(rc, pad=0.6):
            return
        seen_apron_keys.add(key)
        building_aprons.append(rc)

    for _, hspec in hero_landmarks.items():
        add_apron(hspec["bbox"], pad=2.4)
    for dw in east_district["dormWings"]:
        add_apron(dw["rect"], pad=2.4)
    for gh in east_district["gatehouses"]:
        add_apron(gh["rect"], pad=2.4)
    add_apron(east_district["canteen1"]["northBlock"], pad=2.4)
    add_apron(east_district["canteen1"]["seBlock"], pad=2.4)
    add_apron(east_district["canteen2"]["mainBlock"], pad=2.4)
    add_apron(east_district["bathhouse"]["rect"], pad=2.4)
    add_apron(east_district["logistics"]["rect"], pad=2.4)
    for b in buildings:
        if b["style"] in ("nw_academic", "living_block"):
            add_apron(b["bbox"], pad=2.4)

    # 2. Avenue medians (carved cleanly clear of asphalt roads, South Gate oval, canal, plazas, buildings, water)
    def sample_blocked_for_median(x, y):
        if inside_any_water(x, y, pad=2.0):
            return True
        if inside_any_building(x, y, pad=1.2):
            return True
        if inside_sports_or_parking(x, y, pad=1.0):
            return True
        if on_plaza(x, y):
            return True
        # South Gate central oval
        sg = south_gate_oval
        if ((x - sg["cx"]) / (sg["rx"] + 1.5)) ** 2 + ((y - sg["cy"]) / (sg["ry"] + 1.5)) ** 2 <= 1.0:
            return True
        for r in roads:
            hw = r["width"] * 0.5 + 0.8
            pts = r["pts"]
            for i in range(len(pts) - 1):
                if point_to_seg_dist(x, y, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) < hw:
                    return True
        return False

    def carve_vertical_median(x0, x1, y0, y1, step=2.0, min_len=14.0):
        out = []
        mx = (x0 + x1) * 0.5
        cur_start = None
        y = y0
        while y <= y1 + 1e-6:
            blocked = (
                sample_blocked_for_median(x0, y)
                or sample_blocked_for_median(mx, y)
                or sample_blocked_for_median(x1, y)
            )
            if not blocked:
                if cur_start is None:
                    cur_start = y
            else:
                if cur_start is not None:
                    seg_end = y - step
                    if seg_end - cur_start >= min_len:
                        out.append([round(x0, 1), round(cur_start + 1.0, 1), round(x1, 1), round(seg_end - 1.0, 1)])
                    cur_start = None
            y += step
        if cur_start is not None and (y1 - cur_start) >= min_len:
            out.append([round(x0, 1), round(cur_start + 1.0, 1), round(x1, 1), round(y1 - 1.0, 1)])
        return out

    def carve_horizontal_median(x0, x1, y0, y1, step=2.0, min_len=14.0):
        out = []
        my = (y0 + y1) * 0.5
        cur_start = None
        x = x0
        while x <= x1 + 1e-6:
            blocked = (
                sample_blocked_for_median(x, y0)
                or sample_blocked_for_median(x, my)
                or sample_blocked_for_median(x, y1)
            )
            if not blocked:
                if cur_start is None:
                    cur_start = x
            else:
                if cur_start is not None:
                    seg_end = x - step
                    if seg_end - cur_start >= min_len:
                        out.append([round(cur_start + 1.0, 1), round(y0, 1), round(seg_end - 1.0, 1), round(y1, 1)])
                    cur_start = None
            x += step
        if cur_start is not None and (x1 - cur_start) >= min_len:
            out.append([round(cur_start + 1.0, 1), round(y0, 1), round(x1 - 1.0, 1), round(y1, 1)])
        return out

    avenue_medians = []
    # Central Axis inner & outer green lawn strips (clear of twin promenades, canal & cross roads)
    avenue_medians.extend(carve_vertical_median(56.2, 59.0, -392.0, 44.0))
    avenue_medians.extend(carve_vertical_median(88.5, 91.3, -392.0, 44.0))
    avenue_medians.extend(carve_vertical_median(38.0, 51.5, -392.0, 44.0))
    avenue_medians.extend(carve_vertical_median(94.5, 108.0, -392.0, -190.0))
    # East Dorm Blvd lawn strips (shifted subtly outside asphalt [418..429], clear of Canteen 1/2 forecourts)
    avenue_medians.extend(carve_vertical_median(414.2, 417.0, -192.0, 358.0))
    avenue_medians.extend(carve_vertical_median(429.8, 432.6, -192.0, 358.0))
    # 求是南路 flanking green strips (north & south sides)
    avenue_medians.extend(carve_horizontal_median(-230.0, 310.0, -312.5, -309.2))
    avenue_medians.extend(carve_horizontal_median(-230.0, 310.0, -326.0, -322.5))

    # 3. Park mounds (6 organic rolling lawn mounds) & 2 circular stone restPads
    park_mounds = [
        [-162.0, -52.0, 22.0, 18.0, 0.72],   # Central Park west meadow
        [-58.0, -138.0, 24.0, 18.0, 0.68],   # Central Park SE meadow
        [-44.0, -34.0, 25.0, 19.0, 0.82],    # Central Park north-central hillock
        [-172.0, -104.0, 16.0, 16.0, 0.60],  # Central Park SW grove mound
        [-186.0, -334.0, 15.0, 9.0, 0.45],   # South Lake Garden NW lawn mound
        [-64.0, -427.0, 18.0, 6.5, 0.42],    # South Lake Garden south bank berm
    ]
    rest_pads = [
        {"cx": -60.0, "cy": -80.0, "r": 5.8, "benches": 4, "zone": "central_park"},
        {"cx": 21.0, "cy": -382.0, "r": 5.2, "benches": 4, "zone": "south_lake_garden"},
    ]

    # 4. West 18F living district landscaped courtyards + internal walkway polylines
    west_towers = [b for b in buildings if b["style"] == "living_block"]
    west_lawns = []
    west_walks = []

    def rect_clear_west(rc):
        x0, y0, x1, y1 = rc
        if x0 < -555.0 or x1 > -210.0 or y0 < -160.0 or y1 > 445.0:
            return False
        for b in west_towers:
            if rects_overlap(rc, b["bbox"], pad=2.5):
                return False
        for pk in parking_lots:
            if rects_overlap(rc, pk["rect"], pad=2.0):
                return False
        mx, my = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        for sx, sy in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (mx, my), (mx, y0), (mx, y1)):
            if inside_any_water(sx, sy, pad=2.0) or inside_any_building(sx, sy, pad=2.5):
                return False
            for r in roads:
                hw = r["width"] * 0.5 + 1.4
                pts = r["pts"]
                for i in range(len(pts) - 1):
                    if point_to_seg_dist(sx, sy, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) < hw:
                        return False
        return True

    for i in range(len(west_towers)):
        a = west_towers[i]["bbox"]
        for j in range(len(west_towers)):
            if i == j:
                continue
            b = west_towers[j]["bbox"]
            if b[1] <= a[3]:
                continue
            gap = b[1] - a[3]
            if not (18.0 <= gap <= 68.0):
                continue
            ox0 = max(a[0], b[0])
            ox1 = min(a[2], b[2])
            if ox1 - ox0 < 24.0:
                continue
            # Ensure no third tower sits directly between a and b
            mid_rect = [ox0 + 4.0, a[3] + 3.5, ox1 - 4.0, b[1] - 3.5]
            if any(rects_overlap(mid_rect, c["bbox"], pad=2.0) for k, c in enumerate(west_towers) if k not in (i, j)):
                continue
            if mid_rect[2] - mid_rect[0] < 18.0 or mid_rect[3] - mid_rect[1] < 10.0:
                continue
            if any(rects_overlap(mid_rect, ex, pad=-1.0) for ex in west_lawns):
                continue
            if not rect_clear_west(mid_rect):
                continue
            rc_round = [round(v, 1) for v in mid_rect]
            west_lawns.append(rc_round)
            ym = round((rc_round[1] + rc_round[3]) * 0.5, 1)
            west_walks.append([[round(rc_round[0] - 2.0, 1), ym], [round(rc_round[2] + 2.0, 1), ym]])

    # 5. NW Academic courtyard plaza rects & inset lawn beds (clear of missing_nw_specs buildings)
    nw_blds = [b["bbox"] for b in buildings if b["style"] == "nw_academic"]
    nw_plaza_cands = [
        [-230.0, 573.5, -74.0, 605.5],
        [-152.5, 488.0, -138.5, 626.0],
        [-230.0, 513.5, -157.0, 547.5],
    ]
    nw_lawn_cands = [
        [-218.0, 578.5, -162.0, 600.5],
        [-130.0, 578.5, -80.0, 600.5],
        [-218.0, 518.5, -166.0, 542.5],
    ]
    nw_courtyard = {
        "plazaRects": [rc for rc in nw_plaza_cands if not any(rects_overlap(rc, bb, pad=1.0) for bb in nw_blds)],
        "lawnBeds": [rc for rc in nw_lawn_cands if not any(rects_overlap(rc, bb, pad=1.0) for bb in nw_blds)],
    }

    ground_parcels = {
        "buildingAprons": building_aprons,
        "avenueMedians": avenue_medians,
        "parkMounds": park_mounds,
        "restPads": rest_pads,
        "westCourtyards": {"lawns": west_lawns, "walkways": west_walks},
        "nwCourtyard": nw_courtyard,
    }

    # --- SATELLITE-CANOPY-DRIVEN + AVENUE-ORDERED TREE PLACEMENT ---
    rng = random.Random(20261224)
    trees = []
    # Spatial hash grid (cell 8m) for ultra-fast collision avoidance across ~2200 trees
    grid = {}

    def too_close(x, y, min_d):
        cx_g, cy_g = int(x // 8), int(y // 8)
        m2 = min_d * min_d
        for gx in (cx_g - 1, cx_g, cx_g + 1):
            for gy in (cy_g - 1, cy_g, cy_g + 1):
                for tx, ty in grid.get((gx, gy), ()):
                    if (x - tx) ** 2 + (y - ty) ** 2 < m2:
                        return True
        return False

    def add_tree(x, y, sc, kind, min_d=6.2, skip_road=False, skip_plaza=False, bld_pad=3.2):
        if not (-645 <= x <= 615 and -505 <= y <= 650):
            return False
        if inside_any_building(x, y, pad=bld_pad):
            return False
        if inside_any_water(x, y, pad=2.0):
            return False
        if inside_sports_or_parking(x, y, pad=2.5):
            return False
        if not skip_road and on_road_or_footway(x, y, extra=0.6):
            return False
        if not skip_plaza and on_plaza(x, y):
            return False
        if too_close(x, y, min_d):
            return False
        trees.append([round(x, 1), round(y, 1), round(sc, 2), kind])
        grid.setdefault((int(x // 8), int(y // 8)), []).append((x, y))
        return True

    # 1. Tight lush double-avenue London Plane rows (calibrated to photo-7.jpg aerial canopy!)
    avenues = [
        ([[74, -392], [74, 42]], 11.2, 9.5),           # Central Axis inner avenue rows
        ([[74, -392], [74, 42]], 17.8, 10.5),          # Central Axis outer avenue rows
        ([[423.5, -200], [423.5, 365]], 7.8, 9.5),     # East Dorm Central Boulevard
        ([[524.0, -180], [524.0, 320]], 6.8, 10.5),    # East Sports / Dorm Perimeter Road
        ([[316.0, -295], [316.0, 360]], 7.2, 10.5),    # Between Fanta & East Dorms
        ([[-490, -310], [420, -310]], 8.2, 11.0),      # South Campus Axis (求是南路)
        ([[136, -172], [136, 135]], 6.2, 12.0),        # Fanta West Avenue (keep canal edge clean)
        ([[-235, -184], [315, -184]], 7.2, 11.5),      # Mid-campus E-W avenue
        ([[316, 164], [522, 164]], 7.0, 11.0),         # East Dorm mid street north of Canteen 1
        ([[316, -91], [522, -91]], 7.0, 11.0),         # East Dorm street south of Canteen 1
        # Lush border wrapping manicured emerald lawn south of 繁塔楼 (photo-7.jpg)
        ([[148, -298], [298, -298]], 3.5, 10.5),
        ([[298, -298], [298, -172]], 3.5, 10.5),
    ]
    for pts, off, pitch in avenues:
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            L = math.hypot(bx - ax, by - ay)
            nx, ny = -(by - ay) / (L or 1), (bx - ax) / (L or 1)
            cnt = max(2, int(L / pitch))
            for k in range(cnt):
                u = (k + 0.5) / cnt
                px, py = ax + (bx - ax) * u, ay + (by - ay) * u
                for sgn in (-1, 1):
                    if ax == 136 and sgn == -1:
                        continue
                    tx_a, ty_a = px + nx * sgn * off, py + ny * sgn * off
                    # Keep Fanta South Meadow interior open
                    if (fanta_south_meadow[0] + 4.0 <= tx_a <= fanta_south_meadow[2] - 4.0
                            and fanta_south_meadow[1] + 4.0 <= ty_a <= fanta_south_meadow[3] - 4.0):
                        continue
                    add_tree(tx_a, ty_a, rng.uniform(0.92, 1.24), 0 if k % 2 == 0 else 3, min_d=5.8, skip_road=True, bld_pad=2.8)

    # 2. Ordered lakeside willow belts (Longzi Lake east bank, South Lake, islands)
    for y_l in range(-485, 145, 10):
        add_tree(-598.0 + rng.uniform(-3.0, 5.0), y_l, rng.uniform(0.95, 1.32), 1, min_d=6.2, skip_road=True)
    sl_trail = offset_closed_ring(south_lake_poly, 6.5)
    for i in range(len(sl_trail) - 1):
        ax, ay = sl_trail[i]
        bx, by = sl_trail[i + 1]
        if math.hypot(bx - ax, by - ay) > 6:
            add_tree((ax + bx) * 0.5, (ay + by) * 0.5, rng.uniform(0.9, 1.25), 1, min_d=6.5)
    for _ in range(18):
        ang, rr = rng.uniform(0, 2 * math.pi), math.sqrt(rng.random()) * 11.4
        trees.append([round(192 + rr * math.cos(ang), 1), round(195 + rr * 1.25 * math.sin(ang), 1), round(rng.uniform(0.85, 1.28), 2), 1])
    for _ in range(18):
        ang, rr = rng.uniform(0, 2 * math.pi), math.sqrt(rng.random()) * 10.6
        trees.append([round(-45 + rr * math.cos(ang), 1), round(-390 + rr * 1.1 * math.sin(ang), 1), round(rng.uniform(0.85, 1.25), 2), 1])

    # 3. Small courtyard ornamental trees inside all 9 open East Dorm U-courtyards
    for x0, y0, x1, y1 in east_district["courtyardGardens"]:
        for tx in (x0 + 9.0, x1 - 9.0):
            for ty in (y0 + 7.5, y1 - 7.5):
                add_tree(tx, ty, rng.uniform(0.68, 0.88), 3, min_d=5.2, skip_road=True, bld_pad=2.2)

    # 3b. Dense seamless Cultural Hill forest blanket + ornamental autumn-accent shrubs (photo-5.jpg sand-table!)
    for rx, ry, rh, rw in cultural_hill["ridge"]:
        for _ in range(42):
            ang, rr = rng.uniform(0, 2 * math.pi), math.sqrt(rng.random()) * rw * 0.96
            hx, hy = rx + rr * math.cos(ang), ry + rr * math.sin(ang)
            kind = 4 if rng.random() < 0.08 else (2 if rng.random() < 0.36 else rng.choice([0, 3]))
            sc = rng.uniform(0.65, 0.95) if kind == 4 else rng.uniform(0.92, 1.42)
            add_tree(hx, hy, sc, kind, min_d=5.2, skip_road=True)

    # Wooded Central Park & South Lake garden ornamental autumn-accent shrubs (photo-5.jpg)
    for px_a, py_a in (
        [-138, -112], [-90, -104], [-72, -62], [-128, -58], [-152, -26], [-28, -138],
        [-12, -46], [8, -124], [-118, -326], [-72, -330], [-20, -342], [-164, -348],
    ):
        add_tree(px_a, py_a, rng.uniform(0.62, 0.88), 4, min_d=5.0, skip_road=True)

    # 4. REAL SATELLITE CANOPY DENSITY EXTRACTION!
    sat_used = False
    if Image is not None and os.path.exists(args.sat_image) and os.path.exists(args.sat_meta):
        sat = Image.open(args.sat_image).convert("RGB")
        smeta = json.load(open(args.sat_meta, "r", encoding="utf-8"))
        W, H = sat.size
        px = sat.load()
        sx0, sx1, sy0, sy1 = smeta["x_min"], smeta["x_max"], smeta["y_min"], smeta["y_max"]
        sat_used = True

        # Keep open manicured emerald meadow south of 繁塔楼 free of random trees (matches photo-7.jpg!)
        def in_open_meadow(x, y):
            return (fanta_south_meadow[0] <= x <= fanta_south_meadow[2]
                    and fanta_south_meadow[1] <= y <= fanta_south_meadow[3])

        candidates = []
        for y in range(-495, 645, 5):
            for x in range(-625, 610, 5):
                if not pip(x, y, campus_poly):
                    continue
                if in_open_meadow(x, y):
                    continue
                ix = max(2, min(W - 3, int((x - sx0) / (sx1 - sx0) * W)))
                iy = max(2, min(H - 3, int((sy1 - y) / (sy1 - sy0) * H)))
                sr = sg = sb = 0
                for dx in (-2, 0, 2):
                    for dy in (-2, 0, 2):
                        r, g, b = px[ix + dx, iy + dy]
                        sr += r; sg += g; sb += b
                mr, mg, mb = sr / 9.0, sg / 9.0, sb / 9.0
                exg = 2.0 * mg - mr - mb
                lum = 0.299 * mr + 0.587 * mg + 0.114 * mb
                is_hill = (-195 <= x <= 235 and 220 <= y <= 415)
                is_park = (-205 <= x <= 55 and -182 <= y <= 14)
                if (exg > 10.0 and 22.0 < lum < 134.0 and mg > mr + 2.0) or (is_hill and mg >= mr and lum < 110.0) or (is_park and exg > 4.0 and lum < 122.0):
                    candidates.append((exg + (18.0 if is_hill else 0.0) + (8.0 if is_park else 0.0), x + rng.uniform(-1.8, 1.8), y + rng.uniform(-1.8, 1.8), is_hill, is_park))

        candidates.sort(key=lambda item: -item[0])
        for score, cx_t, cy_t, is_hill, is_park in candidates:
            if len(trees) >= args.max_trees:
                break
            if is_park and rng.random() < 0.06:
                kind = 4
                sc = rng.uniform(0.58, 0.82)
            else:
                kind = 2 if (is_hill and rng.random() < 0.38) else (2 if rng.random() < 0.14 else rng.choice([0, 3]))
                sc = rng.uniform(0.88, 1.38) if is_hill else rng.uniform(0.76, 1.28)
            add_tree(cx_t, cy_t, sc, kind, min_d=5.2 if is_hill else (6.0 if is_park else 6.8))
    else:
        print("[v5] WARNING: satellite image missing; keeping avenue + hill forest only")

    # --- CLASSICAL STREETLAMPS & BOLLARDS ---
    lamps = []
    for r in roads:
        if r["tier"] != "campus_main":
            continue
        pts = r["pts"]
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            L = math.hypot(bx - ax, by - ay)
            if L < 30:
                continue
            nx, ny = -(by - ay) / L, (bx - ax) / L
            off = r["width"] * 0.5 + 1.4
            cnt = max(2, int(L / 42.0))
            for k in range(cnt):
                u = (k + 0.5) / cnt
                px_l, py_l = ax + (bx - ax) * u, ay + (by - ay) * u
                sgn = 1 if (k % 2 == 0) else -1
                lx, ly = px_l + nx * sgn * off, py_l + ny * sgn * off
                if not inside_any_building(lx, ly, 1.8) and not inside_any_water(lx, ly, 1.0):
                    lamps.append([round(lx, 1), round(ly, 1), 0])

    # Hero lamps framing Blue Canal, Mirror Lake Square, Admin, Exp1, South Gate, East Dorm Blvd
    hero_lamp_pts = [
        [56, -395], [92, -395], [56, -355], [92, -355], [56, -315], [92, -315],
        [-178, -304], [-124, -304], [-70, -304],
        [-125, 22], [-76, 22], [-28, 22], [28, 66], [74, 66], [116, 66],
        [94, -135], [94, -95], [94, -55], [94, -15], [94, 15],
        [128, -135], [128, -95], [128, -55], [128, -32], [128, -5], [128, 18],
        [148, -130], [148, -68], [148, -32], [148, 8], [148, 68], [148, 108],
        [418, -300], [418, -245],
        [418, -140], [429, -40], [418, 60], [429, 155], [418, 240], [429, 320],
        [-28, 466], [32, 466], [-28, 438], [32, 438],
        # Nanyuan Canteen forecourt & South Gate approach
        [434, -52], [446, -68], [454, -40], [88, -432], [58, -432],
    ]
    for lx, ly in hero_lamp_pts:
        lamps.append([round(lx, 1), round(ly, 1), 0])

    for deg in range(-165, -14, 18):
        rad = math.radians(deg)
        lamps.append([round(74.0 + 44.0 * math.cos(rad), 1), round(238.0 + 29.5 * math.sin(rad), 1), 1])
    for x_b in range(34, 114, 16):
        lamps.append([float(x_b), 80.5, 1])
    for y_b in range(-136, 10, 24):
        lamps.append([96.5, float(y_b), 1])
        lamps.append([124.5, float(y_b), 1])
    for p in south_lake_poly:
        lamps.append([round(p[0], 1), round(p[1], 1), 1])
    for y_b in range(-465, 95, 36):
        lamps.append([-588.0, float(y_b), 1])
    for fx in (tx0 - 4.0, tx1 + 4.0):
        for fy in (ty0 + 28.0, ty1 - 28.0):
            lamps.append([round(fx, 1), round(fy, 1), 2])

    uplights = [
        {"name": "第一实验楼穹顶", "x": -124.0, "y": -248.0, "z": 24.0, "radius": 100.0},
        {"name": "第二实验楼", "x": -468.0, "y": -372.0, "z": 22.0, "radius": 110.0},
        {"name": "行政综合楼穹顶", "x": -76.5, "y": 90.0, "z": 28.0, "radius": 95.0},
        {"name": "图书馆穹顶", "x": 74.0, "y": 263.0, "z": 31.0, "radius": 88.0},
        {"name": "繁塔楼C区穹顶", "x": 169.0, "y": -32.0, "z": 24.0, "radius": 90.0},
        {"name": "英林讲堂", "x": 2.5, "y": 540.0, "z": 20.0, "radius": 85.0},
        {"name": "创新大厦双塔", "x": 490.0, "y": -268.0, "z": 42.0, "radius": 120.0},
        {"name": "平安大道斜拉桥", "x": -750.0, "y": -576.0, "z": 30.0, "radius": 140.0},
        {"name": "南门", "x": 72.5, "y": -411.0, "z": 8.0, "radius": 52.0},
        {"name": "南苑第一餐厅", "x": 456.0, "y": -45.0, "z": 12.0, "radius": 65.0},
        {"name": "东区第二餐厅", "x": 385.0, "y": 192.0, "z": 12.0, "radius": 65.0},
    ]

    full_data = {
        "meta": {
            "schema": "v6",
            "name": "河南农业大学（龙子湖校区）",
            "nameEn": "Henan Agricultural University Longzihu Campus",
            "originLat": LAT0,
            "originLon": LON0,
            "source": "OSM Overpass (export + wide v6) + AWS Terrarium Z15 DEM + Open-Meteo check + Esri World Imagery Z17 canopy ref + 7 Real Campus/Sand-Table Photos",
            "waterLevelM": 0.0,
            "groundLevelM": 0.0,
            "elevationDatumAsl": 83.5,
            "satCanopyExtracted": sat_used,
            "satWallpaperUsed": False,
        },
        "elevationGrid": elevation_grid,
        "campusBoundary": [[round(p[0], 2), round(p[1], 2)] for p in campus_poly],
        "heroLandmarks": hero_landmarks,
        "eastDistrict": east_district,
        "culturalHill": cultural_hill,
        "cableBridge": cable_bridge,
        "southGateOval": south_gate_oval,
        "fantaSouthMeadow": fanta_south_meadow,
        "mirrorLakeBalustrade": mirror_lake_balustrade,
        "perimeterFences": perimeter_fences,
        "buildings": buildings,
        "waters": waters,
        "boardwalk": boardwalk_pts,
        "sports": sports,
        "plazas": plazas,
        "parkingLots": parking_lots,
        "intersections": intersections,
        "viaducts": viaducts,
        "groundParcels": ground_parcels,
        "hedges": hedges,
        "roads": roads,
        "footways": footways,
        "trees": trees,
        "lamps": lamps,
        "uplights": uplights,
    }

    with open(OUT_FULL, "w", encoding="utf-8") as f:
        json.dump(full_data, f, ensure_ascii=False, indent=2)

    compact = {
        "schema": "v6",
        "counts": {
            "buildings": len(buildings),
            "dormWings": len(east_district["dormWings"]),
            "gatehouses": len(east_district["gatehouses"]),
            "waters": len(waters),
            "viaducts": len(viaducts),
            "roads": len(roads),
            "intersections": len(intersections),
            "footways": len(footways),
            "plazas": len(plazas),
            "parkingLots": len(parking_lots),
            "buildingAprons": len(building_aprons),
            "avenueMedians": len(avenue_medians),
            "parkMounds": len(park_mounds),
            "westCourtyards": len(west_lawns),
            "trees": len(trees),
            "lamps": len(lamps),
        },
    }
    with open(OUT_COMPACT, "w", encoding="utf-8") as f:
        json.dump(compact, f, ensure_ascii=False, separators=(",", ":"))

    rt = Counter(r["tier"] for r in roads)
    cw_count = sum(1 for it in intersections if it["crosswalk"])
    print(f"[v6] Waters: {len(waters)} ({', '.join(w['id'] for w in waters)}) | Viaducts: {len(viaducts)}")
    print(f"[v6] Buildings: {len(buildings)} (inCampus={sum(1 for b in buildings if b['inCampus'])}, context={sum(1 for b in buildings if not b['inCampus'])})")
    print(f"[v6] Roads: {len(roads)} {dict(rt)} | Intersections: {len(intersections)} (crosswalks={cw_count}) | Footways: {len(footways)}")
    print(f"[v6] East Dorm wings: {len(east_district['dormWings'])} | Gatehouses: {len(east_district['gatehouses'])} | Gardens: {len(east_district['courtyardGardens'])}")
    print(f"[v6] Plazas: {len(plazas)} | ParkingLots: {len(parking_lots)} | Hedges: {len(hedges)} | Fences: {len(perimeter_fences)}")
    print(f"[v6] GroundParcels: aprons={len(building_aprons)}, medians={len(avenue_medians)}, mounds={len(park_mounds)}, restPads={len(rest_pads)}, westCourtyards={len(west_lawns)}, nwPlaza={len(nw_courtyard['plazaRects'])}/lawn={len(nw_courtyard['lawnBeds'])}")
    print(f"[v6] Trees: {len(trees)} (max={args.max_trees}, sat_canopy={sat_used}) | Lamps: {len(lamps)}")
    print(f"[v6] Full JSON: {os.path.getsize(OUT_FULL)/1024:.1f} KB | Compact JSON: {os.path.getsize(OUT_COMPACT)} B")


if __name__ == "__main__":
    main()
