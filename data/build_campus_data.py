#!/usr/bin/env python3
"""
Compile pixel-calibrated OpenStreetMap + Esri World Imagery Z17/Z18 + real photo
ground-truth data for Henan Agricultural University Longzihu Campus
(河南农业大学龙子湖校区) into:
  1. data/campus_data.json       (v3 full precision for Blender 4.2 Cycles Colab)
  2. web-studio/campus_compact.json (compact integer-rounded JSON for WebGL)

Coordinate system in output JSON:
  Origin: lat0 = 34.7995, lon0 = 113.8160 (cos(lat0) = 0.821149)
  2D points: [x_east_m, y_north_m]
  - WebGL Y-up consumes (x_east_m, elev_m, -y_north_m)
  - Blender Z-up consumes (x_east_m, y_north_m, elev_m)
"""
import json
import math
import os
import random

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
RAW_PATH = os.path.join(BASE_DIR, "raw", "export.json")
OUT_FULL = os.path.join(BASE_DIR, "campus_data.json")
OUT_COMPACT = os.path.join(PROJECT_DIR, "web-studio", "campus_compact.json")

LAT0 = 34.7995
LON0 = 113.8160
COS_LAT = math.cos(math.radians(LAT0))


def to_local(lat, lon):
    x = (lon - LON0) * 111320.0 * COS_LAT
    y = (lat - LAT0) * 110540.0
    return [x, y]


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


def dp_simplify(pts, eps=1.5):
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
    pts = []
    for k in range(n):
        t = 2.0 * math.pi * k / n
        lx, ly = rx * math.cos(t), ry * math.sin(t)
        pts.append([round(cx + lx * ca - ly * sa, 2), round(cy + lx * sa + ly * ca, 2)])
    return pts


def main():
    with open(RAW_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)

    nodes = {}
    ways = {}
    for el in raw["elements"]:
        t = el["type"]
        if t == "node":
            nodes[el["id"]] = (el["lat"], el["lon"])
        elif t == "way":
            ways[el["id"]] = el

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
        574091416: ("第一餐厅", "canteen", 3, 13.0, False, "west"),
        1079770647: ("第二餐厅", "canteen", 3, 13.0, False, "west"),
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
            if not (-1120 <= cx <= 680 and -660 <= cy <= 700):
                continue
            if (x1 - x0) * (y1 - y0) < 120:
                continue

        if wid in HERO_MAP:
            name, style, levels, height, has_dome, facing = HERO_MAP[wid]
        elif wid in DORM_COURTYARDS:
            name = tags.get("name", f"东区公寓_{wid}")
            style, levels, height, has_dome, facing = "dorm_courtyard", 6, 20.0, False, "west"
        elif wid in COURTYARD_PAVILIONS:
            name = tags.get("name", "园亭")
            style, levels, height, has_dome, facing = "courtyard_pavilion", 2, 7.5, False, "west"
        elif in_campus:
            name = tags.get("name", "")
            if cx < -180 and cy > -200:
                # Real western residential zone: ~18-story high-rise slab towers (verified in Photo 01, 02 & sat shadows)
                levels = rng_h.choice([17, 18, 18, 19])
                height = round(levels * 3.05, 1)
                style, has_dome, facing = "living_block", False, "south"
            else:
                levels = int(tags.get("building:levels", 4) or 4)
                height = float(tags.get("height", levels * 3.5) or levels * 3.5)
                style, has_dome, facing = "academic_misc", False, "south"
        else:
            name = tags.get("name", "")
            lvl_raw = tags.get("building:levels")
            h_raw = tags.get("height")
            levels = int(lvl_raw) if (lvl_raw and str(lvl_raw).isdigit()) else 6
            height = float(h_raw) if (h_raw and str(h_raw).replace(".", "", 1).isdigit()) else levels * 3.2
            if height > 85:
                height = 85.0
            style = "context_tower" if height >= 28 else "context_block"
            has_dome = False
            facing = "east"

        buildings.append({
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
        })

    # Add 6 missing NW academic/lab buildings west of 英林讲堂 (traced directly from Esri Z17 audit_north.jpg)
    missing_nw_specs = [
        (990001, "西北教研楼A", -222, 608, -155, 628, 22.0, 6),
        (990002, "西北教研楼B", -137, 608, -72, 628, 22.0, 6),
        (990003, "西北教研楼C", -232, 550, -155, 571, 22.0, 6),
        (990004, "西北教研楼D", -232, 488, -155, 511, 22.0, 6),
        (990005, "西北实验综合楼", -136, 486, -73, 548, 20.5, 5),
        (990006, "西北附属楼", -300, 482, -248, 560, 19.5, 5),
    ]
    for wid, nm, x0, y0, x1, y1, h, lv in missing_nw_specs:
        poly = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        buildings.append({
            "id": wid,
            "name": nm,
            "style": "nw_academic",
            "levels": lv,
            "height": h,
            "hasDome": False,
            "facing": "south",
            "inCampus": True,
            "poly": poly,
            "bbox": [x0, y0, x1, y1],
            "center": [round((x0 + x1) * 0.5, 2), round((y0 + y1) * 0.5, 2)],
        })

    # Structured hero landmark specs (pixel-verified from audit_core.jpg, audit_sw.jpg, audit_north.jpg, Photos 01 & 02)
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
            "corner_towers": [
                [-212.0, -209.0], [-212.0, -286.0], [-37.0, -209.0], [-37.0, -286.0]
            ],
            "portico_south": {"cx": -124.0, "cy": -289.0, "width": 34.0, "depth": 9.5},
            "portico_north": {"cx": -124.0, "cy": -206.0, "width": 34.0, "depth": 9.5},
        },
        "exp2_chateau": {
            "name": "第二实验楼",
            "bbox": [-468.0, -460.0, -264.0, -282.0],
            "height": 16.5,
            "col_xs": [[-468.0, -445.0], [-378.0, -354.0], [-286.0, -264.0]],
            "row_ys": [[-460.0, -437.0], [-383.0, -360.0], [-305.0, -282.0]],
            "west_pavilions_y": [-448.5, -371.5, -293.5],
            "mid_pavilions_y": [-448.5, -371.5, -293.5],
            "east_pavilions_y": [-448.5, -371.5, -293.5],
        },
        "admin_palace": {
            "name": "行政综合楼",
            "bbox": [-156.0, 31.0, 3.0, 152.0],
            "height": 19.5,
            # Exact H/double-courtyard 5+ pavilion layout from audit_core.jpg
            "wings": [
                # West & East flanking spine wings
                [-156.0, 33.0, -140.0, 150.0],
                [-13.0, 33.0, 3.0, 150.0],
                # North & South horizontal skylight atrium bars
                [-142.0, 114.0, -11.0, 134.0],
                [-142.0, 48.0, -11.0, 68.0],
                # Central cruciform grand hall (taller)
                [-103.0, 74.0, -50.0, 108.0],
                # Protruding south grand hall wing facing south plaza
                [-95.0, 31.0, -58.0, 76.0],
                # North rear cross-hall wing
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
            "skylights": [
                [33.0, 255.0, 55.0, 273.0],
                [93.0, 255.0, 115.0, 273.0],
            ],
            "dome": {"cx": 74.0, "cy": 263.0, "radius": 12.8, "drum_h": 15.0},
            "portico_south": {"cx": 74.0, "cy": 240.0, "width": 30.0, "depth": 9.0},
            # Semicircular waterfront granite terrace protruding into Mirror Lake (Y=240 down to Y=207!)
            "terrace": {"cx": 74.0, "cy": 238.0, "rx": 46.0, "ry": 31.0},
        },
        "fanta_complex": {
            "name": "繁塔楼A-E",
            "bbox": [150.0, -164.0, 286.0, 122.0],
            "height": 16.5,
            # 5 E-W palace bars creating 4 authentic open courtyards (verified in audit_core.jpg & Photo 02!)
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
        },
        "yinglin_auditorium": {
            "name": "英林讲堂",
            "bbox": [-32.0, 485.0, 37.0, 605.0],
            "height": 26.5,
            "stage_tower": [-20.0, 554.0, 25.0, 598.0],
            "portico_south": {"cx": 2.5, "cy": 485.0, "width": 52.0, "depth": 11.0},
        },
        "south_gate": {
            "name": "南大门",
            "bbox": [52.0, -419.0, 93.0, -404.0],
            "height": 11.5,
        },
        "innovation_towers": {
            "name": "创新大厦",
            "bbox": [438.0, -322.0, 543.0, -214.0],
            "podium_h": 21.0,
            "tower_sw": [442.0, -318.0, 482.0, -278.0, 72.0],
            "tower_ne": [498.0, -258.0, 538.0, -214.0, 82.0],
        },
    }

    # --- WATER BODIES (Pixel-traced directly from audit_core.jpg & audit_sw.jpg!) ---
    # 1. Central Mirror Lake (镜湖) — organic crescent/T-shape around Library terrace + oval island!
    central_basin_poly = clean_ring([
        # South formal granite promenade wall (facing central square)
        [32.0, 82.0], [112.0, 82.0],
        # East stepped retaining wall
        [112.0, 105.0], [122.0, 105.0], [122.0, 148.0], [140.0, 157.0],
        # Sweeping east bay south shoreline
        [176.0, 158.0], [218.0, 158.0], [244.0, 162.0],
        # Far east shoreline curving up
        [255.0, 184.0], [258.0, 210.0], [248.0, 234.0], [228.0, 246.0],
        # North shore dipping down around Library semicircular granite terrace
        [204.0, 245.0], [176.0, 236.0], [148.0, 224.0],
        [120.0, 220.0], [108.0, 214.0], [92.0, 208.0], [74.0, 206.0],
        [56.0, 208.0], [40.0, 214.0], [28.0, 220.0],
        # West lobe wrapping toward Cultural Hill
        [0.0, 224.0], [-36.0, 228.0], [-56.0, 225.0], [-65.0, 214.0],
        [-64.0, 186.0], [-56.0, 167.0], [-20.0, 164.0], [14.0, 166.0],
        # West stepped edge down to south plaza
        [22.0, 152.0], [22.0, 105.0], [32.0, 105.0],
    ])
    # Oval wooded island in eastern lobe of Mirror Lake (measured from audit_core.jpg)
    mirror_island = make_ellipse_ring(192.0, 195.0, 14.5, 19.5, n=18, angle_deg=-22.0)

    # 2. Blue Reflecting Canal directly west of 繁塔楼 A-C (measured from audit_core.jpg)
    reflecting_canal_poly = clean_ring([
        [98.0, -142.0], [123.0, -142.0], [123.0, 8.0], [98.0, 8.0]
    ])

    # 3. South Lake (南湖) refined smoothly against audit_sw.jpg
    south_lake_poly = clean_ring([
        [-152.0, -356.0], [-125.0, -346.0], [-88.0, -342.0], [-42.0, -344.0],
        [-8.0, -354.0], [10.0, -372.0], [12.0, -392.0], [-6.0, -408.0],
        [-42.0, -416.0], [-95.0, -415.0], [-142.0, -406.0], [-168.0, -388.0],
        [-170.0, -370.0],
    ])
    sl_island = make_ellipse_ring(-45.0, -390.0, 15.0, 17.0, n=16, angle_deg=12.0)

    # 4. Longzi Lake (龙子湖) real OSM polygon + island clipped to satellite frame
    longzi_outer_raw = clean_ring(way_pts(504345916))
    longzi_clipped = clip_polygon_rect(longzi_outer_raw, -1040.0, -560.0, -665.0, 620.0)
    longzi_island_raw = clean_ring(way_pts(688572519))
    longzi_island = clip_polygon_rect(longzi_island_raw, -1040.0, -560.0, -665.0, 620.0)

    boardwalk_pts = []
    for p in longzi_clipped:
        if -705 <= p[0] <= -590 and -520 <= p[1] <= 120:
            boardwalk_pts.append([round(p[0], 2), round(p[1], 2)])
    boardwalk_pts.sort(key=lambda p: p[1])

    waters = [
        {"id": "south_lake", "name": "南湖", "tint": "jade", "poly": south_lake_poly, "islands": [sl_island]},
        {"id": "central_basin", "name": "中央镜湖", "tint": "mirror", "poly": central_basin_poly, "islands": [mirror_island]},
        {"id": "reflecting_canal", "name": "繁塔西水渠", "tint": "canal", "poly": reflecting_canal_poly, "islands": []},
        {"id": "longzi_lake", "name": "龙子湖", "tint": "lake", "poly": [[round(p[0], 2), round(p[1], 2)] for p in longzi_clipped], "islands": [longzi_island] if len(longzi_island) >= 4 else []},
    ]

    # Cultural Hill (文化山 — horseshoe forested ridge directly behind Library!)
    # Control polyline runs west flank -> north crest -> east slope (peak +17.5m)
    cultural_hill = {
        "name": "文化山",
        "peak_height": 17.5,
        "ridge": [
            [-142.0, 212.0, 6.0, 32.0],
            [-140.0, 265.0, 12.0, 36.0],
            [-128.0, 325.0, 15.5, 42.0],
            [-95.0, 376.0, 17.2, 46.0],
            [-35.0, 396.0, 17.5, 48.0],
            [28.0, 396.0, 16.8, 46.0],
            [86.0, 386.0, 15.5, 44.0],
            [138.0, 360.0, 13.5, 40.0],
            [178.0, 320.0, 9.5, 34.0],
            [210.0, 282.0, 5.5, 28.0],
        ],
        # Flatten mask keeps Library building, semicircular terrace, and Mirror Lake at z=0
        "flatten_rects": [
            [8.0, 200.0, 140.0, 312.0],
        ],
    }

    # White Cable-Stayed Bridge on Ping'an Ave over Longzi Lake (平安大道斜拉桥, verified in audit_sw.jpg!)
    cable_bridge = {
        "name": "平安大道斜拉桥",
        "west": [-940.0, -598.0],
        "east": [-580.0, -548.0],
        "width": 36.0,
        "deck_z": 4.2,
        "pylons": [
            {"x": -754.0, "y": -553.0, "height": 48.0},
            {"x": -746.0, "y": -599.0, "height": 48.0},
        ],
    }

    # Sports fields + East Tennis & Basketball Courts (audit_east.jpg!)
    track_poly = clean_ring(way_pts(545129417))
    tx0, tx1, ty0, ty1 = bbox(track_poly)
    east_courts = [
        {"id": "tennis_north", "sport": "tennis_teal", "rect": [532.0, 12.0, 586.0, 152.0]},
        {"id": "mini_soccer", "sport": "soccer_turf", "rect": [532.0, -96.0, 586.0, 10.0]},
        {"id": "courts_south", "sport": "basketball_blue", "rect": [532.0, -158.0, 586.0, -110.0]},
    ]
    sports = {
        "track": {
            "name": "田径场",
            "cx": round((tx0 + tx1) / 2, 2),
            "cy": round((ty0 + ty1) / 2, 2),
            "width": round(tx1 - tx0, 2),
            "length": round(ty1 - ty0, 2),
            "poly": [[round(p[0], 2), round(p[1], 2)] for p in track_poly],
        },
        "east_pitches": [
            {"id": 1079770661, "sport": "tennis_teal", "poly": [[532.0, 12.0], [586.0, 12.0], [586.0, 152.0], [532.0, 152.0]]},
            {"id": 1079770662, "sport": "soccer_turf", "poly": [[532.0, -96.0], [586.0, -96.0], [586.0, 10.0], [532.0, 10.0]]},
            {"id": 1079770669, "sport": "basketball_blue", "poly": [[532.0, -158.0], [586.0, -158.0], [586.0, -110.0], [532.0, -110.0]]},
        ],
        "east_courts": east_courts,
    }

    # Ceremonial granite plazas (prime wet-puddle reflection stages, calibrated to audit_core.jpg!)
    plazas = [
        {"name": "南门迎宾广场", "rect": [36, -425, 112, -312]},
        {"name": "镜湖南侧中央广场", "rect": [12, 48, 128, 82]},
        {"name": "行政楼南广场", "rect": [-156, 12, 12, 33]},
        {"name": "第一实验楼南广场", "rect": [-212, -328, -36, -289]},
        {"name": "第一实验楼北广场", "rect": [-212, -206, -36, -182]},
        {"name": "繁塔楼西轴广场", "rect": [124, -168, 156, 122]},
        {"name": "繁塔楼西水渠南台", "rect": [96, -172, 126, -142]},
        {"name": "英林讲堂前广场", "rect": [-54, 418, 60, 486]},
        {"name": "创新大厦西阶梯广场", "rect": [398, -328, 442, -218]},
    ]

    # Roads from OSM highways
    ROAD_WIDTHS = {
        "trunk": 18.0, "primary": 16.0, "secondary": 15.0, "tertiary": 12.0,
        "unclassified": 10.0, "residential": 8.0, "living_street": 7.5,
        "service": 6.5, "footway": 3.2,
    }
    roads = []
    for wid, w in sorted(ways.items()):
        t = w.get("tags", {})
        ht = t.get("highway")
        if ht not in ROAD_WIDTHS:
            continue
        pts = way_pts(wid)
        if len(pts) < 2:
            continue
        if not any(-1000 <= p[0] <= 660 and -620 <= p[1] <= 680 for p in pts):
            continue
        simp = dp_simplify(pts, eps=2.2)
        if len(simp) < 2:
            continue
        roads.append({
            "id": wid,
            "type": ht,
            "name": t.get("name", ""),
            "width": ROAD_WIDTHS[ht],
            "pts": [[round(p[0], 1), round(p[1], 1)] for p in simp],
        })

    # Clean internal ceremonial avenues (matching audit_core.jpg & audit_north.jpg!)
    internal_axes = [
        {"id": 900001, "type": "campus_axis", "name": "中轴迎宾大道", "width": 12.0, "pts": [[74, -460], [74, 48]]},
        {"id": 900002, "type": "campus_axis", "name": "繁塔西路", "width": 9.0, "pts": [[136, -180], [136, 150]]},
        {"id": 900003, "type": "campus_axis", "name": "行政南路", "width": 10.0, "pts": [[-220, 14], [136, 14]]},
        {"id": 900004, "type": "campus_axis", "name": "求是南路", "width": 10.0, "pts": [[-535, -310], [435, -310]]},
        {"id": 900005, "type": "campus_axis", "name": "文化山环路", "width": 9.0, "pts": [[-172, 165], [-162, 260], [-145, 345], [-92, 412], [-25, 422], [75, 416], [135, 378], [186, 325], [240, 260]]},
        {"id": 900006, "type": "campus_axis", "name": "滨湖东步道", "width": 5.5, "pts": [[-590, -475], [-590, 120]]},
    ]
    roads.extend(internal_axes)

    # Collision check helpers
    def inside_any_building(x, y, pad=4.8):
        # Check exact hero footprints (allow trees inside open courtyards? No, keep clean!)
        for k, hspec in hero_landmarks.items():
            x0, y0, x1, y1 = hspec["bbox"]
            if (x0 - pad) <= x <= (x1 + pad) and (y0 - pad) <= y <= (y1 + pad):
                return True
        # Library semicircular terrace
        lib_t = hero_landmarks["library_palace"]["terrace"]
        if ((x - lib_t["cx"]) / (lib_t["rx"] + 4)) ** 2 + ((y - lib_t["cy"]) / (lib_t["ry"] + 4)) ** 2 <= 1.0 and y <= 246:
            return True
        for b in buildings:
            x0, y0, x1, y1 = b["bbox"]
            if (x0 - pad) <= x <= (x1 + pad) and (y0 - pad) <= y <= (y1 + pad):
                return True
        return False

    def inside_any_water(x, y, pad=3.0):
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

    def inside_sports(x, y, pad=5.0):
        if (tx0 - pad) <= x <= (tx1 + pad) and (ty0 - pad) <= y <= (ty1 + pad):
            return True
        for c in east_courts:
            x0, y0, x1, y1 = c["rect"]
            if (x0 - pad) <= x <= (x1 + pad) and (y0 - pad) <= y <= (y1 + pad):
                return True
        return False

    def on_road(x, y, margin=2.0):
        for r in roads:
            w = r["width"] * 0.5 + margin
            pts = r["pts"]
            for i in range(len(pts) - 1):
                if point_to_seg_dist(x, y, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) < w:
                    return True
        return False

    def on_plaza(x, y):
        for pl in plazas:
            x0, y0, x1, y1 = pl["rect"]
            if x0 <= x <= x1 and y0 <= y <= y1:
                return True
        return False

    # Dense realistic foliage: [x, y, scale, kind(0=planeA, 1=willow, 2=pine/cypress, 3=planeB)]
    rng = random.Random(20261222)
    trees = []

    def try_add_tree(x, y, sc, kind, min_d=6.8, skip_road=False, skip_plaza=False):
        if not (-645 <= x <= 615 and -505 <= y <= 650):
            return False
        if inside_any_building(x, y, pad=4.2):
            return False
        if inside_any_water(x, y, pad=2.5):
            return False
        if inside_sports(x, y, pad=4.5):
            return False
        if not skip_road and on_road(x, y, margin=2.0):
            return False
        if not skip_plaza and on_plaza(x, y):
            return False
        # Avoid crowding recent trees (spatial check over last 350 for speed)
        for t in trees[-350:]:
            if math.hypot(x - t[0], y - t[1]) < min_d:
                return False
        trees.append([round(x, 1), round(y, 1), round(sc, 2), kind])
        return True

    # 1. Lush dense forest blanketing Horseshoe Cultural Hill (文化山)!
    for rx, ry, rh, rw in cultural_hill["ridge"]:
        n_cl = 38
        for _ in range(n_cl):
            ang = rng.uniform(0, 2 * math.pi)
            rr = math.sqrt(rng.random()) * rw * 0.92
            tx = rx + rr * math.cos(ang)
            ty = ry + rr * math.sin(ang)
            kind = 2 if rng.random() < 0.45 else rng.choice([0, 3])
            try_add_tree(tx, ty, rng.uniform(0.9, 1.55), kind, min_d=6.8, skip_road=True)

    # 2. Mirror Lake wooded island (east lobe) + South Lake wooded island
    for _ in range(14):
        ang = rng.uniform(0, 2 * math.pi)
        rr = math.sqrt(rng.random()) * 11.5
        trees.append([round(192.0 + rr * math.cos(ang), 1), round(195.0 + rr * 1.25 * math.sin(ang), 1), round(rng.uniform(0.85, 1.35), 2), rng.choice([0, 1])])
    for _ in range(14):
        ang = rng.uniform(0, 2 * math.pi)
        rr = math.sqrt(rng.random()) * 11.0
        trees.append([round(-45.0 + rr * math.cos(ang), 1), round(-390.0 + rr * 1.1 * math.sin(ang), 1), round(rng.uniform(0.85, 1.3), 2), 1])

    # 3. Weeping willows around South Lake shore
    for i in range(len(south_lake_poly)):
        a = south_lake_poly[i]
        b = south_lake_poly[(i + 1) % len(south_lake_poly)]
        dist = math.hypot(b[0] - a[0], b[1] - a[1])
        steps = max(1, int(dist / 10.5))
        nx, ny = -(b[1] - a[1]) / (dist or 1), (b[0] - a[0]) / (dist or 1)
        for s in range(steps):
            t = (s + 0.35) / steps
            px, py = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
            for sgn in (1, -1):
                cx_t, cy_t = px + nx * sgn * 6.0, py + ny * sgn * 6.0
                if not pip(cx_t, cy_t, south_lake_poly):
                    try_add_tree(cx_t, cy_t, rng.uniform(0.95, 1.4), 1, min_d=7.8)

    # 4. Longzi Lake east bank lush willow belt (verified in Photo 01!)
    for y_l in range(-485, 155, 11):
        for dx_off in (-4.0, 10.0):
            x_l = -596.0 + dx_off + rng.uniform(-5.0, 8.0)
            try_add_tree(x_l, y_l + rng.uniform(-3, 3), rng.uniform(0.95, 1.5), 1, min_d=7.5)

    # 5. Double-avenue French plane trees (法桐) flanking main campus axes
    for r in internal_axes:
        if r["id"] == 900006:
            continue
        pts = r["pts"]
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            L = math.hypot(bx - ax, by - ay)
            if L < 18:
                continue
            nx, ny = -(by - ay) / L, (bx - ax) / L
            off = r["width"] * 0.5 + 4.8
            cnt = int(L / 13.5)
            for k in range(cnt):
                u = (k + 0.5) / cnt
                px, py = ax + (bx - ax) * u, ay + (by - ay) * u
                for sgn in (-1, 1):
                    try_add_tree(px + nx * sgn * off, py + ny * sgn * off, rng.uniform(0.88, 1.35), rng.choice([0, 3]), min_d=8.2)

    # 6. Central park grove between 第一实验楼 and 行政综合楼 (dense greenbelt in Photo 02!)
    for _ in range(360):
        tx = rng.uniform(-205, 58)
        ty = rng.uniform(-190, 6)
        if math.hypot(tx + 115, ty + 78) < 22:
            continue  # Open small circular central plaza seen in audit_core.jpg!
        try_add_tree(tx, ty, rng.uniform(0.85, 1.45), rng.choice([0, 2, 3]), min_d=8.0)

    # 7. Lush greenbelt wrapping 第一实验楼 south shore, east of 东四环 edge, and campus-wide lawns
    for _ in range(3000):
        x = rng.uniform(-620, 608)
        y = rng.uniform(-495, 625)
        if not pip(x, y, campus_poly):
            continue
        # Keep Mirror Lake south view corridor & Blue Reflecting Canal clean
        if 20 <= x <= 140 and 45 <= y <= 228:
            continue
        if 88 <= x <= 148 and -160 <= y <= 25:
            continue
        kind = 2 if rng.random() < 0.22 else rng.choice([0, 3])
        try_add_tree(x, y, rng.uniform(0.78, 1.42), kind, min_d=9.5)
        if len(trees) >= 1650:
            break

    # Classical Campus Streetlamps & Waterfront Bollards: [x, y, kind(0=tall double-globe, 1=bollard, 2=floodlight)]
    lamps = []
    for r in internal_axes:
        if r["id"] == 900006:
            continue
        pts = r["pts"]
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            L = math.hypot(bx - ax, by - ay)
            if L < 24:
                continue
            nx, ny = -(by - ay) / L, (bx - ax) / L
            off = r["width"] * 0.5 + 1.8
            cnt = max(2, int(L / 32.0))
            for k in range(cnt):
                u = (k + 0.5) / cnt
                px, py = ax + (bx - ax) * u, ay + (by - ay) * u
                sgn = 1 if (k % 2 == 0) else -1
                lx, ly = px + nx * sgn * off, py + ny * sgn * off
                if not inside_any_building(lx, ly, 2.0) and not inside_any_water(lx, ly, 1.2):
                    lamps.append([round(lx, 1), round(ly, 1), 0])

    hero_lamp_pts = [
        # 南门 & 中轴
        [56, -395], [92, -395], [56, -355], [92, -355], [56, -315], [92, -315],
        # 第一实验楼南广场
        [-178, -304], [-124, -304], [-70, -304], [-178, -326], [-70, -326],
        # 行政楼南广场 & 镜湖南广场
        [-125, 22], [-76, 22], [-28, 22], [28, 66], [74, 66], [116, 66],
        # 繁塔楼西水渠沿岸（雨夜倒影高光重点！）
        [94, -135], [94, -95], [94, -55], [94, -15], [94, 15],
        [128, -135], [128, -95], [128, -55], [128, -32], [128, -5], [128, 18],
        # 繁塔楼西广场
        [148, -130], [148, -68], [148, -32], [148, 8], [148, 68], [148, 108],
        # 创新大厦西广场
        [418, -300], [418, -245],
        # 英林讲堂前
        [-28, 466], [32, 466], [-28, 438], [32, 438],
    ]
    for lx, ly in hero_lamp_pts:
        lamps.append([round(lx, 1), round(ly, 1), 0])

    # Waterfront bollards along Mirror Lake terrace, Blue Canal, South Lake, Longzi boardwalk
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

    # Stadium floodlight masts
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
    ]

    full_data = {
        "meta": {
            "schema": "v3",
            "name": "河南农业大学（龙子湖校区）",
            "nameEn": "Henan Agricultural University Longzihu Campus",
            "originLat": LAT0,
            "originLon": LON0,
            "source": "OpenStreetMap Overpass + Esri World Imagery Z17/Z18 Pixel Calibration + Wikimedia Commons Aerial/Lakeside Photos",
            "waterLevelM": 0.0,
            "groundLevelM": 0.0,
        },
        "campusBoundary": [[round(p[0], 2), round(p[1], 2)] for p in campus_poly],
        "heroLandmarks": hero_landmarks,
        "culturalHill": cultural_hill,
        "cableBridge": cable_bridge,
        "buildings": buildings,
        "waters": waters,
        "boardwalk": boardwalk_pts,
        "sports": sports,
        "plazas": plazas,
        "roads": roads,
        "trees": trees,
        "lamps": lamps,
        "uplights": uplights,
    }

    with open(OUT_FULL, "w", encoding="utf-8") as f:
        json.dump(full_data, f, ensure_ascii=False, indent=2)

    compact = {
        "b": [
            [
                b["name"], b["style"], round(b["height"], 1), 1 if b["hasDome"] else 0,
                b["facing"][0], [[int(round(p[0])), int(round(p[1]))] for p in b["poly"]],
                [int(round(v)) for v in b["bbox"]], b["id"],
            ]
            for b in buildings
        ],
        "w": [
            [
                wt["id"], wt["tint"], [[int(round(p[0])), int(round(p[1]))] for p in wt["poly"]],
                [[[int(round(p[0])), int(round(p[1]))] for p in isl] for isl in wt["islands"]],
            ]
            for wt in waters
        ],
        "cb": [[int(round(p[0])), int(round(p[1]))] for p in campus_poly],
        "tr": [[int(round(t[0])), int(round(t[1])), round(t[2], 1), t[3]] for t in trees],
        "lp": [[int(round(l[0])), int(round(l[1])), l[2]] for l in lamps],
    }
    with open(OUT_COMPACT, "w", encoding="utf-8") as f:
        json.dump(compact, f, ensure_ascii=False, separators=(",", ":"))

    print(f"[v3] Buildings: {len(buildings)} (in campus: {sum(1 for b in buildings if b['inCampus'])}, living highrises: {sum(1 for b in buildings if b['style']=='living_block')}, nw_academic: {sum(1 for b in buildings if b['style']=='nw_academic')})")
    print(f"[v3] Waters: {[w['id'] for w in waters]} | Longzi pts: {len(longzi_clipped)}")
    print(f"[v3] Roads: {len(roads)} | Plazas: {len(plazas)} | Trees: {len(trees)} | Lamps: {len(lamps)}")
    print(f"[v3] Full JSON: {os.path.getsize(OUT_FULL)/1024:.1f} KB | Compact: {os.path.getsize(OUT_COMPACT)/1024:.1f} KB")


if __name__ == "__main__":
    main()
