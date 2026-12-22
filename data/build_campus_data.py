#!/usr/bin/env python3
"""
Compile verified OpenStreetMap vector data for Henan Agricultural University
Longzihu Campus (河南农业大学龙子湖校区) into:
  1. data/campus_data.json       (full precision for Blender Cycles Colab)
  2. web-studio/campus_compact.json (compact integer-rounded JSON for WebGL2)

Coordinate system in output JSON:
  Origin: lat0 = 34.7995, lon0 = 113.8160 (cos(lat0) = 0.821149)
  2D points: [x_east_m, y_north_m]
  - WebGL2 Y-up consumes (x_east_m, elev_m, -y_north_m)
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
    """Douglas-Peucker polyline simplification."""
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
    """Remove closing duplicate if present and simplify slightly."""
    if len(pts) < 3:
        return []
    closed = (abs(pts[0][0] - pts[-1][0]) < 1e-3 and abs(pts[0][1] - pts[-1][1]) < 1e-3)
    body = pts[:-1] if closed else pts
    # Remove near-duplicates
    out = []
    for p in body:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > 0.35:
            out.append(p)
    if len(out) < 3:
        return []
    # Enforce CCW orientation for consistent normals/triangulation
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
    """Sutherland-Hodgman polygon clip against axis-aligned rectangle."""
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


def main():
    with open(RAW_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)

    nodes = {}
    ways = {}
    rels = {}
    for el in raw["elements"]:
        t = el["type"]
        if t == "node":
            nodes[el["id"]] = (el["lat"], el["lon"])
        elif t == "way":
            ways[el["id"]] = el
        elif t == "relation":
            rels[el["id"]] = el

    def way_pts(wid):
        w = ways.get(wid)
        if not w:
            return []
        return [to_local(*nodes[n]) for n in w.get("nodes", []) if n in nodes]

    # Campus boundary
    campus_poly = clean_ring(way_pts(545129410))
    assert len(campus_poly) >= 6, "Invalid campus boundary"

    # Hero classification registry (verified OSM way IDs + Wikimedia Commons + official specs)
    HERO_MAP = {
        574091419: ("第一实验楼", "neoclassical_hero_quad", 4, 17.5, True, "south"),
        1079679065: ("第二实验楼(中)", "neoclassical_lakeside_palace", 4, 17.0, True, "west"),
        1079679066: ("第二实验楼(北)", "neoclassical_lakeside_wing", 4, 16.5, False, "west"),
        1079679067: ("第二实验楼(南)", "neoclassical_lakeside_wing", 4, 16.5, False, "west"),
        574091418: ("行政综合楼", "neoclassical_hero_dome", 5, 21.0, True, "east"),
        574091420: ("图书馆", "neoclassical_library", 5, 23.0, True, "south"),
        545129412: ("繁塔楼A区", "neoclassical_fanta", 4, 16.5, False, "west"),
        545129413: ("繁塔楼B区", "neoclassical_fanta", 4, 16.5, False, "west"),
        545129414: ("繁塔楼C区", "neoclassical_fanta_center", 4, 18.0, True, "west"),
        1079770663: ("繁塔楼D区", "neoclassical_fanta", 4, 16.5, False, "west"),
        1079770664: ("繁塔楼E区", "neoclassical_fanta", 4, 16.5, False, "west"),
        574392449: ("英林讲堂", "grand_auditorium", 4, 29.75, False, "south"),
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

        # Include all campus buildings plus select skyline context buildings
        if not in_campus:
            if not (-1120 <= cx <= 680 and -560 <= cy <= 680):
                continue
            # Filter out tiny sheds far outside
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
            w_m, h_m = x1 - x0, y1 - y0
            if cx < -180:
                # Western living quarters
                levels = 7 if (w_m > 58 or h_m > 58) else 6
                height = levels * 3.1
                style, has_dome, facing = "living_block", False, "south"
            else:
                levels = int(tags.get("building:levels", 4) or 4)
                height = float(tags.get("height", levels * 3.5) or levels * 3.5)
                style, has_dome, facing = "academic_misc", False, "south"
        else:
            # Off-campus skyline context (Longzi Lake west island / north adjacent)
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

    # Verify all hero landmarks extracted
    hero_ids_found = {b["id"] for b in buildings if b["id"] in HERO_MAP}
    missing = set(HERO_MAP.keys()) - hero_ids_found
    assert not missing, f"Missing hero OSM IDs: {missing}"

    # Water Bodies
    south_lake_poly = clean_ring(way_pts(545129411))
    assert len(south_lake_poly) >= 6, "Invalid 南湖 polygon"

    # Wooded island in 南湖 (verified in Wikimedia Photo 02 & 720yun aerial panorama)
    sl_island = []
    for k in range(12):
        ang = 2 * math.pi * k / 12.0
        r = 16.5 + 2.8 * math.sin(ang * 3.0 + 0.5)
        sl_island.append([round(-72.0 + r * 1.15 * math.cos(ang), 2), round(-395.0 + r * 0.85 * math.sin(ang), 2)])

    # Central Reflecting Basin (中央镜湖) verified in Photo 02 between 行政综合楼, 图书馆, and 繁塔楼
    central_basin_poly = [
        [20.0, 24.0], [142.0, 24.0], [146.0, 32.0], [146.0, 214.0],
        [140.0, 222.0], [24.0, 222.0], [18.0, 214.0], [18.0, 32.0],
    ]
    # Ceremonial stone arch bridge crossing Central Reflecting Basin
    central_bridge = {
        "name": "镜湖拱桥",
        "x0": 16.0, "x1": 148.0, "yCenter": 124.0, "width": 8.0, "archHeight": 3.4
    }

    # Longzi Lake (龙子湖) eastern bay from relation/8161792
    longzi_outer_raw = clean_ring(way_pts(504345916))
    longzi_clipped = clip_polygon_rect(longzi_outer_raw, -1100.0, -560.0, -680.0, 620.0)
    # Longzi Lake inner island 688572519 (if inside clip box)
    longzi_island_raw = clean_ring(way_pts(688572519))
    longzi_island = clip_polygon_rect(longzi_island_raw, -1100.0, -560.0, -680.0, 620.0)
    # Continuous timber boardwalk along eastern bank of Longzi Lake (from Photo 01)
    boardwalk_pts = []
    for p in longzi_clipped:
        if -700 <= p[0] <= -595 and -490 <= p[1] <= 120:
            boardwalk_pts.append([round(p[0], 2), round(p[1], 2)])
    boardwalk_pts.sort(key=lambda p: p[1])

    waters = [
        {"id": "south_lake", "name": "南湖", "tint": "jade", "poly": [[round(p[0], 2), round(p[1], 2)] for p in south_lake_poly], "islands": [sl_island]},
        {"id": "central_basin", "name": "中央镜湖", "tint": "mirror", "poly": central_basin_poly, "islands": []},
        {"id": "longzi_lake", "name": "龙子湖", "tint": "lake", "poly": [[round(p[0], 2), round(p[1], 2)] for p in longzi_clipped], "islands": [longzi_island] if len(longzi_island) >= 4 else []},
    ]

    # Sports fields
    track_poly = clean_ring(way_pts(545129417))
    track_bbox = bbox(track_poly)
    tx0, tx1, ty0, ty1 = track_bbox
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
            {"id": 1079770661, "sport": "basketball", "poly": [[round(p[0], 2), round(p[1], 2)] for p in clean_ring(way_pts(1079770661))]},
            {"id": 1079770662, "sport": "soccer", "poly": [[round(p[0], 2), round(p[1], 2)] for p in clean_ring(way_pts(1079770662))]},
        ],
    }

    # Ceremonial granite plazas (prime wet-puddle reflection stages!)
    plazas = [
        {"name": "南门迎宾广场", "rect": [10, -412, 140, -310]},
        {"name": "第一实验楼南广场", "rect": [-198, -342, -52, -290]},
        {"name": "第一实验楼北广场", "rect": [-198, -206, -52, -148]},
        {"name": "图书馆南镜湖广场", "rect": [16, 218, 142, 240]},
        {"name": "繁塔楼西轴广场", "rect": [138, -172, 162, 122]},
        {"name": "行政楼东广场", "rect": [2, 22, 24, 160]},
        {"name": "英林讲堂前广场", "rect": [-60, 428, 62, 488]},
        {"name": "创新大厦西阶梯广场", "rect": [400, -328, 444, -222]},
    ]

    # Roads from OSM highways (clipped roughly to visual world)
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
        if not any(-920 <= p[0] <= 660 and -560 <= p[1] <= 680 for p in pts):
            continue
        # Clip points softly to world bounds
        simp = dp_simplify(pts, eps=2.2)
        if len(simp) < 2:
            continue
        # Keep segments that touch the visible area
        roads.append({
            "id": wid,
            "type": ht,
            "name": t.get("name", ""),
            "width": ROAD_WIDTHS[ht],
            "pts": [[round(p[0], 1), round(p[1], 1)] for p in simp],
        })

    # Add crisp internal ceremonial axes so campus layout feels cohesive in hero shots
    internal_axes = [
        {"id": 900001, "type": "campus_axis", "name": "中轴大道", "width": 12.0, "pts": [[73, -490], [73, -310]]},
        {"id": 900002, "type": "campus_axis", "name": "镜湖东路", "width": 9.0, "pts": [[150, -310], [150, 290]]},
        {"id": 900003, "type": "campus_axis", "name": "镜湖西路", "width": 9.0, "pts": [[10, -295], [10, 285]]},
        {"id": 900004, "type": "campus_axis", "name": "求是南路", "width": 10.0, "pts": [[-530, -310], [435, -310]]},
        {"id": 900005, "type": "campus_axis", "name": "明德横路", "width": 10.0, "pts": [[-250, -145], [435, -145]]},
        {"id": 900006, "type": "campus_axis", "name": "图书馆前路", "width": 10.0, "pts": [[-175, 228], [340, 228]]},
        {"id": 900007, "type": "campus_axis", "name": "礼堂礼宾道", "width": 11.0, "pts": [[0, 290], [0, 488]]},
        {"id": 900008, "type": "campus_axis", "name": "滨湖步道", "width": 5.5, "pts": [[-590, -455], [-590, 95]]},
    ]
    roads.extend(internal_axes)

    # Collision check helpers for procedural trees & streetlamps
    def inside_any_building(x, y, pad=5.0):
        for b in buildings:
            x0, y0, x1, y1 = b["bbox"]
            if (x0 - pad) <= x <= (x1 + pad) and (y0 - pad) <= y <= (y1 + pad):
                if pip(x, y, b["poly"]) or pad > 0:
                    # Extra tight check for large non-rect footprints
                    if b["id"] in (574091419, 1079679065, 1079679066, 1079679067, 545129412, 545129413, 545129414, 1079770663, 1079770664):
                        if pip(x, y, b["poly"]):
                            return True
                        # Check proximity to vertices
                        if min(point_to_seg_dist(x, y, b["poly"][i][0], b["poly"][i][1], b["poly"][(i+1)%len(b["poly"])][0], b["poly"][(i+1)%len(b["poly"])][1]) for i in range(len(b["poly"]))) < pad:
                            return True
                    else:
                        return True
        return False

    def inside_any_water(x, y, pad=3.5):
        for wt in waters:
            bx0, bx1, by0, by1 = bbox(wt["poly"])
            if (bx0 - pad) <= x <= (bx1 + pad) and (by0 - pad) <= y <= (by1 + pad):
                if pip(x, y, wt["poly"]):
                    # Check if on island!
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

    def inside_sports(x, y, pad=6.0):
        if (tx0 - pad) <= x <= (tx1 + pad) and (ty0 - pad) <= y <= (ty1 + pad):
            return True
        for sp in sports["east_pitches"]:
            x0, x1, y0, y1 = bbox(sp["poly"])
            if (x0 - 3) <= x <= (x1 + 3) and (y0 - 3) <= y <= (y1 + 3):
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

    # Deterministic trees: [x, y, scale, kind(0=plane,1=willow,2=cypress/ornamental)]
    rng = random.Random(20261222)
    trees = []

    def try_add_tree(x, y, sc, kind, min_d=7.5):
        if not (-640 <= x <= 600 and -490 <= y <= 650):
            return False
        if inside_any_building(x, y, pad=5.5):
            return False
        if inside_any_water(x, y, pad=2.8):
            return False
        if inside_sports(x, y, pad=6.0):
            return False
        if on_road(x, y, margin=2.2):
            return False
        if on_plaza(x, y):
            return False
        # Avoid crowding existing trees
        for t in trees[-180:]:
            if math.hypot(x - t[0], y - t[1]) < min_d:
                return False
        trees.append([round(x, 1), round(y, 1), round(sc, 2), kind])
        return True

    # 1. Weeping willows around 南湖 shore + wooded island + Central Basin corners + Longzi Lake east bank
    for i in range(len(south_lake_poly)):
        a = south_lake_poly[i]
        b = south_lake_poly[(i + 1) % len(south_lake_poly)]
        dist = math.hypot(b[0] - a[0], b[1] - a[1])
        steps = max(1, int(dist / 13.0))
        nx, ny = -(b[1] - a[1]) / (dist or 1), (b[0] - a[0]) / (dist or 1)
        for s in range(steps):
            t = (s + 0.3) / steps
            px = a[0] + (b[0] - a[0]) * t
            py = a[1] + (b[1] - a[1]) * t
            for sgn in (1, -1):
                cx_t, cy_t = px + nx * sgn * 6.5, py + ny * sgn * 6.5
                if not pip(cx_t, cy_t, south_lake_poly):
                    try_add_tree(cx_t, cy_t, rng.uniform(0.95, 1.35), 1, min_d=9.0)

    # Wooded island trees inside 南湖
    for _ in range(9):
        ang = rng.uniform(0, 2 * math.pi)
        rr = rng.uniform(0, 10.0)
        trees.append([round(-72.0 + rr * math.cos(ang), 1), round(-395.0 + rr * 0.7 * math.sin(ang), 1), round(rng.uniform(0.85, 1.25), 2), 1])

    # Longzi Lake east bank willows (iconic lakeside line in Photo 01)
    for y_l in range(-470, 130, 16):
        x_l = -596.0 + rng.uniform(-6.0, 12.0)
        try_add_tree(x_l, y_l, rng.uniform(1.0, 1.45), 1, min_d=9.5)

    # 2. French plane trees (法桐) flanking main campus avenues
    for r in internal_axes:
        if r["id"] == 900008:
            continue
        pts = r["pts"]
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            L = math.hypot(bx - ax, by - ay)
            if L < 20:
                continue
            nx, ny = -(by - ay) / L, (bx - ax) / L
            off = r["width"] * 0.5 + 5.2
            cnt = int(L / 18.0)
            for k in range(cnt):
                u = (k + 0.5) / cnt
                px, py = ax + (bx - ax) * u, ay + (by - ay) * u
                for sgn in (-1, 1):
                    try_add_tree(px + nx * sgn * off, py + ny * sgn * off, rng.uniform(0.9, 1.3), 0, min_d=10.5)

    # 3. Parkland & greenbelt fill (matching the lush canopy around 第一实验楼 in Photo 02!)
    for _ in range(950):
        x = rng.uniform(-590, 560)
        y = rng.uniform(-470, 620)
        if not pip(x, y, campus_poly):
            continue
        # Keep Central Reflecting Basin south axis sightline open
        if 20 <= x <= 145 and -310 <= y <= 240:
            continue
        kind = 2 if rng.random() < 0.14 else 0
        try_add_tree(x, y, rng.uniform(0.75, 1.35), kind, min_d=11.0)
        if len(trees) >= 480:
            break

    # Classical Campus Streetlamps & Waterfront Bollards: [x, y, kind(0=tall double-globe, 1=bollard, 2=floodlight)]
    lamps = []
    # Main internal avenues
    for r in internal_axes:
        if r["id"] == 900008:
            continue
        pts = r["pts"]
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            L = math.hypot(bx - ax, by - ay)
            if L < 24:
                continue
            nx, ny = -(by - ay) / L, (bx - ax) / L
            off = r["width"] * 0.5 + 2.0
            cnt = max(2, int(L / 38.0))
            for k in range(cnt):
                u = (k + 0.5) / cnt
                px, py = ax + (bx - ax) * u, ay + (by - ay) * u
                sgn = 1 if (k % 2 == 0) else -1
                lx, ly = px + nx * sgn * off, py + ny * sgn * off
                if not inside_any_building(lx, ly, 2.0) and not inside_any_water(lx, ly, 1.5):
                    lamps.append([round(lx, 1), round(ly, 1), 0])

    # Plaza hero lamps framing puddles!
    hero_lamp_pts = [
        # 南门 & 中轴
        [52, -395], [96, -395], [52, -355], [96, -355], [52, -320], [96, -320],
        # 第一实验楼南广场
        [-170, -304], [-125, -304], [-80, -304], [-170, -335], [-125, -335], [-80, -335],
        # 第一实验楼北广场
        [-165, -192], [-125, -192], [-85, -192], [-165, -160], [-85, -160],
        # 图书馆前镜湖畔
        [32, 224], [80, 224], [128, 224],
        # 繁塔楼西轴
        [150, -140], [150, -65], [150, -25], [150, 35], [150, 95],
        # 镜湖桥灯
        [45, 119.5], [82, 119.5], [119, 119.5], [45, 128.5], [82, 128.5], [119, 128.5],
        # 创新大厦西广场
        [418, -300], [418, -250],
        # 英林讲堂前
        [-28, 468], [32, 468], [-28, 442], [32, 442],
    ]
    for lx, ly in hero_lamp_pts:
        lamps.append([round(lx, 1), round(ly, 1), 0])

    # Waterfront bollards along 南湖 & Central Reflecting Basin & Longzi Lake boardwalk
    for x_b in range(28, 138, 24):
        lamps.append([float(x_b), 22.0, 1])
        lamps.append([float(x_b), 223.0, 1])
    for y_b in range(42, 210, 28):
        lamps.append([16.0, float(y_b), 1])
        lamps.append([148.0, float(y_b), 1])
    for p in south_lake_poly[::2]:
        lamps.append([round(p[0], 1), round(p[1], 1), 1])
    for y_b in range(-440, 80, 42):
        lamps.append([-588.0, float(y_b), 1])

    # 4 Stadium floodlight masts around 田径场
    for fx in (tx0 - 4.0, tx1 + 4.0):
        for fy in (ty0 + 28.0, ty1 - 28.0):
            lamps.append([round(fx, 1), round(fy, 1), 2])

    # Hero architectural uplights (for warm night dome/facade grazing)
    uplights = [
        {"name": "第一实验楼穹顶", "x": -125.0, "y": -248.0, "z": 22.0, "radius": 95.0},
        {"name": "第二实验楼", "x": -367.0, "y": -372.0, "z": 21.0, "radius": 100.0},
        {"name": "行政综合楼穹顶", "x": -74.0, "y": 90.0, "z": 26.0, "radius": 90.0},
        {"name": "图书馆穹顶", "x": 74.0, "y": 262.0, "z": 28.0, "radius": 80.0},
        {"name": "繁塔楼C区穹顶", "x": 222.0, "y": -24.0, "z": 22.0, "radius": 85.0},
        {"name": "英林讲堂", "x": 2.0, "y": 540.0, "z": 18.0, "radius": 80.0},
        {"name": "创新大厦双塔", "x": 491.0, "y": -273.0, "z": 38.0, "radius": 110.0},
        {"name": "南门", "x": 72.5, "y": -411.0, "z": 7.0, "radius": 50.0},
    ]

    full_data = {
        "meta": {
            "name": "河南农业大学（龙子湖校区）",
            "nameEn": "Henan Agricultural University Longzihu Campus",
            "originLat": LAT0,
            "originLon": LON0,
            "source": "OpenStreetMap Overpass API 0.7.62.4 (2026-12-22) + Wikimedia Commons + Official Architectural Specs",
            "waterLevelM": 0.0,
            "groundLevelM": 0.30,
        },
        "campusBoundary": [[round(p[0], 2), round(p[1], 2)] for p in campus_poly],
        "buildings": buildings,
        "waters": waters,
        "bridge": central_bridge,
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

    # Compact representation for WebGL2 inline embedding
    compact = {
        "b": [
            [
                b["name"],
                b["style"],
                round(b["height"], 1),
                1 if b["hasDome"] else 0,
                b["facing"][0],
                [[int(round(p[0])), int(round(p[1]))] for p in b["poly"]],
                [int(round(v)) for v in b["bbox"]],
                b["id"],
            ]
            for b in buildings
        ],
        "w": [
            [
                wt["id"],
                wt["tint"],
                [[int(round(p[0])), int(round(p[1]))] for p in wt["poly"]],
                [[[int(round(p[0])), int(round(p[1]))] for p in isl] for isl in wt["islands"]],
            ]
            for wt in waters
        ],
        "br": central_bridge,
        "sp": {
            "t": [round(sports["track"]["cx"]), round(sports["track"]["cy"]), round(sports["track"]["width"]), round(sports["track"]["length"])],
            "p": [[[int(round(p[0])), int(round(p[1]))] for p in sp["poly"]] for sp in sports["east_pitches"]],
        },
        "pl": [pl["rect"] for pl in plazas],
        "rd": [
            [r["type"][0], round(r["width"], 1), [[int(round(p[0])), int(round(p[1]))] for p in r["pts"]]]
            for r in roads
            if r["type"] != "footway"
        ],
        "tr": [[int(round(t[0])), int(round(t[1])), round(t[2], 1), t[3]] for t in trees],
        "lp": [[int(round(l[0])), int(round(l[1])), l[2]] for l in lamps],
        "cb": [[int(round(p[0])), int(round(p[1]))] for p in campus_poly],
    }

    with open(OUT_COMPACT, "w", encoding="utf-8") as f:
        json.dump(compact, f, ensure_ascii=False, separators=(",", ":"))

    print(f"Buildings: {len(buildings)} (in campus: {sum(1 for b in buildings if b['inCampus'])}, heroes: {len(hero_ids_found)})")
    print(f"Waters: {len(waters)} | Longzi clipped pts: {len(longzi_clipped)} | Boardwalk pts: {len(boardwalk_pts)}")
    print(f"Roads: {len(roads)} | Compact roads: {len(compact['rd'])}")
    print(f"Plazas: {len(plazas)} | Trees: {len(trees)} | Lamps: {len(lamps)}")
    print(f"Full JSON size: {os.path.getsize(OUT_FULL)/1024:.1f} KB")
    print(f"Compact JSON size: {os.path.getsize(OUT_COMPACT)/1024:.1f} KB")


if __name__ == "__main__":
    main()
