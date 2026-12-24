#!/usr/bin/env python3
"""
Henan Agricultural University Longzihu Campus (河南农业大学龙子湖校区)
Blender 4.2 / 4.3 Cycles GPU Cinema Pipeline Builder (v5 A100 Cinema Edition)

Key upgrades over v4:
- Photo-grounded v5 PBR textures (`generate_pbr_textures.py`, pure Pillow):
  ashlar limestone, diamond slate tiles, weathered vertical-stain quay walls,
  flamed grey granite slabs w/ puddle masks, asphalt, cream-sandstone East Dorms,
  illuminated `南苑餐厅` vertical louvered sign & 1F retail storefront strips.
- Botanical alpha-cutout trees (3,600 instances across 5 shared species meshes):
  curved crossed leaf-twig cards w/ 512px RGBA cutout leaf atlases (`plane`,
  `willow`, `pine`, `autumn` shrub accents).
- Monumental tri-arch South Gate (`南大门`, photo-6: 3 true semicircular Roman
  arches, paired fluted columns, rusticated courses, flat stepped attic parapet,
  NO black slate roof, oval landscaped island, white entrance fence).
- Arched upper hero windows & triumphal arched porticos (photo-1/2/3), dark
  weathered bronze-slate Library/Exp/Fanta domes (`HENAU_DomeShell`), Fanta south
  portico + manicured emerald meadow (photo-7), continuous carved stone baluster
  railings & algae-stained quay walls along Mirror Lake & Fanta Canal.
- Nanyuan Canteen (`第一餐厅`, photo-4): muted tan-stone L-wings, vertical
  louvered golden `南苑餐厅` sign tower, cantilevered glass-and-concrete pergola
  skylight canopy + stairs, lit 1F retail shopfronts reflecting on wet granite.
- A100 OptiX profile (`--a100_optix`): 2K PBR, Z18 orthophoto, transparent
  bounces=24, OptiX RGB_ALBEDO_NORMAL denoiser, 8x 4K @ 256 spp showcase.
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys

try:
    import bpy
    import bmesh
    from mathutils import Vector, Euler, Matrix
except ImportError:
    print("NOTE: This script must be run inside Blender (bpy).")
    bpy = None


WEATHER_DEFAULTS = {
    "clear":      {"wet": 0.04, "rain": 0.00, "fog": 0.12, "cloud": 0.10},
    "overcast":   {"wet": 0.16, "rain": 0.00, "fog": 0.28, "cloud": 0.78},
    "rainy_day":  {"wet": 0.94, "rain": 0.55, "fog": 0.34, "cloud": 0.94},
    "light_rain": {"wet": 0.76, "rain": 0.42, "fog": 0.38, "cloud": 0.88},
    "heavy_rain": {"wet": 0.96, "rain": 0.92, "fog": 0.48, "cloud": 0.96},
    "mist":       {"wet": 0.28, "rain": 0.00, "fog": 0.72, "cloud": 0.55},
    "snow":       {"wet": 0.32, "rain": 0.00, "fog": 0.38, "cloud": 0.82},
}

# Material slot index mapping for multi-material architectural & ground meshes (v5)
MAT_KEYS = [
    "limestone",        # 0
    "trim",             # 1
    "slate",            # 2
    "bronze",           # 3
    "glass",            # 4
    "room_warm",        # 5
    "room_cool",        # 6
    "room_dark",        # 7
    "skylight",         # 8
    "dorm_ochre",       # 9
    "highrise",         # 10
    "curtain_glass",    # 11
    "footway",          # 12
    "curb",             # 13
    "lane_mark",        # 14
    "dorm_terracotta",  # 15
    "canteen_glass",    # 16
    "solar_panel",      # 17
    "hedge",            # 18
    "court_red",        # 19
    "fence",            # 20
    "dome_shell",       # 21
    "quay_wall",        # 22
    "dorm_sandstone",   # 23
    "nanyuan_sign",     # 24
    "retail_strip",     # 25
    "meadow",           # 26
    "forest_floor",     # 27
    "riparian_bank",    # 28
    "urban_paving",     # 29
    "building_apron",   # 30
    "viaduct_concrete", # 31
]
M_STONE = 0
M_TRIM = 1
M_SLATE = 2
M_BRONZE = 3
M_GLASS = 4
M_LIT_W = 5
M_LIT_C = 6
M_DARK = 7
M_SKY = 8
M_DORM = 9
M_HIGH = 10
M_CURT = 11
M_FOOT = 12
M_CURB = 13
M_MARK = 14
M_TERRA = 15
M_CANT_G = 16
M_SOLAR = 17
M_HEDGE = 18
M_COURT_R = 19
M_FENCE = 20
M_DOME = 21
M_QUAY = 22
M_SAND = 23
M_NANYUAN_SIGN = 24
M_RETAIL = 25
M_MEADOW = 26
M_FOREST = 27
M_BANK = 28
M_URBAN = 29
M_APRON = 30
M_VIADUCT = 31


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser(description="HENAU Longzihu v6 Solid-Ground DEM Blender 4.2 Cycles Builder")
    p.add_argument("--data", default="../data/campus_data.json")
    p.add_argument("--sat_image", default="", help="Unused on v6 ground mesh (kept for CLI backwards compatibility)")
    p.add_argument("--sat_meta", default="", help="Optional metadata override; v6 derives bounds from elevationGrid")
    p.add_argument("--pbr_dir", default="/tmp/henau_pbr_v6")
    p.add_argument("--pbr_size", type=int, default=2048)
    p.add_argument("--a100_optix", action="store_true", help="Enable OptiX raytracing + GPU OIDN + transparent_bounces=24")
    p.add_argument("--out_dir", default="./outputs")
    p.add_argument("--time", type=float, default=15.25)
    p.add_argument("--weather", default="clear", choices=list(WEATHER_DEFAULTS.keys()))
    p.add_argument("--wetness", type=float, default=-1.0)
    p.add_argument("--rain", type=float, default=-1.0)
    p.add_argument("--fog", type=float, default=-1.0)
    p.add_argument("--shot", default="aerial_hero_dji", choices=[
        "aerial_hero_dji", "south_gate_rainy", "mirror_lake_rainy", "nanyuan_canteen_rainy",
        "east_dorms_canteens", "central_park_walkways",
        "longzi_golden", "library_mirror_blue", "fanta_rainy_night",
        "admin_twilight", "cable_bridge_panorama", "south_gate", "exp1_courtyard", "all"
    ])
    p.add_argument("--showcase", action="store_true", help="Build ONCE and render 8 signature v6 shots")
    p.add_argument("--skip_existing", action="store_true", help="Resume showcase by skipping already-rendered PNGs")
    p.add_argument("--resolution", default="1920x1080")
    p.add_argument("--samples", type=int, default=96)
    p.add_argument("--fast_preview", action="store_true", help="Fast CPU QA settings (16 spp, capped bounces, 1K PBR)")
    p.add_argument("--export_blend", action="store_true")
    p.add_argument("--export_glb", action="store_true")
    p.add_argument("--export_assets", action="store_true", help="Alias for --export_blend --export_glb")
    p.add_argument("--render_video", action="store_true")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--duration", type=float, default=6.0)
    return p.parse_args(argv)


def ensure_pbr_textures(pbr_dir, pbr_size):
    required = (
        "ashlar_limestone_albedo.png",
        "canteen_nanyuan_sign.png",
        "turf_grass_albedo.png",
        "paver_brick_albedo.png",
        "forest_mulch_albedo.png",
    )
    if all(os.path.exists(os.path.join(pbr_dir, r)) for r in required):
        return
    gen_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "generate_pbr_textures.py")
    if os.path.exists(gen_script):
        print(f"[PBR] Missing v6 textures in {pbr_dir}; generating {pbr_size}px maps ...")
        os.makedirs(pbr_dir, exist_ok=True)
        subprocess.run([sys.executable, gen_script, "--out_dir", pbr_dir, "--size", str(pbr_size)], check=True)
    else:
        print(f"[PBR] Warning: {gen_script} not found; falling back to procedural materials.")


def set_bsdf(bsdf, names, value):
    if isinstance(names, str):
        names = [names]
    for n in names:
        if n in bsdf.inputs:
            bsdf.inputs[n].default_value = value
            return bsdf.inputs[n]
    return None


def get_bsdf_input(bsdf, names):
    if isinstance(names, str):
        names = [names]
    for n in names:
        if n in bsdf.inputs:
            return bsdf.inputs[n]
    return None


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def get_collection(name):
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    return col


def link_obj(obj, col):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def zhengzhou_sun(hour):
    """Solar elevation/azimuth at 34.7995°N, 113.8160°E (late spring)."""
    lat = math.radians(34.7995)
    decl = math.radians(16.5)
    ha = math.radians((hour - 12.0) * 15.0)
    sin_e = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(ha)
    elev = math.asin(max(-1.0, min(1.0, sin_e)))
    cos_az = (math.sin(decl) - math.sin(lat) * sin_e) / (math.cos(lat) * math.cos(elev) + 1e-6)
    az = math.acos(max(-1.0, min(1.0, cos_az)))
    if ha > 0:
        az = 2.0 * math.pi - az
    elev_deg = math.degrees(elev)
    night = max(0.0, min(1.0, (7.0 - elev_deg) / 13.0))
    return elev, az, elev_deg, night


# ---------------------------------------------------------------------------
# Fast 2D geometry helpers & deterministic terrain elevation
# ---------------------------------------------------------------------------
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


def point_seg_dist2(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    ex, ey = ax + t * dx, ay + t * dy
    return (px - ex) ** 2 + (py - ey) ** 2


class TerrainHeight:
    """v6 deterministic elevation query: real AWS/Open-Meteo DEM + engineered bare-earth grading + Cultural Hill + parkMounds + levees."""

    def __init__(self, data):
        ch = data.get("culturalHill", {})
        self.ridge = ch.get("ridge", [])
        self.flat_rects = ch.get("flatten_rects", [])
        self.summit = ch.get("summitPlatform")
        self.peak_h = float(ch.get("peak_height", 18.2))
        self.dem = data.get("elevationGrid")
        self.mounds = data.get("groundParcels", {}).get("parkMounds", [])
        self.campus_poly = data.get("campusBoundary", [])
        self.waters = []
        self.river_poly = None
        for wt in data.get("waters", []):
            poly = wt["poly"]
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            isls = []
            for isl in wt.get("islands", []):
                ixs = [p[0] for p in isl]
                iys = [p[1] for p in isl]
                isls.append((min(ixs), max(ixs), min(iys), max(iys), isl))
            self.waters.append((wt["id"], wt.get("tint", "lake"), min(xs), max(xs), min(ys), max(ys), poly, isls))
            if wt["id"] == "jialu_branch_river":
                self.river_poly = poly
        self.lib_t = data["heroLandmarks"]["library_palace"]["terrace"]
        self.flat_boxes = []
        for pl in data.get("plazas", []):
            self.flat_boxes.append(pl["rect"])
        for pk in data.get("parkingLots", []):
            self.flat_boxes.append(pk["rect"])
        tr = data.get("sports", {}).get("track")
        if tr:
            self.flat_boxes.append([tr["cx"] - 72, tr["cy"] - 98, tr["cx"] + 62, tr["cy"] + 98])
        for c in data.get("sports", {}).get("east_courts", []):
            self.flat_boxes.append(c["rect"])

    def dem_raw(self, x, y):
        d = self.dem
        if not d:
            return 0.0
        x0, x1, y0, y1 = d["xMin"], d["xMax"], d["yMin"], d["yMax"]
        nx, ny = d["nx"], d["ny"]
        grid = d["grid"]
        fx = max(0.0, min(nx - 1.0001, (x - x0) / (x1 - x0) * (nx - 1)))
        fy = max(0.0, min(ny - 1.0001, (y - y0) / (y1 - y0) * (ny - 1)))
        ix, iy = int(fx), int(fy)
        tx, ty = fx - ix, fy - iy
        v00 = grid[iy][ix]
        v10 = grid[iy][ix + 1]
        v01 = grid[iy + 1][ix]
        v11 = grid[iy + 1][ix + 1]
        return (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (v01 * (1.0 - tx) + v11 * tx) * ty

    def hill_z(self, x, y):
        if not (-225 <= x <= 265 and 175 <= y <= 465):
            return 0.0
        for x0, y0, x1, y1 in self.flat_rects:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return 0.0
        dx_f = max(0.0, 8.0 - x, x - 140.0)
        dy_f = max(0.0, 200.0 - y, y - 312.0)
        d_flat = math.hypot(dx_f, dy_f)
        flat_mul = min(1.0, d_flat / 14.0)
        flat_mul = flat_mul * flat_mul * (3.0 - 2.0 * flat_mul)

        best = 0.0
        for i in range(len(self.ridge) - 1):
            ax, ay, ah, aw = self.ridge[i]
            bx, by, bh, bw = self.ridge[i + 1]
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy or 1.0
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / l2))
            px, py = ax + t * dx, ay + t * dy
            h = ah + t * (bh - ah)
            w = aw + t * (bw - aw)
            d = math.hypot(x - px, y - py)
            if d < w:
                u = 1.0 - d / w
                s = u * u * (3.0 - 2.0 * u)
                val = h * s
                if val > best:
                    best = val
        if best > 0.2:
            best += (math.sin(x * 0.07) * math.cos(y * 0.06) * 0.72 + math.sin((x + y) * 0.04) * 0.45) * (best / self.peak_h)
        # Level summit pad smoothly for the octagonal viewing pavilion!
        if self.summit:
            scx, scy, sr = self.summit["cx"], self.summit["cy"], self.summit["r"]
            ds = math.hypot(x - scx, y - scy)
            if ds < sr + 6.0 and best > 8.0:
                target = self.peak_h - 0.55
                k = 1.0 if ds <= sr else max(0.0, 1.0 - (ds - sr) / 6.0)
                k = k * k * (3.0 - 2.0 * k)
                best = best * (1.0 - k) + target * k
        return max(0.0, best * flat_mul)

    def mound_z(self, x, y):
        if not self.mounds or not (-225 <= x <= 75 and -460 <= y <= 25):
            return 0.0
        mz = 0.0
        for cx, cy, rx, ry, peak in self.mounds:
            u = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
            if u < 1.0:
                t = 1.0 - u
                val = peak * (t * t)
                if val > mz:
                    mz = val
        return mz

    def levee_z(self, x, y):
        if not self.river_poly or y < 345.0 or x < -375.0 or x > 745.0:
            return 0.0
        # Keep campus graded flat zone (track, Yinglin, NW academic) unobstructed
        if -305.0 <= x <= 575.0 and y <= 638.0:
            return 0.0
        poly = self.river_poly
        d_min = 999.0
        n = len(poly)
        for i in range(n):
            ax, ay = poly[i]
            bx, by = poly[(i + 1) % n]
            d = math.sqrt(point_seg_dist2(x, y, ax, ay, bx, by))
            if d < d_min:
                d_min = d
        if 1.0 <= d_min <= 22.0:
            u = 1.0 - abs(d_min - 9.0) / 13.0
            if u > 0.0:
                return 0.95 * (u * u * (3.0 - 2.0 * u))
        return 0.0

    def outer_dem_z(self, x, y):
        # Graded zero across core campus + Longzi east bank pad; feather gently over 65m to outer plain!
        dx = max(0.0, -595.0 - x, x - 630.0)
        dy = max(0.0, -490.0 - y, y - 650.0)
        dist = math.hypot(dx, dy)
        if dist <= 0.0:
            return 0.0
        w = min(1.0, dist / 65.0)
        w = w * w * (3.0 - 2.0 * w)
        raw = self.dem_raw(x, y) * 0.58
        raw = max(-0.55, min(2.2, raw))
        return raw * w

    def near_water_dist(self, x, y, max_d=14.0):
        best = max_d + 1.0
        for wid, tint, x0, x1, y0, y1, poly, isls in self.waters:
            if not (x0 - max_d <= x <= x1 + max_d and y0 - max_d <= y <= y1 + max_d):
                continue
            n = len(poly)
            for i in range(n):
                ax, ay = poly[i]
                bx, by = poly[(i + 1) % n]
                d = math.sqrt(point_seg_dist2(x, y, ax, ay, bx, by))
                if d < best:
                    best = d
        return best

    def z(self, x, y, include_basins=True):
        hz = self.hill_z(x, y)
        if not include_basins:
            return max(0.0, hz + self.mound_z(x, y) + self.outer_dem_z(x, y))
        for wid, tint, x0, x1, y0, y1, poly, isls in self.waters:
            if x0 <= x <= x1 and y0 <= y <= y1 and pip(x, y, poly):
                for ix0, ix1, iy0, iy1, ipoly in isls:
                    if ix0 <= x <= ix1 and iy0 <= y <= iy1 and pip(x, y, ipoly):
                        return 1.25
                if wid == "reflecting_canal":
                    return -0.95
                if wid == "jialu_branch_river":
                    return -2.8
                return -2.2
        if hz > 0.05:
            return hz
        mz = self.mound_z(x, y)
        if mz > 0.01:
            return mz
        # Feather outer DEM down to 0 near water shorelines so lakes never float/clip!
        oz = self.outer_dem_z(x, y)
        if oz != 0.0:
            dw = self.near_water_dist(x, y, 24.0)
            if dw < 24.0:
                fk = max(0.0, (dw - 3.0) / 21.0)
                oz *= fk * fk * (3.0 - 2.0 * fk)
        return oz + self.levee_z(x, y)

    def surface_z(self, x, y):
        """Ground height for placing trees/lamps/props (never negative)."""
        return max(0.0, self.z(x, y, include_basins=True))



# ---------------------------------------------------------------------------
# Fast multi-material BMesh builder helpers
# ---------------------------------------------------------------------------
class MultiBM:
    """Accumulate faces with per-face material indices, UV, and smooth flags."""

    def __init__(self):
        self.bm = bmesh.new()
        self.uv = self.bm.loops.layers.uv.new("UVMap")
        self.explicit_uv_faces = set()

    def _add_face(self, verts, mat_idx, smooth=False):
        try:
            f = self.bm.faces.new(verts)
            f.material_index = mat_idx
            f.smooth = smooth
            return f
        except ValueError:
            return None

    def box(self, x0, y0, z0, x1, y1, z1, mat_idx):
        if x1 <= x0 or y1 <= y0 or z1 <= z0:
            return
        v = [
            self.bm.verts.new((x0, y0, z0)), self.bm.verts.new((x1, y0, z0)),
            self.bm.verts.new((x1, y1, z0)), self.bm.verts.new((x0, y1, z0)),
            self.bm.verts.new((x0, y0, z1)), self.bm.verts.new((x1, y0, z1)),
            self.bm.verts.new((x1, y1, z1)), self.bm.verts.new((x0, y1, z1)),
        ]
        for idxs in (
            (0, 3, 2, 1), (4, 5, 6, 7),
            (0, 1, 5, 4), (1, 2, 6, 5),
            (2, 3, 7, 6), (3, 0, 4, 7),
        ):
            self._add_face([v[i] for i in idxs], mat_idx)

    def box_c(self, cx, cy, z0, sx, sy, sz, mat_idx):
        self.box(cx - sx * 0.5, cy - sy * 0.5, z0, cx + sx * 0.5, cy + sy * 0.5, z0 + sz, mat_idx)

    def quad(self, p0, p1, p2, p3, mat_idx, smooth=False):
        vs = [self.bm.verts.new(p) for p in (p0, p1, p2, p3)]
        return self._add_face(vs, mat_idx, smooth)

    def quad_uv(self, p0, p1, p2, p3, uv0, uv1, uv2, uv3, mat_idx, smooth=False):
        vs = [self.bm.verts.new(p) for p in (p0, p1, p2, p3)]
        f = self._add_face(vs, mat_idx, smooth)
        if f is not None:
            for loop, uv in zip(f.loops, (uv0, uv1, uv2, uv3)):
                loop[self.uv].uv = uv
            self.explicit_uv_faces.add(f)
        return f

    def prism_poly(self, poly2d, z0, z1, mat_idx, cap_top=True, cap_bot=False):
        n = len(poly2d)
        if n < 3:
            return
        bot = [self.bm.verts.new((p[0], p[1], z0)) for p in poly2d]
        top = [self.bm.verts.new((p[0], p[1], z1)) for p in poly2d]
        for i in range(n):
            j = (i + 1) % n
            self._add_face((bot[i], bot[j], top[j], top[i]), mat_idx)
        if cap_top:
            self._add_face(top, mat_idx)
        if cap_bot:
            self._add_face(list(reversed(bot)), mat_idx)

    def frustum(self, cx, cy, z0, r0, r1, h, segs, mat_idx, smooth=True, cap_top=True, cap_bot=False, rot=0.0):
        bot = []
        top = []
        for i in range(segs):
            a = rot + 2.0 * math.pi * i / segs
            ca, sa = math.cos(a), math.sin(a)
            bot.append(self.bm.verts.new((cx + r0 * ca, cy + r0 * sa, z0)))
            top.append(self.bm.verts.new((cx + r1 * ca, cy + r1 * sa, z0 + h)))
        for i in range(segs):
            j = (i + 1) % segs
            self._add_face((bot[i], bot[j], top[j], top[i]), mat_idx, smooth=smooth)
        if cap_top and r1 > 1e-4:
            self._add_face(top, mat_idx, smooth=False)
        if cap_bot and r0 > 1e-4:
            self._add_face(list(reversed(bot)), mat_idx, smooth=False)

    def hip_roof(self, x0, y0, x1, y1, z0, rh, inset_ratio, mat_idx):
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        sx, sy = x1 - x0, y1 - y0
        if sx >= sy:
            ix = min(sx * 0.42, sy * inset_ratio)
            iy = sy * 0.42
        else:
            iy = min(sy * 0.42, sx * inset_ratio)
            ix = sx * 0.42
        b = [
            self.bm.verts.new((x0, y0, z0)), self.bm.verts.new((x1, y0, z0)),
            self.bm.verts.new((x1, y1, z0)), self.bm.verts.new((x0, y1, z0)),
        ]
        t = [
            self.bm.verts.new((x0 + ix, y0 + iy, z0 + rh)),
            self.bm.verts.new((x1 - ix, y0 + iy, z0 + rh)),
            self.bm.verts.new((x1 - ix, y1 - iy, z0 + rh)),
            self.bm.verts.new((x0 + ix, y1 - iy, z0 + rh)),
        ]
        for i in range(4):
            j = (i + 1) % 4
            self._add_face((b[i], b[j], t[j], t[i]), mat_idx)
        self._add_face(t, mat_idx)

    def to_object(self, name, mats, col, auto_uv_scale=0.0):
        bmesh.ops.recalc_face_normals(self.bm, faces=self.bm.faces)
        if auto_uv_scale > 0.0:
            uv_layer = self.uv
            exp_faces = self.explicit_uv_faces
            for f in self.bm.faces:
                if f in exp_faces:
                    continue
                n = f.normal
                ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
                for l in f.loops:
                    co = l.vert.co
                    if az >= ax and az >= ay:
                        l[uv_layer].uv = (co.x * auto_uv_scale, co.y * auto_uv_scale)
                    elif ax >= ay:
                        l[uv_layer].uv = (co.y * auto_uv_scale, co.z * auto_uv_scale)
                    else:
                        l[uv_layer].uv = (co.x * auto_uv_scale, co.z * auto_uv_scale)
        mesh = bpy.data.meshes.new(name)
        self.bm.to_mesh(mesh)
        self.bm.free()
        for k in MAT_KEYS:
            mesh.materials.append(mats[k])
        obj = bpy.data.objects.new(name, mesh)
        link_obj(obj, col)
        return obj


# ---------------------------------------------------------------------------
# Parametric Beaux-Arts architectural components (photo-accurate details!)
# ---------------------------------------------------------------------------
def bm_arch_head(mb, cx, cy, z_spring, rad, off_bak, off_gls, off_trm, facing, im, segs=8):
    """True semicircular arched window head with dark recessed backing, glass, and carved voussoir trim."""
    along_x = facing in ("S", "N")
    sgn = -1.0 if facing in ("S", "W") else 1.0
    if along_x:
        yb, yg, yt = cy + sgn * off_bak, cy + sgn * off_gls, cy + sgn * off_trm
        cb = mb.bm.verts.new((cx, yb, z_spring))
        cg = mb.bm.verts.new((cx, yg, z_spring))
        ring_b = [mb.bm.verts.new((cx + rad * math.cos(math.pi * i / segs), yb, z_spring + rad * math.sin(math.pi * i / segs))) for i in range(segs + 1)]
        ring_g = [mb.bm.verts.new((cx + rad * math.cos(math.pi * i / segs), yg, z_spring + rad * math.sin(math.pi * i / segs))) for i in range(segs + 1)]
        for i in range(segs):
            if facing == "S":
                mb._add_face((cb, ring_b[i + 1], ring_b[i]), im)
                mb._add_face((cg, ring_g[i + 1], ring_g[i]), M_GLASS)
            else:
                mb._add_face((cb, ring_b[i], ring_b[i + 1]), im)
                mb._add_face((cg, ring_g[i], ring_g[i + 1]), M_GLASS)
            a0, a1 = math.pi * i / segs, math.pi * (i + 1) / segs
            am = 0.5 * (a0 + a1)
            ro = rad + 0.22
            mb.box_c(cx + ro * math.cos(am), 0.5 * (cy + yt), z_spring + ro * math.sin(am) - 0.14, max(0.32, rad * 0.45), abs(yt - cy), 0.28, M_TRIM)
    else:
        xb, xg, xt = cx + sgn * off_bak, cx + sgn * off_gls, cx + sgn * off_trm
        cb = mb.bm.verts.new((xb, cy, z_spring))
        cg = mb.bm.verts.new((xg, cy, z_spring))
        ring_b = [mb.bm.verts.new((xb, cy + rad * math.cos(math.pi * i / segs), z_spring + rad * math.sin(math.pi * i / segs))) for i in range(segs + 1)]
        ring_g = [mb.bm.verts.new((xg, cy + rad * math.cos(math.pi * i / segs), z_spring + rad * math.sin(math.pi * i / segs))) for i in range(segs + 1)]
        for i in range(segs):
            if facing == "W":
                mb._add_face((cb, ring_b[i], ring_b[i + 1]), im)
                mb._add_face((cg, ring_g[i], ring_g[i + 1]), M_GLASS)
            else:
                mb._add_face((cb, ring_b[i + 1], ring_b[i]), im)
                mb._add_face((cg, ring_g[i + 1], ring_g[i]), M_GLASS)
            a0, a1 = math.pi * i / segs, math.pi * (i + 1) / segs
            am = 0.5 * (a0 + a1)
            ro = rad + 0.22
            mb.box_c(0.5 * (cx + xt), cy + ro * math.cos(am), z_spring + ro * math.sin(am) - 0.14, abs(xt - cx), max(0.32, rad * 0.45), 0.28, M_TRIM)


def bm_window_bay(mb, cx, cy, z0, z1, width, facing, rng, lit_prob=0.40, arched=False):
    """Add crisp 3D window frame proud of limestone wall: deep lintel/sill, optional arched head, bronze mullions, glass."""
    hw = width * 0.5
    if arched:
        z_rect_top = max(z0 + 0.6, z1 - hw * 0.85)
    else:
        z_rect_top = z1
    rv = rng.random()
    if rv < lit_prob * 0.78:
        im = M_LIT_W
    elif rv < lit_prob:
        im = M_LIT_C
    else:
        im = M_DARK
    ft = 0.16
    if facing in ("S", "N"):
        sgn = -1.0 if facing == "S" else 1.0
        y_bak = cy + sgn * 0.09
        y_gls = cy + sgn * 0.16
        y_mul = cy + sgn * 0.22
        y_trm = cy + sgn * 0.36
        mb.box(cx - hw - 0.22, min(cy, y_trm), z0 - 0.18, cx + hw + 0.22, max(cy, y_trm), z0 + 0.06, M_TRIM)
        if not arched:
            mb.box(cx - hw - 0.24, min(cy, y_trm), z_rect_top - 0.04, cx + hw + 0.24, max(cy, y_trm), z_rect_top + 0.24, M_TRIM)
        mb.box(cx - hw - 0.14, min(cy, y_mul), z0, cx - hw + 0.02, max(cy, y_mul), z_rect_top, M_TRIM)
        mb.box(cx + hw - 0.02, min(cy, y_mul), z0, cx + hw + 0.14, max(cy, y_mul), z_rect_top, M_TRIM)
        mb.box(cx - hw, min(y_gls, y_mul), z0, cx - hw + ft, max(y_gls, y_mul), z_rect_top, M_BRONZE)
        mb.box(cx + hw - ft, min(y_gls, y_mul), z0, cx + hw, max(y_gls, y_mul), z_rect_top, M_BRONZE)
        mb.box(cx - 0.06, min(y_gls, y_mul), z0, cx + 0.06, max(y_gls, y_mul), z1 - (0.1 if arched else 0.0), M_BRONZE)
        zm = z0 + (z_rect_top - z0) * (0.94 if arched else 0.56)
        mb.box(cx - hw, min(y_gls, y_mul), zm - 0.06, cx + hw, max(y_gls, y_mul), zm + 0.06, M_BRONZE)
        if facing == "S":
            mb.quad((cx - hw, y_bak, z0), (cx + hw, y_bak, z0), (cx + hw, y_bak, z_rect_top), (cx - hw, y_bak, z_rect_top), im)
            mb.quad((cx - hw, y_gls, z0), (cx + hw, y_gls, z0), (cx + hw, y_gls, z_rect_top), (cx - hw, y_gls, z_rect_top), M_GLASS)
        else:
            mb.quad((cx + hw, y_bak, z0), (cx - hw, y_bak, z0), (cx - hw, y_bak, z_rect_top), (cx + hw, y_bak, z_rect_top), im)
            mb.quad((cx + hw, y_gls, z0), (cx - hw, y_gls, z0), (cx - hw, y_gls, z_rect_top), (cx + hw, y_gls, z_rect_top), M_GLASS)
        if arched:
            bm_arch_head(mb, cx, cy, z_rect_top, hw, 0.09, 0.16, 0.36, facing, im, segs=8)
    else:
        sgn = -1.0 if facing == "W" else 1.0
        x_bak = cx + sgn * 0.09
        x_gls = cx + sgn * 0.16
        x_mul = cx + sgn * 0.22
        x_trm = cx + sgn * 0.36
        mb.box(min(cx, x_trm), cy - hw - 0.22, z0 - 0.18, max(cx, x_trm), cy + hw + 0.22, z0 + 0.06, M_TRIM)
        if not arched:
            mb.box(min(cx, x_trm), cy - hw - 0.24, z_rect_top - 0.04, max(cx, x_trm), cy + hw + 0.24, z_rect_top + 0.24, M_TRIM)
        mb.box(min(cx, x_mul), cy - hw - 0.14, z0, max(cx, x_mul), cy - hw + 0.02, z_rect_top, M_TRIM)
        mb.box(min(cx, x_mul), cy + hw - 0.02, z0, max(cx, x_mul), cy + hw + 0.14, z_rect_top, M_TRIM)
        mb.box(min(x_gls, x_mul), cy - hw, z0, max(x_gls, x_mul), cy - hw + ft, z_rect_top, M_BRONZE)
        mb.box(min(x_gls, x_mul), cy + hw - ft, z0, max(x_gls, x_mul), cy + hw, z_rect_top, M_BRONZE)
        mb.box(min(x_gls, x_mul), cy - 0.06, z0, max(x_gls, x_mul), cy + 0.06, z1 - (0.1 if arched else 0.0), M_BRONZE)
        zm = z0 + (z_rect_top - z0) * (0.94 if arched else 0.56)
        mb.box(min(x_gls, x_mul), cy - hw, zm - 0.06, max(x_gls, x_mul), cy + hw, zm + 0.06, M_BRONZE)
        if facing == "W":
            mb.quad((x_bak, cy + hw, z0), (x_bak, cy - hw, z0), (x_bak, cy - hw, z_rect_top), (x_bak, cy + hw, z_rect_top), im)
            mb.quad((x_gls, cy + hw, z0), (x_gls, cy - hw, z0), (x_gls, cy - hw, z_rect_top), (x_gls, cy + hw, z_rect_top), M_GLASS)
        else:
            mb.quad((x_bak, cy - hw, z0), (x_bak, cy + hw, z0), (x_bak, cy + hw, z_rect_top), (x_bak, cy - hw, z_rect_top), im)
            mb.quad((x_gls, cy - hw, z0), (x_gls, cy + hw, z0), (x_gls, cy + hw, z_rect_top), (x_gls, cy - hw, z_rect_top), M_GLASS)
        if arched:
            bm_arch_head(mb, cx, cy, z_rect_top, hw, 0.09, 0.16, 0.36, facing, im, segs=8)


def bm_classical_wing(mb, x0, y0, x1, y1, z0, h, floors, rng, bay_pitch=4.8, sides="NSWE", lit_prob=0.40, arched_top_floor=True):
    """Neoclassical limestone wing with plinth, pilasters, string courses, cornice & 3D arched upper window bays."""
    mb.box(x0, y0, z0, x1, y1, z0 + h, M_STONE)
    mb.box(x0 - 0.38, y0 - 0.38, z0 - 0.2, x1 + 0.38, y1 + 0.38, z0 + 2.3, M_TRIM)
    mb.box(x0 - 0.45, y0 - 0.45, z0 + h * 0.26, x1 + 0.45, y1 + 0.45, z0 + h * 0.26 + 0.55, M_TRIM)
    mb.box(x0 - 0.90, y0 - 0.90, z0 + h - 0.9, x1 + 0.90, y1 + 0.90, z0 + h + 0.15, M_TRIM)
    mb.box(x0 - 0.58, y0 - 0.58, z0 + h + 0.15, x1 + 0.58, y1 + 0.58, z0 + h + 0.85, M_TRIM)

    fh = (h - 3.2) / max(1, floors)
    sx, sy = x1 - x0, y1 - y0
    for side in sides:
        if side in ("S", "N"):
            span = sx - 2.4
            if span < 3.5:
                continue
            n_bays = max(1, int(span / bay_pitch))
            step = span / n_bays
            y_face = y0 if side == "S" else y1
            for i in range(n_bays + 1):
                px = x0 + 1.2 + i * step
                pw = 0.78 if (i == 0 or i == n_bays) else 0.52
                mb.box(px - pw * 0.5, y_face - 0.46, z0 + 2.2, px + pw * 0.5, y_face + 0.46, z0 + h - 0.85, M_TRIM)
            for i in range(n_bays):
                cx = x0 + 1.2 + (i + 0.5) * step
                win_w = min(2.55, step * 0.58)
                for fl in range(floors):
                    wz0 = z0 + 2.6 + fl * fh + fh * 0.13
                    wz1 = z0 + 2.6 + (fl + 1) * fh - fh * 0.15
                    bm_window_bay(mb, cx, y_face, wz0, wz1, win_w, side, rng, lit_prob, arched=(arched_top_floor and fl == floors - 1))
        else:
            span = sy - 2.4
            if span < 3.5:
                continue
            n_bays = max(1, int(span / bay_pitch))
            step = span / n_bays
            x_face = x0 if side == "W" else x1
            for i in range(n_bays + 1):
                py = y0 + 1.2 + i * step
                pw = 0.78 if (i == 0 or i == n_bays) else 0.52
                mb.box(x_face - 0.46, py - pw * 0.5, z0 + 2.2, x_face + 0.46, py + pw * 0.5, z0 + h - 0.85, M_TRIM)
            for i in range(n_bays):
                cy = y0 + 1.2 + (i + 0.5) * step
                win_w = min(2.55, step * 0.58)
                for fl in range(floors):
                    wz0 = z0 + 2.6 + fl * fh + fh * 0.13
                    wz1 = z0 + 2.6 + (fl + 1) * fh - fh * 0.15
                    bm_window_bay(mb, x_face, cy, wz0, wz1, win_w, side, rng, lit_prob, arched=(arched_top_floor and fl == floors - 1))


def bm_gable_dormer(mb, cx, cy, z0, facing, size=2.3):
    """True 3D French white gable dormer (老虎窗) with dark recessed window & triangular pediment."""
    hs = size * 0.5
    if facing in ("S", "N"):
        sgn = -1.0 if facing == "S" else 1.0
        y0 = min(cy, cy + sgn * 2.6)
        y1 = max(cy, cy + sgn * 2.6)
        mb.box(cx - hs, y0, z0, cx + hs, y1, z0 + size * 1.15, M_TRIM)
        yf = cy + sgn * 2.66
        mb.box(cx - hs * 0.58, yf - 0.08, z0 + 0.32, cx + hs * 0.58, yf + 0.08, z0 + size * 0.94, M_DARK)
        # Triangular slate cap & white trim
        pz0 = z0 + size * 1.15
        pz1 = pz0 + hs * 0.92
        p_l, p_r, p_t = (cx - hs - 0.25, y0, pz0), (cx + hs + 0.25, y0, pz0), (cx, y0, pz1)
        q_l, q_r, q_t = (cx - hs - 0.25, y1, pz0), (cx + hs + 0.25, y1, pz0), (cx, y1, pz1)
        mb.quad(p_l, p_t, q_t, q_l, M_SLATE)
        mb.quad(p_t, p_r, q_r, q_t, M_SLATE)
        vs = [mb.bm.verts.new(p) for p in (p_l, p_r, p_t)]
        mb._add_face(vs, M_TRIM)
        vs2 = [mb.bm.verts.new(p) for p in (q_r, q_l, q_t)]
        mb._add_face(vs2, M_TRIM)
    else:
        sgn = -1.0 if facing == "W" else 1.0
        x0 = min(cx, cx + sgn * 2.6)
        x1 = max(cx, cx + sgn * 2.6)
        mb.box(x0, cy - hs, z0, x1, cy + hs, z0 + size * 1.15, M_TRIM)
        xf = cx + sgn * 2.66
        mb.box(xf - 0.08, cy - hs * 0.58, z0 + 0.32, xf + 0.08, cy + hs * 0.58, z0 + size * 0.94, M_DARK)
        pz0 = z0 + size * 1.15
        pz1 = pz0 + hs * 0.92
        p_l, p_r, p_t = (x0, cy - hs - 0.25, pz0), (x0, cy + hs + 0.25, pz0), (x0, cy, pz1)
        q_l, q_r, q_t = (x1, cy - hs - 0.25, pz0), (x1, cy + hs + 0.25, pz0), (x1, cy, pz1)
        mb.quad(p_l, q_l, q_t, p_t, M_SLATE)
        mb.quad(p_t, q_t, q_r, p_r, M_SLATE)
        mb._add_face([mb.bm.verts.new(p) for p in (p_r, p_l, p_t)], M_TRIM)
        mb._add_face([mb.bm.verts.new(p) for p in (q_l, q_r, q_t)], M_TRIM)


def bm_beaux_arts_roof(mb, x0, y0, x1, y1, z0, rh=6.8, dormer_pitch=10.5, sides="NSWE"):
    """Charcoal-slate hip/mansard roof with white ridge cap and 3D gable dormers."""
    mb.hip_roof(x0 - 0.7, y0 - 0.7, x1 + 0.7, y1 + 0.7, z0, rh, 0.40, M_SLATE)
    sx, sy = x1 - x0, y1 - y0
    # Dormers along slopes
    if "S" in sides and "N" in sides and sx >= 18.0:
        n = max(2, int((sx - 10.0) / dormer_pitch))
        for i in range(n):
            u = x0 + 5.5 + (i + 0.5) * ((sx - 11.0) / n)
            bm_gable_dormer(mb, u, y0 + 2.2, z0 + 1.0, "S")
            bm_gable_dormer(mb, u, y1 - 2.2, z0 + 1.0, "N")
    if "W" in sides and "E" in sides and sy >= 18.0:
        n = max(2, int((sy - 10.0) / dormer_pitch))
        for i in range(n):
            v = y0 + 5.5 + (i + 0.5) * ((sy - 11.0) / n)
            bm_gable_dormer(mb, x0 + 2.2, v, z0 + 1.0, "W")
            bm_gable_dormer(mb, x1 - 2.2, v, z0 + 1.0, "E")


def bm_ribbed_dome(mb, cx, cy, z_base, radius, drum_h):
    """Photo-faithful HENAU dome: square podium, colonnaded drum, 12 white ribs, 12 oculi, cupola lantern."""
    # Square rusticated podium base
    pr = radius * 1.15
    mb.box_c(cx, cy, z_base, pr * 2.0, pr * 2.0, 2.8, M_TRIM)
    z_dr = z_base + 2.8
    # Inner cylindrical drum core + dark recessed arched window band
    mb.frustum(cx, cy, z_dr, radius * 0.96, radius * 0.96, drum_h, 24, M_STONE, smooth=True)
    mb.frustum(cx, cy, z_dr + 1.2, radius * 0.975, radius * 0.975, drum_h - 3.2, 24, M_DARK, smooth=False)
    # 16 paired classical columns around drum
    n_cols = 16
    for i in range(n_cols):
        a = 2.0 * math.pi * i / n_cols
        px = cx + math.cos(a) * radius * 1.05
        py = cy + math.sin(a) * radius * 1.05
        mb.frustum(px, py, z_dr + 0.4, 0.56, 0.48, drum_h - 1.2, 10, M_TRIM, smooth=True)
    # Lower and upper circular cornices + balustrade ring
    mb.frustum(cx, cy, z_dr - 0.3, radius * 1.12, radius * 1.12, 0.9, 28, M_TRIM, smooth=True)
    z_shell = z_dr + drum_h
    mb.frustum(cx, cy, z_shell - 1.0, radius * 1.14, radius * 1.14, 1.4, 28, M_TRIM, smooth=True)
    mb.frustum(cx, cy, z_shell + 0.4, radius * 1.08, radius * 1.08, 1.1, 28, M_TRIM, smooth=True)

    # Hemispherical weathered bronze-slate ribbed shell (photo-2.jpg: 28 segs x 10 rings)
    segs, rings = 28, 10
    z_d0 = z_shell + 0.6
    r_verts = []
    for ri in range(rings + 1):
        phi = (ri / rings) * (math.pi * 0.48)
        rr = radius * 0.98 * math.cos(phi)
        zz = z_d0 + radius * 1.06 * math.sin(phi)
        ring = []
        for si in range(segs):
            a = 2.0 * math.pi * si / segs
            ring.append(mb.bm.verts.new((cx + rr * math.cos(a), cy + rr * math.sin(a), zz)))
        r_verts.append(ring)
    for ri in range(rings):
        for si in range(segs):
            sj = (si + 1) % segs
            mb._add_face((r_verts[ri][si], r_verts[ri][sj], r_verts[ri + 1][sj], r_verts[ri + 1][si]), M_DOME, smooth=True)

    # 12 smooth curved meridian white limestone ribs & 12 circular oculus frames (牛眼圆窗!)
    for i in range(12):
        a = 2.0 * math.pi * i / 12.0
        ca, sa = math.cos(a), math.sin(a)
        tx, ty = -sa, ca
        hw = 0.20
        for ri in range(rings):
            p0 = (ri / rings) * (math.pi * 0.48)
            p1 = ((ri + 1) / rings) * (math.pi * 0.48)
            r0 = radius * 0.992 * math.cos(p0)
            z0 = z_d0 + radius * 1.068 * math.sin(p0)
            r1 = radius * 0.992 * math.cos(p1)
            z1 = z_d0 + radius * 1.068 * math.sin(p1)
            ro0 = r0 + 0.20 * math.cos(p0)
            zo0 = z0 + 0.20 * math.sin(p0)
            ro1 = r1 + 0.20 * math.cos(p1)
            zo1 = z1 + 0.20 * math.sin(p1)
            c0x, c0y = cx + r0 * ca, cy + r0 * sa
            c1x, c1y = cx + r1 * ca, cy + r1 * sa
            o0x, o0y = cx + ro0 * ca, cy + ro0 * sa
            o1x, o1y = cx + ro1 * ca, cy + ro1 * sa
            # Outer rib face + left/right bevel cheeks
            mb.quad((o0x - tx * hw, o0y - ty * hw, zo0), (o0x + tx * hw, o0y + ty * hw, zo0),
                    (o1x + tx * hw, o1y + ty * hw, zo1), (o1x - tx * hw, o1y - ty * hw, zo1), M_TRIM, smooth=True)
            mb.quad((c0x - tx * hw, c0y - ty * hw, z0), (o0x - tx * hw, o0y - ty * hw, zo0),
                    (o1x - tx * hw, o1y - ty * hw, zo1), (c1x - tx * hw, c1y - ty * hw, z1), M_TRIM, smooth=True)
            mb.quad((o0x + tx * hw, o0y + ty * hw, zo0), (c0x + tx * hw, c0y + ty * hw, z0),
                    (c1x + tx * hw, c1y + ty * hw, z1), (o1x + tx * hw, o1y + ty * hw, zo1), M_TRIM, smooth=True)
        a2 = a + math.pi / 12.0
        ro = radius * 0.955
        zo = z_d0 + radius * 0.25
        ox, oy = cx + ro * math.cos(a2), cy + ro * math.sin(a2)
        mb.box_c(ox, oy, zo, 1.55, 1.55, 1.9, M_TRIM)
        mb.box_c(ox + math.cos(a2) * 0.16, oy + math.sin(a2) * 0.16, zo + 0.25, 1.0, 1.0, 1.3, M_DARK)

    # Colonnaded lantern cupola + spire finial
    z_top = z_d0 + radius * 1.02
    mb.frustum(cx, cy, z_top, radius * 0.30, radius * 0.30, radius * 0.46, 12, M_TRIM, smooth=True)
    mb.frustum(cx, cy, z_top + 0.4, radius * 0.22, radius * 0.22, radius * 0.34, 12, M_LIT_W, smooth=False)
    for i in range(8):
        a = 2.0 * math.pi * i / 8.0
        mb.frustum(cx + math.cos(a) * radius * 0.31, cy + math.sin(a) * radius * 0.31, z_top, 0.28, 0.24, radius * 0.46, 6, M_TRIM)
    mb.frustum(cx, cy, z_top + radius * 0.46, radius * 0.34, 0.22, radius * 0.48, 14, M_DOME, smooth=True)
    mb.frustum(cx, cy, z_top + radius * 0.94, 0.20, 0.04, 4.8, 8, M_BRONZE, smooth=True)


def bm_octagonal_tower(mb, cx, cy, z0, h_shaft, r=4.8):
    """Photo-faithful octagonal bell-tower at each corner of 第一实验楼 (seen in Photo 02!)."""
    mb.frustum(cx, cy, z0 - 0.2, r * 1.12, r * 1.10, 2.5, 8, M_TRIM, smooth=False, rot=math.pi / 8)
    mb.frustum(cx, cy, z0 + 2.3, r, r * 0.98, h_shaft - 2.3, 8, M_STONE, smooth=False, rot=math.pi / 8)
    for i in range(8):
        a = 2.0 * math.pi * i / 8.0
        wx, wy = cx + math.cos(a) * r * 0.95, cy + math.sin(a) * r * 0.95
        mb.box_c(wx, wy, z0 + 4.0, 0.72, 0.72, h_shaft - 7.5, M_DARK)
    zt = z0 + h_shaft
    mb.frustum(cx, cy, zt - 0.7, r * 1.18, r * 1.18, 1.0, 8, M_TRIM, smooth=False, rot=math.pi / 8)
    mb.frustum(cx, cy, zt + 0.3, r * 1.10, r * 1.10, 1.2, 8, M_TRIM, smooth=False, rot=math.pi / 8)
    mb.frustum(cx, cy, zt + 1.5, r * 0.68, r * 0.66, 5.2, 8, M_TRIM, smooth=False, rot=math.pi / 8)
    mb.frustum(cx, cy, zt + 2.1, r * 0.50, r * 0.50, 3.6, 8, M_LIT_W, smooth=False, rot=math.pi / 8)
    mb.frustum(cx, cy, zt + 6.7, r * 0.78, r * 0.36, 3.2, 8, M_TRIM, smooth=False, rot=math.pi / 8)
    mb.frustum(cx, cy, zt + 9.9, r * 0.44, r * 0.16, 4.6, 8, M_TRIM, smooth=False, rot=math.pi / 8)
    mb.frustum(cx, cy, zt + 14.5, 0.14, 0.03, 2.8, 6, M_BRONZE)


def bm_grand_portico(mb, cx, cy, z0, facing, width, depth, h_col, n_cols=6, arched_portal=True):
    """Grand classical pediment portico with granite stairs, paired columns, optional giant arched triumphal portal (photo-1)."""
    along_x = facing in ("S", "N")
    sgn = -1.0 if facing in ("S", "W") else 1.0
    sx, sy = (width, depth) if along_x else (depth, width)
    for st in range(3):
        f = st * 0.42
        mb.box_c(cx, cy, z0 + f - 0.1, sx + 3.2 - st * 1.1, sy + 3.2 - st * 1.1, 0.44, M_TRIM)
    # Paired outer columns framing a wide grand central arch (photo-1.jpg) or evenly spaced colonnade
    col_offs = []
    if arched_portal and n_cols >= 4:
        hw = width * 0.5 - 1.4
        col_offs = [-hw, -hw + 2.1, hw - 2.1, hw]
    else:
        col_offs = [(i / max(1, n_cols - 1) - 0.5) * (width - 2.8) for i in range(n_cols)]
    for off in col_offs:
        px = cx + off if along_x else cx + sgn * depth * 0.40
        py = cy + sgn * depth * 0.40 if along_x else cy + off
        mb.box_c(px, py, z0 + 1.2, 1.45, 1.45, 0.8, M_TRIM)
        mb.frustum(px, py, z0 + 2.0, 0.64, 0.54, h_col - 3.6, 12, M_TRIM, smooth=True)
        mb.box_c(px, py, z0 + h_col - 1.6, 1.50, 1.50, 0.9, M_TRIM)
    # Deep recessed triumphal arch portal behind columns
    if along_x:
        yb = cy - sgn * depth * 0.25
        if arched_portal:
            arch_r = min(width * 0.24, (h_col - 4.2) * 0.52)
            z_sp = z0 + h_col - 2.4 - arch_r
            # Stone framing jambs around giant central arch
            mb.box_c(cx - arch_r - 1.6, yb, z0 + 1.2, 3.0, 1.8, h_col - 1.9, M_STONE)
            mb.box_c(cx + arch_r + 1.6, yb, z0 + 1.2, 3.0, 1.8, h_col - 1.9, M_STONE)
            mb.box_c(cx, yb, z_sp + arch_r, arch_r * 2.0 + 0.4, 1.8, max(0.8, (z0 + h_col - 0.7) - (z_sp + arch_r)), M_STONE)
            mb.box_c(cx, yb - sgn * 0.45, z0 + 1.2, arch_r * 1.98, 1.0, z_sp - (z0 + 1.2), M_DARK)
            bm_arch_head(mb, cx, yb - sgn * 0.45, z_sp, arch_r * 0.98, 0.12, 0.25, 0.95, facing, M_DARK, segs=12)
        else:
            mb.box_c(cx, yb, z0 + 1.2, width * 0.72, 1.2, h_col - 2.8, M_DARK)
    else:
        xb = cx - sgn * depth * 0.25
        if arched_portal:
            arch_r = min(width * 0.24, (h_col - 4.2) * 0.52)
            z_sp = z0 + h_col - 2.4 - arch_r
            mb.box_c(xb, cy - arch_r - 1.6, z0 + 1.2, 1.8, 3.0, h_col - 1.9, M_STONE)
            mb.box_c(xb, cy + arch_r + 1.6, z0 + 1.2, 1.8, 3.0, h_col - 1.9, M_STONE)
            mb.box_c(xb, cy, z_sp + arch_r, 1.8, arch_r * 2.0 + 0.4, max(0.8, (z0 + h_col - 0.7) - (z_sp + arch_r)), M_STONE)
            mb.box_c(xb - sgn * 0.45, cy, z0 + 1.2, 1.0, arch_r * 1.98, z_sp - (z0 + 1.2), M_DARK)
            bm_arch_head(mb, xb - sgn * 0.45, cy, z_sp, arch_r * 0.98, 0.12, 0.25, 0.95, facing, M_DARK, segs=12)
        else:
            mb.box_c(xb, cy, z0 + 1.2, 1.2, width * 0.72, h_col - 2.8, M_DARK)
    # Entablature & crisp triangular pediment
    mb.box_c(cx, cy, z0 + h_col - 0.7, sx + 1.2, sy + 1.2, 2.2, M_TRIM)
    pz0 = z0 + h_col + 1.5
    pz1 = pz0 + width * 0.20
    hw, hd = width * 0.54, depth * 0.54
    if along_x:
        p0, p1, p2 = (cx - hw, cy - hd, pz0), (cx + hw, cy - hd, pz0), (cx, cy - hd, pz1)
        q0, q1, q2 = (cx - hw, cy + hd, pz0), (cx + hw, cy + hd, pz0), (cx, cy + hd, pz1)
        mb._add_face([mb.bm.verts.new(p) for p in (p0, p1, p2)], M_TRIM)
        mb._add_face([mb.bm.verts.new(p) for p in (q1, q0, q2)], M_TRIM)
        mb.quad(p0, p2, q2, q0, M_SLATE)
        mb.quad(p2, p1, q1, q2, M_SLATE)
        mb.quad(p0, q0, q1, p1, M_TRIM)
    else:
        p0, p1, p2 = (cx - hd, cy - hw, pz0), (cx - hd, cy + hw, pz0), (cx - hd, cy, pz1)
        q0, q1, q2 = (cx + hd, cy - hw, pz0), (cx + hd, cy + hw, pz0), (cx + hd, cy, pz1)
        mb._add_face([mb.bm.verts.new(p) for p in (p1, p0, p2)], M_TRIM)
        mb._add_face([mb.bm.verts.new(p) for p in (q0, q1, q2)], M_TRIM)
        mb.quad(p0, q0, q2, p2, M_SLATE)
        mb.quad(p2, q2, q1, p1, M_SLATE)
        mb.quad(p0, p1, q1, q0, M_TRIM)


def bm_south_gate_triarch(mb, x0, y0, x1, y1):
    """Photo-6 faithful monumental tri-arch Roman South Gate (`南大门`): NO slate roof, flat attic parapet, paired columns, white fence."""
    # 4 rusticated piers defining 3 true semicircular Roman arches across x0..x1 (41m wide)
    sx = x1 - x0
    mid = 0.5 * (x0 + x1)
    # Symmetrical bays: outer pier, side arch, inner pier, center arch, inner pier, side arch, outer pier
    p_ow = 7.2
    p_iw = 3.6
    a_c = 8.4
    a_s = (sx - 2 * p_ow - 2 * p_iw - a_c) * 0.5
    cur = x0
    pier_rects = []
    arch_specs = []
    for kind, w, r_sp, z_sp in (
        ("pier", p_ow, 0.0, 0.0),
        ("arch", a_s, a_s * 0.5, 4.5),
        ("pier", p_iw, 0.0, 0.0),
        ("arch", a_c, a_c * 0.5, 4.9),
        ("pier", p_iw, 0.0, 0.0),
        ("arch", a_s, a_s * 0.5, 4.5),
        ("pier", p_ow, 0.0, 0.0),
    ):
        if kind == "pier":
            mb.box(cur, y0, -0.2, cur + w, y1, 9.8, M_STONE)
            # Base plinth + rusticated horizontal stone courses
            mb.box(cur - 0.35, y0 - 0.35, -0.2, cur + w + 0.35, y1 + 0.35, 1.35, M_TRIM)
            for cz in (2.2, 3.2, 4.2, 5.2, 6.2, 7.2, 8.2, 9.1):
                mb.box(cur - 0.14, y0 - 0.14, cz, cur + w + 0.14, y1 + 0.14, cz + 0.16, M_TRIM)
            pier_rects.append((cur, cur + w))
        else:
            arch_specs.append((cur + w * 0.5, r_sp, z_sp))
        cur += w

    # True semicircular arch spandrels + deep vaulted soffits + smooth curved Roman archivolts (18 segs)
    z_top = 9.8
    segs = 18
    for acx, ar, z_sp in arch_specs:
        ar_out = ar + 0.56
        for i in range(segs):
            a0 = math.pi * i / segs
            a1 = math.pi * (i + 1) / segs
            c0, s0 = math.cos(a0), math.sin(a0)
            c1, s1 = math.cos(a1), math.sin(a1)
            ax0, az0 = acx + ar * c0, z_sp + ar * s0
            ax1, az1 = acx + ar * c1, z_sp + ar * s1
            ox0, oz0 = acx + ar_out * c0, z_sp + ar_out * s0
            ox1, oz1 = acx + ar_out * c1, z_sp + ar_out * s1
            # Vaulted soffit ceiling (running full depth y0..y1)
            mb.quad((ax0, y0, az0), (ax0, y1, az0), (ax1, y1, az1), (ax1, y0, az1), M_TRIM, smooth=True)
            # South & North spandrel fills up to z_top
            mb.quad((ax0, y0, az0), (ax1, y0, az1), (ax1, y0, z_top), (ax0, y0, z_top), M_STONE)
            mb.quad((ax1, y1, az1), (ax0, y1, az0), (ax0, y1, z_top), (ax1, y1, z_top), M_STONE)
            # Smooth curved archivolt molding proud 0.24m on South (y0) & North (y1) faces + inner/outer rim faces
            for yf, sgn in ((y0, -1.0), (y1, 1.0)):
                yp = yf + sgn * 0.24
                if sgn < 0:
                    mb.quad((ax0, yp, az0), (ox0, yp, oz0), (ox1, yp, oz1), (ax1, yp, az1), M_TRIM, smooth=True)
                    mb.quad((ax0, yf, az0), (ax0, yp, az0), (ax1, yp, az1), (ax1, yf, az1), M_TRIM, smooth=True)
                    mb.quad((ox0, yp, oz0), (ox0, yf, oz0), (ox1, yf, oz1), (ox1, yp, oz1), M_TRIM, smooth=True)
                else:
                    mb.quad((ox0, yp, oz0), (ax0, yp, az0), (ax1, yp, az1), (ox1, yp, oz1), M_TRIM, smooth=True)
                    mb.quad((ax0, yp, az0), (ax0, yf, az0), (ax1, yf, az1), (ax1, yp, az1), M_TRIM, smooth=True)
                    mb.quad((ox0, yf, oz0), (ox0, yp, oz0), (ox1, yp, oz1), (ox1, yf, oz1), M_TRIM, smooth=True)
        # Subtle recessed gatehouse side passage walls inside piers below springing
        mb.box(acx - ar - 0.15, y0 + 2.2, 0.0, acx - ar + 0.08, y1 - 2.2, z_sp, M_STONE)
        mb.box(acx + ar - 0.08, y0 + 2.2, 0.0, acx + ar + 0.15, y1 - 2.2, z_sp, M_STONE)
        if abs(acx - mid) < 0.5:
            mb.box_c(acx, 0.5 * (y0 + y1), 0.0, 2.2, 0.5, 2.6, M_BRONZE)

    # Paired fluted classical columns standing proud on South & North pier faces (photo-6.jpg)
    col_xs = [
        pier_rects[0][0] + 1.25, pier_rects[0][0] + 3.05, pier_rects[0][1] - 1.15,
        pier_rects[1][0] + 0.90, pier_rects[1][1] - 0.90,
        pier_rects[2][0] + 0.90, pier_rects[2][1] - 0.90,
        pier_rects[3][0] + 1.15, pier_rects[3][1] - 3.05, pier_rects[3][1] - 1.25,
    ]
    for cy_f, sgn in ((y0, -1.0), (y1, 1.0)):
        for cpx in col_xs:
            py = cy_f + sgn * 0.92
            mb.box_c(cpx, py, 0.0, 1.38, 1.38, 1.65, M_TRIM)
            mb.frustum(cpx, py, 1.65, 0.56, 0.48, 7.15, 14, M_TRIM, smooth=True)
            mb.box_c(cpx, py, 8.80, 1.46, 1.46, 0.92, M_TRIM)

    # Heavy stepped classical entablature, projecting cornice & FLAT carved attic parapet (NO black slate roof!)
    mb.box(x0 - 1.4, y0 - 1.65, 9.7, x1 + 1.4, y1 + 1.65, 10.65, M_STONE)
    mb.box(x0 - 1.9, y0 - 2.05, 10.65, x1 + 1.9, y1 + 2.05, 11.35, M_TRIM)
    mb.box(x0 - 0.8, y0 - 1.05, 11.35, x1 + 0.8, y1 + 1.05, 12.65, M_STONE)
    mb.box(x0 - 1.1, y0 - 1.35, 12.65, x1 + 1.1, y1 + 1.35, 13.05, M_TRIM)
    for px0, px1 in (pier_rects[1], pier_rects[2]):
        mb.box(px0 - 0.5, y0 - 1.65, 11.35, px1 + 0.5, y1 + 1.65, 13.45, M_STONE)
        mb.box(px0 - 0.8, y0 - 1.95, 13.45, px1 + 0.8, y1 + 1.95, 13.95, M_TRIM)
    # White entrance perimeter fence flanking South Gate across the wet plaza
    fy = y0 - 1.2
    for fx0, fx1 in ((x0 - 38.0, x0 - 0.4), (x1 + 0.4, x1 + 38.0)):
        mb.box(fx0, fy - 0.12, 0.0, fx1, fy + 0.12, 0.35, M_TRIM)
        mb.box(fx0, fy - 0.08, 1.82, fx1, fy + 0.08, 1.94, M_TRIM)
        mb.box(fx0, fy - 0.06, 0.95, fx1, fy + 0.06, 1.03, M_TRIM)
        x_p = fx0
        while x_p <= fx1 + 0.05:
            is_pier = (abs((x_p - fx0) % 7.5) < 0.35)
            pw = 0.44 if is_pier else 0.08
            ph = 2.25 if is_pier else 1.92
            mb.box_c(x_p, fy, 0.0, pw, pw, ph, M_TRIM)
            x_p += 0.94


def bm_balustrade_run(mb, pts, z_water_bot=-2.0, z_deck=1.35, pier_pitch=4.0, baluster_pitch=0.68, wall_thick=0.55):
    """Weathered vertical-stain quay wall (explicit V=0..1 UV!) + carved stone baluster railing & seamless corner piers (photo-1/2/3)."""
    accum = 0.0
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy)
        if L < 0.4:
            continue
        ux, uy = dx / L, dy / L
        nx, ny = -uy, ux
        hw = wall_thick * 0.5
        u0, u1 = accum / 7.5, (accum + L) / 7.5
        # Quay wall front & back faces with explicit vertical UVs (v=0 waterline dark algae, v=1 top coping!)
        for sgn in (-1.0, 1.0):
            o = sgn * hw
            p0 = (ax + nx * o, ay + ny * o, z_water_bot)
            p1 = (bx + nx * o, by + ny * o, z_water_bot)
            p2 = (bx + nx * o, by + ny * o, z_deck)
            p3 = (ax + nx * o, ay + ny * o, z_deck)
            if sgn < 0:
                mb.quad_uv(p0, p1, p2, p3, (u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0), M_QUAY)
            else:
                mb.quad_uv(p1, p0, p3, p2, (u1, 0.0), (u0, 0.0), (u0, 1.0), (u1, 1.0), M_QUAY)
        # Coping stone lip + bottom plinth rail + top handrail
        for z_a, z_b, ew in ((z_deck - 0.16, z_deck + 0.08, hw + 0.14), (z_deck + 0.08, z_deck + 0.26, 0.20), (z_deck + 1.04, z_deck + 1.20, 0.22)):
            for p_a, p_b in (((ax - nx * ew, ay - ny * ew), (bx - nx * ew, by - ny * ew)), ((ax + nx * ew, ay + ny * ew), (bx + nx * ew, by + ny * ew))):
                mb.quad((p_a[0], p_a[1], z_a), (p_b[0], p_b[1], z_a), (p_b[0], p_b[1], z_b), (p_a[0], p_a[1], z_b), M_TRIM)
            mb.quad((ax - nx * ew, ay - ny * ew, z_b), (bx - nx * ew, by - ny * ew, z_b), (bx + nx * ew, by + ny * ew, z_b), (ax + nx * ew, ay + ny * ew, z_b), M_TRIM)
        # Intermediate stone piers every pier_pitch meters (vertex corner piers added seamlessly below!)
        n_piers = max(1, int(round(L / pier_pitch)))
        for k in range(1, n_piers):
            t = k / n_piers
            px, py = ax + dx * t, ay + dy * t
            mb.box_c(px, py, z_deck + 0.04, 0.56, 0.56, 1.22, M_TRIM)
            mb.box_c(px, py, z_deck + 1.26, 0.68, 0.68, 0.14, M_TRIM)
        # Carved baluster posts between piers
        n_bal = max(2, int(L / baluster_pitch))
        for k in range(1, n_bal):
            t = k / n_bal
            if min(abs(t * L - (p / n_piers) * L) for p in range(n_piers + 1)) < 0.44:
                continue
            bxp, byp = ax + dx * t, ay + dy * t
            mb.frustum(bxp, byp, z_deck + 0.24, 0.11, 0.08, 0.82, 8, M_TRIM, smooth=True)
            mb.frustum(bxp, byp, z_deck + 0.36, 0.14, 0.14, 0.28, 8, M_TRIM, smooth=True)
        accum += L
    # Seamless wider corner piers at every polyline vertex (caps quay joints cleanly!)
    for vx, vy in pts:
        mb.box_c(vx, vy, z_water_bot, wall_thick + 0.26, wall_thick + 0.26, (z_deck - z_water_bot) + 0.06, M_QUAY)
        mb.box_c(vx, vy, z_deck + 0.04, 0.66, 0.66, 1.32, M_TRIM)
        mb.box_c(vx, vy, z_deck + 1.36, 0.78, 0.78, 0.14, M_TRIM)


def bm_chateau_pavilion(mb, cx, cy, z0, sx, sy, h, rng):
    """Tall French mansard pavilion tower matching 第二实验楼 in Photo 01 (20210910_01.jpg)!"""
    x0, x1, y0, y1 = cx - sx * 0.5, cx + sx * 0.5, cy - sy * 0.5, cy + sy * 0.5
    bm_classical_wing(mb, x0, y0, x1, y1, z0, h + 3.4, 4, rng, bay_pitch=5.2, lit_prob=0.35)
    # Steep French trapezoidal black-slate mansard crown + white balustrade cresting!
    zt = z0 + h + 4.1
    mb.hip_roof(x0 - 0.8, y0 - 0.8, x1 + 0.8, y1 + 0.8, zt, 6.2, 0.20, M_SLATE)
    # Top white attic balustrade rectangle
    ix, iy = sx * 0.24, sy * 0.24
    mb.box(x0 + ix, y0 + iy, zt + 5.9, x1 - ix, y1 - iy, zt + 6.9, M_TRIM)
    # 3 crisp white dormers on each face of the tall mansard!
    for off in (-sx * 0.26, 0.0, sx * 0.26):
        bm_gable_dormer(mb, cx + off, y0 + 1.4, zt + 0.8, "S", size=2.1)
        bm_gable_dormer(mb, cx + off, y1 - 1.4, zt + 0.8, "N", size=2.1)
    for off in (-sy * 0.26, 0.0, sy * 0.26):
        bm_gable_dormer(mb, x0 + 1.4, cy + off, zt + 0.8, "W", size=2.1)
        bm_gable_dormer(mb, x1 - 1.4, cy + off, zt + 0.8, "E", size=2.1)


# ---------------------------------------------------------------------------
# Hero landmark assemblies
# ---------------------------------------------------------------------------
def build_hero_landmarks(data, mats, col):
    hl = data["heroLandmarks"]
    rng = random.Random(42)

    # 1. 第一实验楼 (exp1_palace) — 2 courtyards, 4 octagonal corner towers, central dome + porticos
    sp = hl["exp1_palace"]
    mb = MultiBM()
    h = sp["height"]
    for key in ("north_wing", "south_wing", "west_wing", "east_wing"):
        x0, y0, x1, y1 = sp[key]
        sides = "NSWE" if key in ("north_wing", "south_wing") else "WE"
        bm_classical_wing(mb, x0, y0, x1, y1, 0.0, h, 4, rng, bay_pitch=5.0, sides=sides)
        bm_beaux_arts_roof(mb, x0, y0, x1, y1, h + 0.8, rh=7.4, dormer_pitch=10.5)
    cs = sp["center_spine"]
    bm_classical_wing(mb, cs[0], cs[1], cs[2], cs[3], 0.0, h + 1.5, 4, rng, bay_pitch=5.2, sides="WE")
    bm_ribbed_dome(mb, sp["dome"]["cx"], sp["dome"]["cy"], h + 1.8, sp["dome"]["radius"], sp["dome"]["drum_h"])
    for tx, ty in sp["corner_towers"]:
        bm_octagonal_tower(mb, tx, ty, 0.0, h + 3.2, r=5.4)
    ps, pn = sp["portico_south"], sp["portico_north"]
    bm_grand_portico(mb, ps["cx"], ps["cy"] - 4.4, 0.0, "S", ps["width"], ps["depth"], h - 1.2, 6)
    bm_grand_portico(mb, pn["cx"], pn["cy"] + 4.4, 0.0, "N", pn["width"], pn["depth"], h - 1.2, 6)
    mb.to_object("Hero_Exp1_Palace", mats, col, auto_uv_scale=0.14)

    # 2. 第二实验楼 (exp2_chateau) — Exact 3x3 French Chateau grid (4 open courtyards) facing Longzi Lake!
    sp = hl["exp2_chateau"]
    mb = MultiBM()
    h = sp["height"]
    cols_x = sp["col_xs"]
    rows_y = sp["row_ys"]
    for ry0, ry1 in rows_y:
        for ci in range(2):
            wx0, wx1 = cols_x[ci][1] - 0.5, cols_x[ci + 1][0] + 0.5
            bm_classical_wing(mb, wx0, ry0, wx1, ry1, 0.0, h, 4, rng, bay_pitch=5.0, sides="NS")
            bm_beaux_arts_roof(mb, wx0, ry0, wx1, ry1, h + 0.8, rh=6.4, dormer_pitch=10.5, sides="NS")
    for ci, (cx0, cx1) in enumerate(cols_x):
        for ri in range(2):
            wy0, wy1 = rows_y[ri][1] - 0.5, rows_y[ri + 1][0] + 0.5
            bm_classical_wing(mb, cx0, wy0, cx1, wy1, 0.0, h, 4, rng, bay_pitch=5.0, sides="WE")
            bm_beaux_arts_roof(mb, cx0, wy0, cx1, wy1, h + 0.8, rh=6.4, dormer_pitch=10.5, sides="WE")
            if ci == 0:
                bm_grand_portico(mb, cx0 - 3.0, (wy0 + wy1) * 0.5, 0.0, "W", 24.0, 6.4, h - 1.5, 4)
            elif ci == 2:
                bm_grand_portico(mb, cx1 + 3.0, (wy0 + wy1) * 0.5, 0.0, "E", 24.0, 6.4, h - 1.5, 4)
    for cx0, cx1 in cols_x:
        for ry0, ry1 in rows_y:
            bm_chateau_pavilion(mb, (cx0 + cx1) * 0.5, (ry0 + ry1) * 0.5, 0.0, (cx1 - cx0) + 4.2, (ry1 - ry0) + 4.2, h, rng)
    mb.to_object("Hero_Exp2_Chateau", mats, col, auto_uv_scale=0.14)

    # 3. 行政综合楼 (admin_palace) — 5+ pavilion symmetrical double-courtyard palace with skylight atriums!
    sp = hl["admin_palace"]
    mb = MultiBM()
    h = sp["height"]
    for idx, (x0, y0, x1, y1) in enumerate(sp["wings"]):
        wh = h + 2.2 if idx >= 4 else h
        bm_classical_wing(mb, x0, y0, x1, y1, 0.0, wh, 5 if idx >= 4 else 4, rng, bay_pitch=5.2)
        bm_beaux_arts_roof(mb, x0, y0, x1, y1, wh + 0.8, rh=6.8, dormer_pitch=11.0)
    for x0, y0, x1, y1 in sp["skylights"]:
        mb.hip_roof(x0, y0, x1, y1, h + 1.1, 4.2, 0.25, M_SKY)
    for x0, y0, x1, y1 in sp["corner_pavilions"]:
        bm_chateau_pavilion(mb, (x0 + x1) * 0.5, (y0 + y1) * 0.5, 0.0, (x1 - x0) + 1.2, (y1 - y0) + 1.2, h + 1.2, rng)
    bm_ribbed_dome(mb, sp["dome"]["cx"], sp["dome"]["cy"], h + 2.8, sp["dome"]["radius"], sp["dome"]["drum_h"])
    ps = sp["portico_south"]
    bm_grand_portico(mb, ps["cx"], ps["cy"] - 4.4, 0.0, "S", ps["width"], ps["depth"], h + 0.5, 6)
    mb.to_object("Hero_Admin_Palace", mats, col, auto_uv_scale=0.14)

    # 4. 图书馆 (library_palace) — Tripartite skylight palace + tallest cupola dome + weathered semicircular waterfront terrace!
    sp = hl["library_palace"]
    mb = MultiBM()
    h = sp["height"]
    for key in ("west_pavilion", "east_pavilion", "center_pavilion", "west_wing", "east_wing"):
        x0, y0, x1, y1 = sp[key]
        wh = h + 2.2 if key == "center_pavilion" else h
        bm_classical_wing(mb, x0, y0, x1, y1, 0.0, wh, 5, rng, bay_pitch=5.0)
        bm_beaux_arts_roof(mb, x0, y0, x1, y1, wh + 0.8, rh=6.4 if key.endswith("wing") else 7.6, dormer_pitch=10.5)
    for x0, y0, x1, y1 in sp["skylights"]:
        mb.hip_roof(x0, y0, x1, y1, h + 1.0, 4.0, 0.25, M_SKY)
    bm_ribbed_dome(mb, sp["dome"]["cx"], sp["dome"]["cy"], h + 2.8, sp["dome"]["radius"], sp["dome"]["drum_h"])
    ps = sp["portico_south"]
    bm_grand_portico(mb, ps["cx"], ps["cy"] - 4.2, 0.0, "S", ps["width"], ps["depth"], h + 0.6, 6)
    t = sp["terrace"]
    semi = []
    for k in range(21):
        ang = math.radians(-180.0 + 180.0 * k / 20.0)
        semi.append((t["cx"] + t["rx"] * math.cos(ang), t["cy"] + t["ry"] * math.sin(ang)))
    semi_full = list(semi) + [(t["cx"] + t["rx"], 244.0), (t["cx"] - t["rx"], 244.0)]
    mb.prism_poly(semi_full, -2.0, 1.35, M_QUAY, cap_top=False)
    mb.prism_poly(semi_full, 1.25, 1.36, M_TRIM, cap_top=True)
    # Continuous carved stone balustrade + weathered algae-stained quay wall around Library semicircular terrace!
    bm_balustrade_run(mb, semi, z_water_bot=-2.0, z_deck=1.35, pier_pitch=4.2, baluster_pitch=0.72, wall_thick=0.58)
    mb.to_object("Hero_Library_Palace", mats, col, auto_uv_scale=0.14)

    # Mirror Lake & Fanta Canal continuous weathered quay walls & carved stone balustrades (photo-1/2/3!)
    bal_runs = data.get("mirrorLakeBalustrade", [])
    if bal_runs:
        mb_bal = MultiBM()
        for run in bal_runs:
            if len(run) >= 2:
                bm_balustrade_run(mb_bal, run, z_water_bot=-2.0, z_deck=1.35, pier_pitch=4.2, baluster_pitch=0.72, wall_thick=0.56)
        mb_bal.to_object("MirrorLake_Balustrades", mats, col, auto_uv_scale=0.14)

    # 5. 繁塔楼 A–E (fanta_complex) — 5 E-W palace bars (4 courtyards), west & south triumphal porticos + domes!
    sp = hl["fanta_complex"]
    mb = MultiBM()
    h = sp["height"]
    for idx, (x0, y0, x1, y1) in enumerate(sp["bars"]):
        bh = h + 1.8 if idx == 2 else h
        bm_classical_wing(mb, x0, y0, x1, y1, 0.0, bh, 4, rng, bay_pitch=5.2)
        bm_beaux_arts_roof(mb, x0, y0, x1, y1, bh + 0.8, rh=6.6, dormer_pitch=10.5)
    es = sp["east_spine"]
    for sy0, sy1 in ((-142.0, -104.0), (-81.0, -44.0), (-20.0, 26.0), (49.0, 99.0)):
        bm_classical_wing(mb, es[0] + 0.25, sy0 + 0.1, es[2] - 0.25, sy1 - 0.1, 0.0, h - 0.35, 4, rng, bay_pitch=5.5, sides="WE")
        bm_beaux_arts_roof(mb, es[0] + 0.25, sy0 + 0.1, es[2] - 0.25, sy1 - 0.1, h + 0.45, rh=5.8, dormer_pitch=11.0, sides="WE")
    wn = sp["west_spine_north"]
    bm_classical_wing(mb, wn[0] + 0.25, 49.1, wn[2] - 0.25, 98.9, 0.0, h - 0.35, 4, rng, bay_pitch=5.5, sides="WE")
    bm_beaux_arts_roof(mb, wn[0] + 0.25, 49.1, wn[2] - 0.25, 98.9, h + 0.45, rh=5.8, dormer_pitch=11.0, sides="WE")
    ws = sp["west_spine_south"]
    bm_classical_wing(mb, ws[0] + 0.25, -141.9, ws[2] - 0.25, -104.1, 0.0, h - 0.35, 4, rng, bay_pitch=5.5, sides="WE")
    bm_beaux_arts_roof(mb, ws[0] + 0.25, -141.9, ws[2] - 0.25, -104.1, h + 0.45, rh=5.8, dormer_pitch=11.0, sides="WE")
    cd = sp["center_dome"]
    bm_ribbed_dome(mb, cd["cx"], cd["cy"], h + 2.4, cd["radius"], cd["drum_h"])
    ed = sp["east_dome"]
    bm_ribbed_dome(mb, ed["cx"], ed["cy"], h + 1.8, ed["radius"], ed["drum_h"])
    pw = sp["portico_west"]
    bm_grand_portico(mb, pw["cx"] - 4.0, pw["cy"], 0.0, "W", pw["width"], pw["depth"], h + 0.4, 6)
    ps_f = sp.get("portico_south")
    if ps_f:
        bm_grand_portico(mb, ps_f["cx"], ps_f["cy"] - 3.6, 0.0, "S", ps_f["width"], ps_f["depth"], h + 0.2, 6)
    for k in range(13):
        ang = math.radians(110.0 + 140.0 * k / 12.0)
        px = 166.0 + 26.0 * math.cos(ang)
        py = -32.0 + 34.0 * math.sin(ang)
        if px < 158.0:
            mb.frustum(px, py, 0.0, 0.52, 0.46, 7.2, 8, M_TRIM)
    mb.to_object("Hero_Fanta_Complex", mats, col, auto_uv_scale=0.14)

    # 6. 英林讲堂 (yinglin_auditorium)
    sp = hl["yinglin_auditorium"]
    mb = MultiBM()
    x0, y0, x1, y1 = sp["bbox"]
    h = sp["height"]
    bm_classical_wing(mb, x0, y0, x1, y1, 0.0, h, 4, rng, bay_pitch=7.0, lit_prob=0.25)
    st = sp["stage_tower"]
    mb.box(st[0], st[1], h + 0.5, st[2], st[3], h + 8.5, M_TRIM)
    mb.box(x0 - 0.6, y0 - 0.6, h + 0.4, x1 + 0.6, y1 + 0.6, h + 2.2, M_SLATE)
    ps = sp["portico_south"]
    bm_grand_portico(mb, ps["cx"], ps["cy"] - 5.2, 0.0, "S", ps["width"], ps["depth"], h - 4.0, 8, arched_portal=False)
    mb.to_object("Hero_Yinglin_Auditorium", mats, col, auto_uv_scale=0.14)

    # 7. 南大门 (south_gate) — Photo-6 monumental tri-arch Roman gateway (NO black slate roof!)
    sp = hl["south_gate"]
    mb = MultiBM()
    x0, y0, x1, y1 = sp["bbox"]
    bm_south_gate_triarch(mb, x0, y0, x1, y1)
    mb.to_object("Hero_South_Gate", mats, col, auto_uv_scale=0.14)

    # 8. 创新大厦双塔 (innovation_towers) — Curtain-wall glass twin towers
    sp = hl["innovation_towers"]
    mb = MultiBM()
    x0, y0, x1, y1 = sp["bbox"]
    mb.box(x0, y0, 0.0, x1, y1, sp["podium_h"], M_CURT)
    mb.box(x0 - 0.5, y0 - 0.5, sp["podium_h"], x1 + 0.5, y1 + 0.5, sp["podium_h"] + 1.4, M_TRIM)
    for tk in ("tower_sw", "tower_ne"):
        tx0, ty0, tx1, ty1, th = sp[tk]
        mb.box(tx0, ty0, sp["podium_h"], tx1, ty1, th, M_CURT)
        for fz in range(int(sp["podium_h"]) + 5, int(th), 6):
            mb.box(tx0 - 0.4, ty0 - 0.4, fz, tx1 + 0.4, ty1 + 0.4, fz + 0.65, M_TRIM)
        mb.box(tx0 - 0.8, ty0 - 0.8, th, tx1 + 0.8, ty1 + 0.8, th + 2.4, M_TRIM)
    mb.to_object("Hero_Innovation_Towers", mats, col, auto_uv_scale=0.14)

    # 9. 平安大道白色斜拉桥 (cable_bridge) — Iconic twin-pylon cable-stayed bridge over Longzi Lake!
    cb = data["cableBridge"]
    mb = MultiBM()
    wx, wy = cb["west"]
    ex, ey = cb["east"]
    dx, dy = ex - wx, ey - wy
    L = math.hypot(dx, dy)
    nx, ny = -dy / L, dx / L
    hw = cb["width"] * 0.5
    dz = cb["deck_z"]
    p_wl = (wx + nx * hw, wy + ny * hw, dz)
    p_wr = (wx - nx * hw, wy - ny * hw, dz)
    p_el = (ex + nx * hw, ey + ny * hw, dz)
    p_er = (ex - nx * hw, ey - ny * hw, dz)
    p_wl_b = (p_wl[0], p_wl[1], dz - 2.0)
    p_wr_b = (p_wr[0], p_wr[1], dz - 2.0)
    p_el_b = (p_el[0], p_el[1], dz - 2.0)
    p_er_b = (p_er[0], p_er[1], dz - 2.0)
    mb.quad(p_wl, p_wr, p_er, p_el, M_SLATE)
    mb.quad(p_wl_b, p_el_b, p_er_b, p_wr_b, M_TRIM)
    mb.quad(p_wl_b, p_wl, p_el, p_el_b, M_TRIM)
    mb.quad(p_wr, p_wr_b, p_er_b, p_er, M_TRIM)
    for py in cb["pylons"]:
        px, ppy, ph = py["x"], py["y"], py["height"]
        mb.box_c(px, ppy, -2.5, 6.5, 5.5, dz + 2.5, M_TRIM)
        for side in (-1.0, 1.0):
            base_x = px
            base_y = ppy + side * 4.5
            top_x = px + 6.0
            top_y = ppy + side * 0.8
            for seg in range(10):
                t0, t1 = seg / 10.0, (seg + 1) / 10.0
                sx0 = base_x + (top_x - base_x) * t0
                sy0 = base_y + (top_y - base_y) * t0
                sz0 = dz + ph * t0
                mb.box_c(sx0, sy0, sz0, 3.2 - t0 * 1.1, 2.2 - t0 * 0.5, ph / 10.0 + 0.3, M_TRIM)
        mb.box_c(px + 2.2, ppy, dz + ph * 0.36, 2.6, 8.2, 2.2, M_TRIM)
        mb.box_c(px + 4.8, ppy, dz + ph * 0.78, 2.4, 4.4, 2.0, M_TRIM)
        for ci in range(1, 9):
            dist = ci * 15.5
            az = dz + ph * (0.48 + ci * 0.056)
            ax = px + 6.0 * ((az - dz) / ph)
            for dir_s in (-1.0, 1.0):
                tx = px + dir_s * (dx / L) * dist
                ty = ppy + dir_s * (dy / L) * dist
                r = 0.16
                mb.quad((ax - r, ppy, az), (ax + r, ppy, az), (tx + r, ty, dz + 0.2), (tx - r, ty, dz + 0.2), M_TRIM)
    mb.to_object("Hero_CableStayed_Bridge", mats, col, auto_uv_scale=0.14)


def build_context_buildings(data, mats, col, th):
    """18F western high-rise towers (multi-bay cream pier ribs & recessed balconies), 6 NW academic buildings, gym & skyline."""
    rng = random.Random(1337)
    mb = MultiBM()
    skip_ids = {
        574091419, 1079679065, 1079679066, 1079679067, 574091418, 574091420,
        545129412, 545129413, 545129414, 1079770663, 1079770664, 574392449,
        1079679064, 1079770665,
        574091402, 574091409, 574091414, 574091415,
        1079770654, 1079770655, 1079770656, 1079770660,
        1079770648, 1079770649, 1079770650, 1079770651,
        1079770652, 1079770653, 1079770657, 1079770658, 1079770659,
        574091416, 1079770647,
    }
    for b in data["buildings"]:
        if b["id"] in skip_ids:
            continue
        x0, y0, x1, y1 = b["bbox"]
        cx, cy, h = (x0 + x1) * 0.5, (y0 + y1) * 0.5, b["height"]
        z0 = th.surface_z(cx, cy) - 0.5
        st = b["style"]

        if st == "living_block":
            # Warm dusty-sandstone 18F western towers w/ vertical cream pier ribs & recessed balconies (photo-7.jpg)
            mb.prism_poly(b["poly"], z0, z0 + h, M_HIGH, cap_top=True)
            sx, sy = x1 - x0, y1 - y0
            mb.box(x0 - 0.5, y0 - 0.5, z0, x1 + 0.5, y1 + 0.5, z0 + 4.8, M_TRIM)
            for fz in range(6, int(h) - 2, 5):
                mb.box(x0 - 0.30, y0 - 0.30, z0 + fz, x1 + 0.30, y1 + 0.30, z0 + fz + 1.55, M_DARK)
                if rng.random() < 0.32:
                    mb.box(x0 - 0.22, y0 - 0.22, z0 + fz + 0.22, x1 + 0.22, y1 + 0.22, z0 + fz + 1.25, M_LIT_W)
            # Vertical cream structural pier ribs breaking up tower massing
            if sx >= sy:
                n_ribs = max(2, int(sx / 9.0))
                for ri in range(n_ribs + 1):
                    rx = x0 + (sx * ri / n_ribs)
                    mb.box(rx - 0.55, y0 - 0.48, z0, rx + 0.55, y1 + 0.48, z0 + h + 0.5, M_TRIM)
            else:
                n_ribs = max(2, int(sy / 9.0))
                for ri in range(n_ribs + 1):
                    ry = y0 + (sy * ri / n_ribs)
                    mb.box(x0 - 0.48, ry - 0.55, z0, x1 + 0.48, ry + 0.55, z0 + h + 0.5, M_TRIM)
            # Stepped rooftop crown parapet & elevator core
            mb.box(x0 - 0.65, y0 - 0.65, z0 + h - 0.4, x1 + 0.65, y1 + 0.65, z0 + h + 1.15, M_TRIM)
            mb.box_c(cx, cy, z0 + h + 0.9, sx * 0.42, sy * 0.48, 3.8, M_STONE)
        elif st == "nw_academic":
            mb.prism_poly(b["poly"], z0, z0 + h, M_STONE, cap_top=True)
            mb.box(x0 - 0.4, y0 - 0.4, z0 + h - 0.7, x1 + 0.4, y1 + 0.4, z0 + h + 0.7, M_TRIM)
            for fz in range(4, int(h) - 2, 4):
                mb.box(x0 - 0.22, y0 - 0.22, z0 + fz, x1 + 0.22, y1 + 0.22, z0 + fz + 1.8, M_GLASS)
                if rng.random() < 0.45:
                    mb.box(x0 - 0.14, y0 - 0.14, z0 + fz + 0.2, x1 + 0.14, y1 + 0.14, z0 + fz + 1.5, M_LIT_W)
        elif st == "gymnasium":
            mb.prism_poly(b["poly"], z0, z0 + h, M_STONE, cap_top=True)
            mb.hip_roof(x0 - 0.5, y0 - 0.5, x1 + 0.5, y1 + 0.5, z0 + h, 5.5, 0.35, M_SLATE)
        else:
            mb.prism_poly(b["poly"], z0, z0 + h, M_HIGH if h >= 28 else M_STONE, cap_top=True)

    mb.to_object("Campus_Context_Buildings", mats, col, auto_uv_scale=0.20)


def _bm_dorm_wing(mb, rect, h, orient, balc, has_solar, rng):
    """6-story Zhengzhou dorm wing: cream 2F plinth, pale sandstone upper (photo-7.jpg), balconies, rooftop solar."""
    x0, y0, x1, y1 = rect
    z_split = 6.6
    # 2F warm cream base + 4F pale cream-sandstone upper volume (matches aerial photo-7.jpg!)
    mb.box(x0, y0, -0.3, x1, y1, z_split, M_STONE)
    mb.box(x0, y0, z_split, x1, y1, h, M_SAND)
    # Horizontal string courses & clean parapet roof cap
    for fz in (3.3, 6.6, 9.8, 13.0, 16.2):
        if fz < h - 0.5:
            mb.box(x0 - 0.22, y0 - 0.22, fz - 0.18, x1 + 0.22, y1 + 0.22, fz + 0.18, M_TRIM)
    mb.box(x0 - 0.45, y0 - 0.45, h - 0.4, x1 + 0.45, y1 + 0.45, h + 0.85, M_TRIM)
    mb.box(x0 + 0.5, y0 + 0.5, h + 0.2, x1 - 0.5, y1 - 0.5, h + 0.9, M_SLATE)

    balc_sides = set(balc)
    for side in ("N", "S", "E", "W"):
        is_balc = side in balc_sides
        if side in ("N", "S"):
            span = (x1 - x0) - 4.4
            if span < 5.0:
                continue
            n_bays = max(2, int(span / 4.2))
            step = span / n_bays
            yf = y1 if side == "N" else y0
            sgn = 1.0 if side == "N" else -1.0
            for i in range(n_bays):
                cx = x0 + 2.2 + (i + 0.5) * step
                bw = min(2.8, step * 0.66)
                for fl in range(6):
                    fz0 = 0.6 + fl * 3.1
                    fz1 = fz0 + 2.25
                    if fz1 > h - 0.5:
                        continue
                    im = M_LIT_W if rng.random() < 0.34 else (M_LIT_C if rng.random() < 0.14 else M_DARK)
                    yb = yf + sgn * 0.08
                    mb.box(cx - bw * 0.5, min(yf, yb), fz0, cx + bw * 0.5, max(yf, yb), fz1, im)
                    if is_balc and fl >= 1:
                        y_out = yf + sgn * 1.15
                        mb.box(cx - bw * 0.58, min(yf, y_out), fz0 - 0.16, cx + bw * 0.58, max(yf, y_out), fz0 + 0.08, M_TRIM)
                        mb.box(cx - bw * 0.58, min(y_out - sgn * 0.14, y_out), fz0 + 0.08, cx + bw * 0.58, max(y_out - sgn * 0.14, y_out), fz0 + 1.02, M_BRONZE)
        else:
            span = (y1 - y0) - 4.4
            if span < 5.0:
                continue
            n_bays = max(2, int(span / 4.2))
            step = span / n_bays
            xf = x1 if side == "E" else x0
            sgn = 1.0 if side == "E" else -1.0
            for i in range(n_bays):
                cy = y0 + 2.2 + (i + 0.5) * step
                bw = min(2.8, step * 0.66)
                for fl in range(6):
                    fz0 = 0.6 + fl * 3.1
                    fz1 = fz0 + 2.25
                    if fz1 > h - 0.5:
                        continue
                    im = M_LIT_W if rng.random() < 0.34 else (M_LIT_C if rng.random() < 0.14 else M_DARK)
                    xb = xf + sgn * 0.08
                    mb.box(min(xf, xb), cy - bw * 0.5, fz0, max(xf, xb), cy + bw * 0.5, fz1, im)
                    if is_balc and fl >= 1:
                        x_out = xf + sgn * 1.15
                        mb.box(min(xf, x_out), cy - bw * 0.58, fz0 - 0.16, max(xf, x_out), cy + bw * 0.58, fz0 + 0.08, M_TRIM)
                        mb.box(min(x_out - sgn * 0.14, x_out), cy - bw * 0.58, fz0 + 0.08, max(x_out - sgn * 0.14, x_out), cy + bw * 0.58, fz0 + 1.02, M_BRONZE)

    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    if orient == "EW":
        mb.box_c(x0 + 6.5, cy, h + 0.85, 5.2, 5.6, 2.8, M_STONE)
        mb.box_c(x1 - 6.5, cy, h + 0.85, 5.2, 5.6, 2.8, M_STONE)
        if has_solar:
            for si in range(5):
                sx = x0 + 13.5 + si * ((x1 - x0 - 27.0) / 4.0)
                for row_y in (cy - 3.6, cy + 3.6):
                    mb.quad(
                        (sx - 3.2, row_y - 1.5, h + 1.1),
                        (sx + 3.2, row_y - 1.5, h + 1.1),
                        (sx + 3.2, row_y + 1.5, h + 2.5),
                        (sx - 3.2, row_y + 1.5, h + 2.5),
                        M_SOLAR,
                    )
                    mb.box(sx - 3.0, row_y + 1.1, h + 0.85, sx + 3.0, row_y + 1.45, h + 2.4, M_BRONZE)
    else:
        mb.box_c(cx, cy, h + 0.85, 5.6, 5.2, 2.8, M_STONE)


def _bm_dining_block(mb, rect, h, entry_face, has_canopy=True):
    """Modern 3F stepped university dining hall: muted tan-stone framing (photo-4), mullioned ribbon glazing, skylight."""
    x0, y0, x1, y1 = rect
    mb.box(x0, y0, -0.3, x1, y1, 4.4, M_TERRA)
    mb.box(x0 - 0.5, y0 - 0.5, 4.2, x1 + 0.5, y1 + 0.5, 5.0, M_TRIM)
    mb.box(x0 + 0.55, y0 + 0.55, 4.9, x1 - 0.55, y1 - 0.55, h - 1.4, M_CANT_G)
    mb.box(x0 - 0.4, y0 - 0.4, 9.2, x1 + 0.4, y1 + 0.4, 9.85, M_TRIM)
    mb.box(x0 + 0.2, y0 - 0.08, 0.5, x1 - 0.2, y1 + 0.08, 3.8, M_CANT_G)
    mb.box(x0 - 0.08, y0 + 0.2, 0.5, x1 + 0.08, y1 - 0.2, 3.8, M_CANT_G)
    # Slim dark bronze curtain-wall mullions (every 2.4m) + horizontal transoms proud by 0.10m outside 2F/3F glass!
    gx0, gy0, gx1, gy1 = x0 + 0.45, y0 + 0.45, x1 - 0.45, y1 - 0.45
    xm_pos = gx0 + 2.4
    while xm_pos < gx1 - 1.0:
        mb.box(xm_pos - 0.05, gy0 - 0.04, 4.9, xm_pos + 0.05, gy0 + 0.10, h - 1.4, M_BRONZE)
        mb.box(xm_pos - 0.05, gy1 - 0.10, 4.9, xm_pos + 0.05, gy1 + 0.04, h - 1.4, M_BRONZE)
        xm_pos += 2.4
    ym_pos = gy0 + 2.4
    while ym_pos < gy1 - 1.0:
        mb.box(gx0 - 0.04, ym_pos - 0.05, 4.9, gx0 + 0.10, ym_pos + 0.05, h - 1.4, M_BRONZE)
        mb.box(gx1 - 0.10, ym_pos - 0.05, 4.9, gx1 + 0.04, ym_pos + 0.05, h - 1.4, M_BRONZE)
        ym_pos += 2.4
    for tz in (6.6, 8.0, 11.2, 12.6):
        if tz < h - 1.6:
            mb.box(gx0 - 0.05, gy0 - 0.05, tz - 0.05, gx1 + 0.05, gy0 + 0.08, tz + 0.05, M_BRONZE)
            mb.box(gx0 - 0.05, gy1 - 0.08, tz - 0.05, gx1 + 0.05, gy1 + 0.05, tz + 0.05, M_BRONZE)
            mb.box(gx0 - 0.05, gy0 - 0.05, tz - 0.05, gx0 + 0.08, gy1 + 0.05, tz + 0.05, M_BRONZE)
            mb.box(gx1 - 0.08, gy0 - 0.05, tz - 0.05, gx1 + 0.05, gy1 + 0.05, tz + 0.05, M_BRONZE)
    for xm in range(int(x0) + 4, int(x1) - 2, 7):
        mb.box(xm - 0.35, y0 - 0.25, 0.0, xm + 0.35, y0 + 0.25, h - 1.0, M_TERRA)
        mb.box(xm - 0.35, y1 - 0.25, 0.0, xm + 0.35, y1 + 0.25, h - 1.0, M_TERRA)
    for ym in range(int(y0) + 4, int(y1) - 2, 7):
        mb.box(x0 - 0.25, ym - 0.35, 0.0, x0 + 0.25, ym + 0.35, h - 1.0, M_TERRA)
        mb.box(x1 - 0.25, ym - 0.35, 0.0, x1 + 0.25, ym + 0.35, h - 1.0, M_TERRA)
    mb.box(x0 - 0.9, y0 - 0.9, h - 1.4, x1 + 0.9, y1 + 0.9, h - 0.2, M_TERRA)
    mb.box(x0 - 0.7, y0 - 0.7, h - 0.2, x1 + 0.7, y1 + 0.7, h + 1.0, M_TRIM)
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    sx, sy = x1 - x0, y1 - y0
    mb.hip_roof(cx - sx * 0.26, cy - sy * 0.22, cx + sx * 0.26, cy + sy * 0.22, h + 0.9, 2.8, 0.25, M_SKY)
    mb.box_c(x0 + 7.0, y1 - 7.0, h + 0.9, 5.2, 3.8, 2.4, M_CURB)
    mb.box_c(x1 - 7.0, y0 + 7.0, h + 0.9, 4.6, 4.2, 2.2, M_CURB)
    if has_canopy:
        if entry_face == "W":
            mb.box(x0 - 5.5, cy - 11.0, 4.4, x0 + 0.2, cy + 11.0, 5.4, M_TRIM)
            mb.box(x0 - 4.8, cy - 10.4, 0.0, x0 - 4.2, cy - 9.8, 4.2, M_BRONZE)
            mb.box(x0 - 4.8, cy + 9.8, 0.0, x0 - 4.2, cy + 10.4, 4.2, M_BRONZE)
            mb.box(x0 - 2.6, cy - 12.0, -0.1, x0, cy + 12.0, 0.35, M_CURB)
        elif entry_face == "E":
            mb.box(x1 - 0.2, cy - 11.0, 4.4, x1 + 5.5, cy + 11.0, 5.4, M_TRIM)
            mb.box(x1 + 4.2, cy - 10.4, 0.0, x1 + 4.8, cy - 9.8, 4.2, M_BRONZE)
            mb.box(x1 + 4.2, cy + 9.8, 0.0, x1 + 4.8, cy + 10.4, 4.2, M_BRONZE)
            mb.box(x1, cy - 12.0, -0.1, x1 + 2.6, cy + 12.0, 0.35, M_CURB)
        elif entry_face == "S":
            mb.box(cx - 11.0, y0 - 5.5, 4.4, cx + 11.0, y0 + 0.2, 5.4, M_TRIM)
            mb.box(cx - 10.4, y0 - 4.8, 0.0, cx - 9.8, y0 - 4.2, 4.2, M_BRONZE)
            mb.box(cx + 9.8, y0 - 4.8, 0.0, cx + 10.4, y0 - 4.2, 4.2, M_BRONZE)


def _bm_nanyuan_canteen_hero(mb, c1):
    """Photo-4 faithful Nanyuan Canteen (`南苑餐厅`): louvered golden sign tower, 1F retail storefronts, glass-and-concrete pergola & open outdoor stairs."""
    rx0, ry0, rx1, ry1 = 442.2, -39.2, 459.9, -31.0
    mb.box(rx0, ry0, -0.1, rx1, ry1, 5.2, M_TRIM)
    mb.box(rx0 - 0.3, ry0 - 0.3, 4.9, rx1 + 0.3, ry1 + 0.3, 5.45, M_TRIM)
    for st in range(3):
        mb.box(rx0 + 1.2, ry0 - 1.1 + st * 0.34, -0.1 + st * 0.14, rx1 - 1.2, ry0 + 0.05, 0.14 + st * 0.14, M_CURB)
    mb.quad_uv((rx0 + 0.2, ry0 - 0.08, 0.45), (rx1 - 0.2, ry0 - 0.08, 0.45),
               (rx1 - 0.2, ry0 - 0.08, 4.85), (rx0 + 0.2, ry0 - 0.08, 4.85),
               (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), M_RETAIL)
    mb.quad_uv((rx0 - 0.08, ry1 - 0.2, 0.45), (rx0 - 0.08, ry0 + 0.2, 0.45),
               (rx0 - 0.08, ry0 + 0.2, 4.85), (rx0 - 0.08, ry1 - 0.2, 4.85),
               (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), M_RETAIL)

    wx = 459.95
    mb.quad_uv((wx, -39.4, 0.35), (wx, -59.6, 0.35), (wx, -59.6, 4.55), (wx, -39.4, 4.55),
               (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), M_RETAIL)

    # 2. Raised vertical dark metallic louvered `南苑餐厅` illuminated golden sign tower (clears pergola beam!)
    tx0, ty0, tx1, ty1 = 453.2, -35.6, 459.2, -30.2
    tcx, tcy = 0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1)
    mb.box(tcx - 2.3, tcy - 2.2, 4.8, tcx + 2.3, tcy + 2.2, 16.0, M_CURB)
    mb.box(tcx - 3.6, tcy - 3.0, 11.4, tcx + 3.2, tcy + 2.8, 12.1, M_TRIM)
    mb.box(tcx - 3.6, tcy - 3.0, 12.1, tcx + 3.2, tcy - 2.85, 13.0, M_BRONZE)
    sx0, sy0, sx1, sy1, sz0, sz1 = tcx - 2.0, tcy - 2.1, tcx + 2.0, tcy + 2.1, 15.8, 26.2
    mb.box(sx0, sy0, sz0, sx1, sy1, sz1, M_BRONZE)
    mb.quad_uv((sx0, sy0 - 0.07, sz0), (sx1, sy0 - 0.07, sz0), (sx1, sy0 - 0.07, sz1), (sx0, sy0 - 0.07, sz1),
               (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), M_NANYUAN_SIGN)
    mb.quad_uv((sx0 - 0.07, sy1, sz0), (sx0 - 0.07, sy0, sz0), (sx0 - 0.07, sy0, sz1), (sx0 - 0.07, sy1, sz1),
               (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), M_NANYUAN_SIGN)
    mb.quad_uv((sx1, sy1 + 0.07, sz0), (sx0, sy1 + 0.07, sz0), (sx0, sy1 + 0.07, sz1), (sx1, sy1 + 0.07, sz1),
               (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), M_NANYUAN_SIGN)
    mb.quad_uv((sx1 + 0.07, sy0, sz0), (sx1 + 0.07, sy1, sz0), (sx1 + 0.07, sy1, sz1), (sx1 + 0.07, sy0, sz1),
               (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), M_NANYUAN_SIGN)

    # 3. Cantilevered glass-and-concrete pergola skylight canopy + open sloped outdoor staircase!
    px0, px1, py0, py1 = 445.0, 460.2, -59.5, -39.2
    for cx_p in (px0 + 0.8, 452.6):
        for cy_p in (py0 + 1.0, -52.5, -45.8, py1 - 0.8):
            mb.box_c(cx_p, cy_p, 0.0, 0.85, 0.85, 8.8, M_CURB)
    for cy_b in (-58.5, -54.5, -50.5, -46.5, -42.5, -39.8):
        mb.box(px0 - 1.2, cy_b - 0.28, 8.5, px1 + 0.1, cy_b + 0.28, 9.2, M_TRIM)
    mb.box(px0 - 0.6, py0 - 0.4, 8.6, px0 + 0.1, py1 + 0.4, 9.15, M_BRONZE)
    mb.box(452.3, py0 - 0.4, 8.9, 452.9, py1 + 0.4, 9.45, M_BRONZE)
    mb.quad((px0 - 1.2, py0 - 0.3, 8.95), (px1 + 0.1, py0 - 0.3, 9.85),
            (px1 + 0.1, py1 + 0.3, 9.85), (px0 - 1.2, py1 + 0.3, 8.95), M_SKY)
    n_steps = 12
    for si in range(n_steps):
        t0 = si / n_steps
        sy_s = -53.5 + t0 * 11.0
        sz_s = 0.2 + t0 * 4.5
        mb.box(455.2, sy_s, 0.0, 459.4, sy_s + 1.05, sz_s, M_CURB)
        # Open slim vertical baluster post along outer stair edge (no solid black wall!)
        mb.box_c(455.12, sy_s + 0.45, sz_s, 0.07, 0.07, 0.96, M_BRONZE)
    # Sloped diagonal top handrail ribbon rising from z=1.1 at y=-53.5 to z=5.5 at y=-42.5
    mb.quad((455.06, -53.5, 1.06), (455.18, -53.5, 1.06), (455.18, -42.5, 5.46), (455.06, -42.5, 5.46), M_BRONZE)
    mb.quad((455.06, -53.5, 1.14), (455.06, -42.5, 5.54), (455.06, -42.5, 5.46), (455.06, -53.5, 1.06), M_BRONZE)
    mb.quad((455.18, -53.5, 1.06), (455.18, -42.5, 5.46), (455.18, -42.5, 5.54), (455.18, -53.5, 1.14), M_BRONZE)


def build_east_district(data, mats, col, th):
    """Build 9 open U/E-shaped pale sandstone dorm courtyards, 9 gatehouses, Nanyuan Canteen 1 & Canteen 2, Bathhouse & Logistics."""
    ed = data.get("eastDistrict")
    if not ed:
        return
    rng = random.Random(202604)
    mb = MultiBM()

    for w in ed.get("dormWings", []):
        _bm_dorm_wing(mb, w["rect"], w["h"], w["orient"], w.get("balc", "S"), w.get("solar", False), rng)

    for g in ed.get("gatehouses", []):
        x0, y0, x1, y1 = g["rect"]
        h = g.get("h", 7.5)
        facing = g.get("facing", "E")
        sgn = 1.0 if facing == "E" else -1.0
        mb.box(x0, y0, -0.2, x1, y0 + 4.4, h, M_STONE)
        mb.box(x0, y1 - 4.4, -0.2, x1, y1, h, M_STONE)
        mb.box(x0, y0 + 4.4, 3.8, x1, y1 - 4.4, h, M_SAND)
        xf = x1 if facing == "E" else x0
        mb.box(min(xf - sgn * 1.4, xf), y0 + 4.6, 0.0, max(xf - sgn * 1.4, xf), y1 - 4.6, 3.8, M_CANT_G)
        mb.box(min(xf, xf + sgn * 2.6), y0 - 0.6, 3.6, max(xf, xf + sgn * 2.6), y1 + 0.6, 4.3, M_TRIM)
        mb.box(x0 - 0.5, y0 - 0.5, h, x1 + 0.5, y1 + 0.5, h + 0.7, M_TRIM)
        mb.hip_roof(x0 - 0.3, y0 - 0.3, x1 + 0.3, y1 + 0.3, h + 0.7, 2.2, 0.35, M_SLATE)

    c1 = ed.get("canteen1")
    if c1:
        _bm_dining_block(mb, c1["northBlock"], c1["h"], "S", has_canopy=False)
        _bm_dining_block(mb, c1["seBlock"], c1["h"] - 0.8, "W", has_canopy=False)
        _bm_nanyuan_canteen_hero(mb, c1)

    c2 = ed.get("canteen2")
    if c2:
        _bm_dining_block(mb, c2["mainBlock"], c2["h"], "E", has_canopy=True)

    bh = ed.get("bathhouse")
    if bh:
        x0, y0, x1, y1 = bh["rect"]
        h = bh["h"]
        mb.box(x0, y0, -0.2, x1, y1, h, M_STONE)
        mb.box(x0 - 0.4, y0 - 0.4, h - 0.4, x1 + 0.4, y1 + 0.4, h + 0.6, M_TRIM)
        mb.box(x0 + 0.2, y0 - 0.12, 3.6, x1 - 0.2, y1 + 0.12, 6.2, M_GLASS)
        for sx in range(int(x0) + 7, int(x1) - 6, 9):
            mb.quad((sx - 3.0, y0 + 8.0, h + 0.8), (sx + 3.0, y0 + 8.0, h + 0.8), (sx + 3.0, y0 + 13.0, h + 2.5), (sx - 3.0, y0 + 13.0, h + 2.5), M_SOLAR)
            mb.quad((sx - 3.0, y1 - 16.0, h + 0.8), (sx + 3.0, y1 - 16.0, h + 0.8), (sx + 3.0, y1 - 11.0, h + 2.5), (sx - 3.0, y1 - 11.0, h + 2.5), M_SOLAR)

    lg = ed.get("logistics")
    if lg:
        x0, y0, x1, y1 = lg["rect"]
        h = lg["h"]
        mb.box(x0, y0, -0.2, x1, y1, h, M_STONE)
        mb.box(x0 - 0.35, y0 - 0.35, h - 0.3, x1 + 0.35, y1 + 0.35, h + 0.6, M_TRIM)
        for fz in (3.2, 6.4, 9.4):
            mb.box(x0 - 0.1, y0 + 2.0, fz, x1 + 0.1, y1 - 2.0, fz + 1.6, M_DARK)

    for gr in ed.get("courtyardGardens", []):
        gx0, gy0, gx1, gy1 = gr
        mb.box(gx0, gy0, 0.0, gx1, gy0 + 0.45, 0.24, M_CURB)
        mb.box(gx0, gy1 - 0.45, 0.0, gx1, gy1, 0.24, M_CURB)
        mb.box(gx0, gy0, 0.0, gx0 + 0.45, gy1, 0.24, M_CURB)
        mb.box(gx1 - 0.45, gy0, 0.0, gx1, gy1, 0.24, M_CURB)

    mb.to_object("East_Dorms_And_Canteens", mats, col, auto_uv_scale=0.18)

    bm_g = bmesh.new()
    for gx0, gy0, gx1, gy1 in ed.get("courtyardGardens", []):
        bm_g.faces.new([
            bm_g.verts.new((gx0 + 0.4, gy0 + 0.4, 0.09)),
            bm_g.verts.new((gx1 - 0.4, gy0 + 0.4, 0.09)),
            bm_g.verts.new((gx1 - 0.4, gy1 - 0.4, 0.09)),
            bm_g.verts.new((gx0 + 0.4, gy1 - 0.4, 0.09)),
        ])
    bmesh.ops.recalc_face_normals(bm_g, faces=bm_g.faces)
    gm = bpy.data.meshes.new("East_Dorm_Courtyard_Lawns")
    bm_g.to_mesh(gm)
    bm_g.free()
    gm.materials.append(mats["turf"])
    link_obj(bpy.data.objects.new("East_Dorm_Courtyard_Lawns", gm), col)


# ---------------------------------------------------------------------------
# Terrain (sculpted + real satellite orthophoto UV), water, roads, sports
# ---------------------------------------------------------------------------
def build_terrain_and_water(data, mats, sat_meta, th, col):
    # v6: 100% Solid 3D Multi-Material Terrain driven by real DEM + engineered grading (ZERO satellite wallpaper!)
    dem = data.get("elevationGrid")
    if dem:
        x_min, x_max = float(dem["xMin"]), float(dem["xMax"])
        y_min, y_max = float(dem["yMin"]), float(dem["yMax"])
    else:
        x_min, x_max, y_min, y_max = -1450.0, 980.0, -1050.0, 1050.0

    nx, ny = 180, 156
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    grid = []
    for j in range(ny + 1):
        v = j / ny
        y = y_min + v * (y_max - y_min)
        row = []
        for i in range(nx + 1):
            u = i / nx
            x = x_min + u * (x_max - x_min)
            z = th.z(x, y, include_basins=True)
            row.append(bm.verts.new((x, y, z)))
        grid.append(row)

    terrain_mat_keys = ["meadow", "forest_floor", "riparian_bank", "urban_paving"]
    c_poly = data.get("campusBoundary", [])
    c_bx0, c_bx1 = min(p[0] for p in c_poly), max(p[0] for p in c_poly) if c_poly else (-590, 646)
    c_by0, c_by1 = min(p[1] for p in c_poly), max(p[1] for p in c_poly) if c_poly else (-514, 755)
    for j in range(ny):
        for i in range(nx):
            v00, v10, v11, v01 = grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]
            f = bm.faces.new((v00, v10, v11, v01))
            f.smooth = True
            cx = 0.25 * (v00.co.x + v10.co.x + v11.co.x + v01.co.x)
            cy = 0.25 * (v00.co.y + v10.co.y + v11.co.y + v01.co.y)
            cz = 0.25 * (v00.co.z + v10.co.z + v11.co.z + v01.co.z)
            z_span = max(v00.co.z, v10.co.z, v11.co.z, v01.co.z) - min(v00.co.z, v10.co.z, v11.co.z, v01.co.z)
            in_cp = (c_bx0 <= cx <= c_bx1 and c_by0 <= cy <= c_by1) and pip(cx, cy, c_poly) if c_poly else False
            if cz < -0.10 or (z_span > 0.35 and cz < 1.35 and th.near_water_dist(cx, cy, 18.0) < 18.0):
                mi = 2  # riparian_bank
                uv_s = 0.14
            elif th.hill_z(cx, cy) > 0.65 or (-198 <= cx <= 46 and -180 <= cy <= 8):
                mi = 1  # forest_floor
                uv_s = 0.11
            elif (not in_cp) and (cx > 635 or cy < -515 or cy > 650 or cx < -1055):
                mi = 3  # urban_paving
                uv_s = 0.08
            else:
                mi = 0  # meadow (turf_grass PBR)
                uv_s = 0.14
            f.material_index = mi
            for loop in f.loops:
                co = loop.vert.co
                loop[uv_layer].uv = (co.x * uv_s, co.y * uv_s)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("HENAU_Terrain_3D")
    bm.to_mesh(mesh)
    bm.free()
    for mk in terrain_mat_keys:
        mesh.materials.append(mats[mk])
    obj = bpy.data.objects.new("HENAU_Terrain_3D", mesh)
    link_obj(obj, col)

    # Distant Zhengzhou horizon apron positioned below recessed outer DEM valleys
    bm_hz = bmesh.new()
    bmesh.ops.create_circle(bm_hz, cap_ends=True, cap_tris=False, segments=48, radius=6500.0, matrix=Matrix.Translation((-200.0, 60.0, -1.65)))
    hm = bpy.data.meshes.new("Horizon_Apron")
    bm_hz.to_mesh(hm)
    bm_hz.free()
    hm.materials.append(mats["horizon_ground"])
    link_obj(bpy.data.objects.new("Horizon_Apron", hm), col)

    # Water bodies (smooth glossy horizontal planes at z = 0.0 inside recessed basins & Jialu branch river!)
    for wt in data["waters"]:
        bm = bmesh.new()
        vs = [bm.verts.new((p[0], p[1], 0.0)) for p in wt["poly"]]
        f = bm.faces.new(vs)
        f.smooth = False
        bmesh.ops.triangulate(bm, faces=[f])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        wmesh = bpy.data.meshes.new(f"Water_{wt['id']}")
        bm.to_mesh(wmesh)
        bm.free()
        wmesh.materials.append(mats["canal_water"] if wt["tint"] == "canal" else mats["water"])
        wobj = bpy.data.objects.new(f"Water_{wt['id']}", wmesh)
        link_obj(wobj, col)

    # Continuous 3D sloped stone shoreline revetments around lakes, river & wooded islands
    mb_rev = MultiBM()
    def add_revetment_ring(poly, z_bot=-0.55, z_top=0.30, w_out=1.55, outward=True):
        n = len(poly)
        if n < 3:
            return
        sgn = 1.0 if outward else -1.0
        for i in range(n):
            ax, ay = poly[i]
            bx, by = poly[(i + 1) % n]
            dx, dy = bx - ax, by - ay
            L = math.hypot(dx, dy)
            if L < 0.8:
                continue
            # Outward normal for CCW ring is (dy/L, -dx/L)
            nx_v, ny_v = (dy / L) * sgn, (-dx / L) * sgn
            if max(abs(ax), abs(bx)) > 1445 or max(abs(ay), abs(by)) > 1045:
                continue
            p_in_a = (ax - nx_v * 0.35, ay - ny_v * 0.35, z_bot)
            p_in_b = (bx - nx_v * 0.35, by - ny_v * 0.35, z_bot)
            p_cr_a = (ax + nx_v * 0.55, ay + ny_v * 0.55, z_top)
            p_cr_b = (bx + nx_v * 0.55, by + ny_v * 0.55, z_top)
            p_bk_a = (ax + nx_v * w_out, ay + ny_v * w_out, z_top + 0.04)
            p_bk_b = (bx + nx_v * w_out, by + ny_v * w_out, z_top + 0.04)
            u0, u1 = 0.0, L / 6.0
            mb_rev.quad_uv(p_in_a, p_in_b, p_cr_b, p_cr_a, (u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0), M_QUAY)
            mb_rev.quad(p_cr_a, p_cr_b, p_bk_b, p_bk_a, M_CURB)

    for wt in data["waters"]:
        if wt["id"] in ("south_lake", "longzi_lake", "east_pond", "jialu_branch_river"):
            add_revetment_ring(wt["poly"], z_bot=-0.65, z_top=0.32 if wt["id"] != "jialu_branch_river" else 0.72, w_out=1.65, outward=True)
        for isl in wt.get("islands", []):
            add_revetment_ring(isl, z_bot=-0.55, z_top=0.45, w_out=1.20, outward=False)
    mb_rev.to_object("Shoreline_Revetments", mats, col, auto_uv_scale=0.18)

    # Longzi Lake east timber boardwalk + slim railing posts
    bw = data.get("boardwalk", [])
    if len(bw) >= 2:
        bm = bmesh.new()
        bm_r = MultiBM()
        for i in range(len(bw) - 1):
            ax, ay = bw[i]
            bx, by = bw[i + 1]
            L = math.hypot(bx - ax, by - ay)
            if L < 1.0:
                continue
            nx_v, ny_v = -(by - ay) / L, (bx - ax) / L
            hw = 3.2
            z0 = 0.65
            v = [
                bm.verts.new((ax - nx_v * hw, ay - ny_v * hw, z0)),
                bm.verts.new((ax + nx_v * hw, ay + ny_v * hw, z0)),
                bm.verts.new((bx + nx_v * hw, by + ny_v * hw, z0)),
                bm.verts.new((bx - nx_v * hw, by - ny_v * hw, z0)),
            ]
            bm.faces.new(v)
            rx, ry = ax - nx_v * (hw - 0.15), ay - ny_v * (hw - 0.15)
            rx2, ry2 = bx - nx_v * (hw - 0.15), by - ny_v * (hw - 0.15)
            bm_r.box_c(rx, ry, z0, 0.18, 0.18, 1.05, M_BRONZE)
            bm_r.quad((rx, ry, z0 + 0.96), (rx2, ry2, z0 + 0.96), (rx2, ry2, z0 + 1.06), (rx, ry, z0 + 1.06), M_BRONZE)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bmesh_d = bpy.data.meshes.new("Longzi_Boardwalk")
        bm.to_mesh(bmesh_d)
        bm.free()
        bmesh_d.materials.append(mats["wood_deck"])
        link_obj(bpy.data.objects.new("Longzi_Boardwalk", bmesh_d), col)
        bm_r.to_object("Longzi_Boardwalk_Railings", mats, col)

    # Wet granite ceremonial plazas (prime puddle reflection mirrors with world-space flamed-slab UVs!)
    bm_pl = bmesh.new()
    pl_uv = bm_pl.loops.layers.uv.new("UVMap")
    for pl in data["plazas"]:
        x0, y0, x1, y1 = pl["rect"]
        z = 0.085
        f = bm_pl.faces.new([
            bm_pl.verts.new((x0, y0, z)), bm_pl.verts.new((x1, y0, z)),
            bm_pl.verts.new((x1, y1, z)), bm_pl.verts.new((x0, y1, z)),
        ])
        for l in f.loops:
            l[pl_uv].uv = (l.vert.co.x * 0.28, l.vert.co.y * 0.28)
    bmesh.ops.recalc_face_normals(bm_pl, faces=bm_pl.faces)
    pmesh = bpy.data.meshes.new("Ceremonial_Plazas")
    bm_pl.to_mesh(pmesh)
    bm_pl.free()
    pmesh.materials.append(mats["wet_plaza"])
    link_obj(bpy.data.objects.new("Ceremonial_Plazas", pmesh), col)

    # Photo-7 iconic South Gate oval landscaped island + manicured emerald Fanta South Meadow
    sgo = data.get("southGateOval")
    if sgo:
        cx, cy, rx, ry = sgo["cx"], sgo["cy"], sgo["rx"], sgo["ry"]
        mb_ov = MultiBM()
        segs = 32
        ring_in = [(cx + rx * math.cos(2 * math.pi * k / segs), cy + ry * math.sin(2 * math.pi * k / segs)) for k in range(segs)]
        ring_out = [(cx + (rx + 0.55) * math.cos(2 * math.pi * k / segs), cy + (ry + 0.55) * math.sin(2 * math.pi * k / segs)) for k in range(segs)]
        for k in range(segs):
            k2 = (k + 1) % segs
            mb_ov.quad((ring_out[k][0], ring_out[k][1], 0.0), (ring_out[k2][0], ring_out[k2][1], 0.0),
                       (ring_out[k2][0], ring_out[k2][1], 0.30), (ring_out[k][0], ring_out[k][1], 0.30), M_CURB)
            mb_ov.quad((ring_in[k][0], ring_in[k][1], 0.30), (ring_out[k][0], ring_out[k][1], 0.30),
                       (ring_out[k2][0], ring_out[k2][1], 0.30), (ring_in[k2][0], ring_in[k2][1], 0.30), M_CURB)
        mb_ov.prism_poly(ring_in, 0.04, 0.16, M_MEADOW, cap_top=True)
        mb_ov.to_object("South_Gate_Oval_Island", mats, col, auto_uv_scale=0.14)

    fsm = data.get("fantaSouthMeadow")
    if fsm:
        fx0, fy0, fx1, fy1 = fsm
        bm_fm = bmesh.new()
        fm_uv = bm_fm.loops.layers.uv.new("UVMap")
        f = bm_fm.faces.new([
            bm_fm.verts.new((fx0, fy0, 0.062)), bm_fm.verts.new((fx1, fy0, 0.062)),
            bm_fm.verts.new((fx1, fy1, 0.062)), bm_fm.verts.new((fx0, fy1, 0.062)),
        ])
        for l in f.loops:
            l[fm_uv].uv = (l.vert.co.x * 0.14, l.vert.co.y * 0.14)
        bmesh.ops.recalc_face_normals(bm_fm, faces=bm_fm.faces)
        fmm = bpy.data.meshes.new("Fanta_South_Meadow")
        bm_fm.to_mesh(fmm)
        bm_fm.free()
        fmm.materials.append(mats["meadow"])
        link_obj(bpy.data.objects.new("Fanta_South_Meadow", fmm), col)

    # Helper to draw subdivided ribbon along polyline draped on terrain
    gate_plaza = (36.0, -456.0, 110.0, -403.0)

    def add_ribbon(target_bm, pts, width, z_off, max_seg=6.0, mat_idx=None, max_z=99.0, skip_rect=None):
        hw = width * 0.5
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            L = math.hypot(bx - ax, by - ay)
            if L < 0.8:
                continue
            nx_v, ny_v = -(by - ay) / L, (bx - ax) / L
            seg_len = max_seg
            if skip_rect is not None:
                rx0, ry0, rx1, ry1 = skip_rect
                if max(ax, bx) >= rx0 and min(ax, bx) <= rx1 and max(ay, by) >= ry0 and min(ay, by) <= ry1:
                    seg_len = min(seg_len, 4.0)
            n_sub = max(1, int(math.ceil(L / seg_len)))
            for si in range(n_sub):
                t0, t1 = si / n_sub, (si + 1) / n_sub
                sx0, sy0 = ax + (bx - ax) * t0, ay + (by - ay) * t0
                sx1, sy1 = ax + (bx - ax) * t1, ay + (by - ay) * t1
                if skip_rect is not None:
                    rx0, ry0, rx1, ry1 = skip_rect
                    mx, my = 0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1)
                    if rx0 <= mx <= rx1 and ry0 <= my <= ry1:
                        continue
                z0 = th.surface_z(sx0, sy0) + z_off
                z1 = th.surface_z(sx1, sy1) + z_off
                if z0 > max_z or z1 > max_z:
                    continue
                if mat_idx is None:
                    target_bm.faces.new([
                        target_bm.verts.new((sx0 - nx_v * hw, sy0 - ny_v * hw, z0)),
                        target_bm.verts.new((sx0 + nx_v * hw, sy0 + ny_v * hw, z0)),
                        target_bm.verts.new((sx1 + nx_v * hw, sy1 + ny_v * hw, z1)),
                        target_bm.verts.new((sx1 - nx_v * hw, sy1 - ny_v * hw, z1)),
                    ])
                else:
                    target_bm.quad(
                        (sx0 - nx_v * hw, sy0 - ny_v * hw, z0),
                        (sx0 + nx_v * hw, sy0 + ny_v * hw, z0),
                        (sx1 + nx_v * hw, sy1 + ny_v * hw, z1),
                        (sx1 - nx_v * hw, sy1 - ny_v * hw, z1),
                        mat_idx,
                    )

    # 3D Building Plinth Aprons (`散水台基`), Avenue Medians, West/NW Courtyards, Rest Pads & Tree-Pit Curbs!
    gp = data.get("groundParcels", {})
    mb_gr = MultiBM()
    def _inside_water_strict(px, py):
        for wid, tint, x0, x1, y0, y1, poly, isls in th.waters:
            if x0 <= px <= x1 and y0 <= py <= y1 and pip(px, py, poly):
                if any(ix0 <= px <= ix1 and iy0 <= py <= iy1 and pip(px, py, ipoly) for ix0, ix1, iy0, iy1, ipoly in isls):
                    return False
                return True
        return False

    for x0, y0, x1, y1 in gp.get("buildingAprons", []):
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if _inside_water_strict(cx, cy):
            continue
        # Keep top at z=0.072 (below 0.085 ceremonial wet granite plazas!) so plazas reflect unobstructed
        az = th.surface_z(cx, cy) + 0.072
        mb_gr.box(x0, y0, az - 0.25, x1, y1, az, M_APRON)

    for mx0, my0, mx1, my1 in gp.get("avenueMedians", []):
        mz = th.surface_z(0.5 * (mx0 + mx1), 0.5 * (my0 + my1))
        mb_gr.box(mx0, my0, mz - 0.05, mx1, my1, mz + 0.16, M_CURB)
        if (mx1 - mx0) > 1.2 and (my1 - my0) > 1.2:
            mb_gr.box(mx0 + 0.26, my0 + 0.26, mz + 0.08, mx1 - 0.26, my1 - 0.26, mz + 0.18, M_MEADOW)

    wc = gp.get("westCourtyards", {})
    for lx0, ly0, lx1, ly1 in wc.get("lawns", []):
        mb_gr.box(lx0, ly0, -0.04, lx1, ly1, 0.11, M_CURB)
        if (lx1 - lx0) > 1.6 and (ly1 - ly0) > 1.6:
            mb_gr.box(lx0 + 0.35, ly0 + 0.35, 0.04, lx1 - 0.35, ly1 - 0.35, 0.135, M_MEADOW)
    for wpts in wc.get("walkways", []):
        add_ribbon(mb_gr, wpts, 2.8, 0.145, max_seg=8.0, mat_idx=M_FOOT, max_z=2.0)

    nwc = gp.get("nwCourtyard", {})
    for px0, py0, px1, py1 in nwc.get("plazaRects", []):
        mb_gr.box(px0, py0, -0.06, px1, py1, 0.078, M_APRON)
    for lx0, ly0, lx1, ly1 in nwc.get("lawnBeds", []):
        mb_gr.box(lx0, ly0, 0.0, lx1, ly1, 0.18, M_CURB)
        mb_gr.box(lx0 + 0.35, ly0 + 0.35, 0.08, lx1 - 0.35, ly1 - 0.35, 0.20, M_MEADOW)

    for rp in gp.get("restPads", []):
        rcx, rcy, rr = rp["cx"], rp["cy"], rp["r"]
        rz = th.surface_z(rcx, rcy)
        mb_gr.frustum(rcx, rcy, rz - 0.10, rr + 0.35, rr + 0.35, 0.24, 24, M_CURB, smooth=False)
        mb_gr.frustum(rcx, rcy, rz + 0.02, rr, rr, 0.14, 24, M_APRON, smooth=False)
        nb = rp.get("benches", 4)
        for bi in range(nb):
            ang = 2.0 * math.pi * bi / nb + 0.35
            bx, by = rcx + math.cos(ang) * (rr - 1.35), rcy + math.sin(ang) * (rr - 1.35)
            # Stone garden bench oriented tangentially
            dx_b, dy_b = -math.sin(ang) * 0.95, math.cos(ang) * 0.95
            nx_b, ny_b = math.cos(ang) * 0.28, math.sin(ang) * 0.28
            bz = rz + 0.16
            mb_gr.quad((bx - dx_b - nx_b, by - dy_b - ny_b, bz + 0.44), (bx + dx_b - nx_b, by + dy_b - ny_b, bz + 0.44),
                       (bx + dx_b + nx_b, by + dy_b + ny_b, bz + 0.44), (bx - dx_b + nx_b, by - dy_b + ny_b, bz + 0.44), M_TRIM)
            mb_gr.box_c(bx - dx_b * 0.72, by - dy_b * 0.72, bz, 0.24, 0.24, 0.44, M_CURB)
            mb_gr.box_c(bx + dx_b * 0.72, by + dy_b * 0.72, bz, 0.24, 0.24, 0.44, M_CURB)

    # Raised granite tree-pit curb frames along major avenue/plaza trees
    for tx, ty, sc, kind in data.get("trees", []):
        if (48 <= tx <= 102 and -395 <= ty <= 48) or (414 <= tx <= 434 and -195 <= ty <= 345):
            tz = th.surface_z(tx, ty)
            hw_p = 0.85
            mb_gr.box(tx - hw_p, ty - hw_p, tz, tx + hw_p, ty - hw_p + 0.18, tz + 0.18, M_CURB)
            mb_gr.box(tx - hw_p, ty + hw_p - 0.18, tz, tx + hw_p, ty + hw_p, tz + 0.18, M_CURB)
            mb_gr.box(tx - hw_p, ty - hw_p, tz, tx - hw_p + 0.18, ty + hw_p, tz + 0.18, M_CURB)
            mb_gr.box(tx + hw_p - 0.18, ty - hw_p, tz, tx + hw_p, ty + hw_p, tz + 0.18, M_CURB)
    mb_gr.to_object("Ground_Aprons_And_Courtyards", mats, col, auto_uv_scale=0.16)

    # 4-tier vehicular wet asphalt roads + junction intersection pads + zebra crosswalks!
    bm_rd = bmesh.new()
    mb_road_det = MultiBM()
    tier_z_base = {
        "parking_aisle": 0.045,
        "campus_lane": 0.052,
        "arterial": 0.060,
        "campus_main": 0.068,
    }
    for r_idx, r in enumerate(data["roads"]):
        tier = r.get("tier", "campus_lane")
        pts = r["pts"]
        w = r["width"]
        hw = w * 0.5
        rz_j = (r_idx % 13) * 0.0009
        road_z = tier_z_base.get(tier, 0.052) + rz_j
        add_ribbon(bm_rd, pts, w, road_z, max_seg=14.0, mat_idx=None, max_z=2.6, skip_rect=gate_plaza)
        if tier in ("arterial", "campus_main", "campus_lane"):
            curb_w = 0.36 if tier in ("arterial", "campus_main") else 0.24
            curb_z = (0.15 if tier in ("arterial", "campus_main") else 0.115) + rz_j * 0.7
            sw_w = 2.2 if tier == "campus_main" else 0.0
            for i in range(len(pts) - 1):
                ax, ay = pts[i]
                bx, by = pts[i + 1]
                L = math.hypot(bx - ax, by - ay)
                if L < 1.2:
                    continue
                za, zb = th.surface_z(ax, ay), th.surface_z(bx, by)
                if za > 2.5 or zb > 2.5:
                    continue
                ux, uy = (bx - ax) / L, (by - ay) / L
                nx_v, ny_v = -uy, ux
                seg_j = (i % 3) * 0.0006
                for sgn in (-1.0, 1.0):
                    off = sgn * (hw + curb_w * 0.5)
                    p0 = (ax + nx_v * off, ay + ny_v * off)
                    p1 = (bx + nx_v * off, by + ny_v * off)
                    add_ribbon(mb_road_det, [p0, p1], curb_w, curb_z + seg_j, max_seg=16.0, mat_idx=M_CURB, max_z=2.6, skip_rect=gate_plaza)
                    if sw_w > 0.0:
                        sw_off = sgn * (hw + curb_w + sw_w * 0.5)
                        sp0 = (ax + nx_v * sw_off, ay + ny_v * sw_off)
                        sp1 = (bx + nx_v * sw_off, by + ny_v * sw_off)
                        add_ribbon(mb_road_det, [sp0, sp1], sw_w, 0.128 + rz_j * 0.6 + seg_j, max_seg=16.0, mat_idx=M_FOOT, max_z=2.6, skip_rect=gate_plaza)
                if tier in ("arterial", "campus_main") and L >= 6.0:
                    dash_len, gap_len = 3.2, 4.4
                    pos = 1.5
                    while pos + dash_len < L - 1.0:
                        d0x, d0y = ax + ux * pos, ay + uy * pos
                        d1x, d1y = ax + ux * (pos + dash_len), ay + uy * (pos + dash_len)
                        add_ribbon(mb_road_det, [(d0x, d0y), (d1x, d1y)], 0.22, road_z + 0.018, max_seg=10.0, mat_idx=M_MARK, max_z=2.6, skip_rect=gate_plaza)
                        pos += dash_len + gap_len

    # Intersections asphalt pads & white zebra crosswalk stripes!
    mb_ix = MultiBM()
    for ix in data.get("intersections", []):
        ix_x, ix_y, ix_r = ix["x"], ix["y"], ix.get("r", 8.5)
        if gate_plaza[0] <= ix_x <= gate_plaza[2] and gate_plaza[1] <= ix_y <= gate_plaza[3]:
            continue
        iz = th.surface_z(ix_x, ix_y) + 0.074
        if iz > 2.5:
            continue
        segs = 14
        ring = [bm_rd.verts.new((ix_x + ix_r * math.cos(2 * math.pi * k / segs), ix_y + ix_r * math.sin(2 * math.pi * k / segs), iz)) for k in range(segs)]
        bm_rd.faces.new(ring)
        if ix.get("crosswalk"):
            cz = iz + 0.016
            off = ix_r - 1.8
            for sx_off in range(-3, 4):
                mb_ix.box_c(ix_x + sx_off * 0.92, ix_y + off, cz, 0.44, 2.5, 0.012, M_MARK)
                mb_ix.box_c(ix_x + sx_off * 0.92, ix_y - off, cz, 0.44, 2.5, 0.012, M_MARK)
    mb_ix.to_object("Road_Intersections_And_Crosswalks", mats, col)

    # All recovered parking lots (w/ painted bay stripes + granite perimeter curbs!)
    for pk in data.get("parkingLots", []):
        x0, y0, x1, y1 = pk["rect"]
        bm_rd.faces.new([
            bm_rd.verts.new((x0, y0, 0.042)), bm_rd.verts.new((x1, y0, 0.042)),
            bm_rd.verts.new((x1, y1, 0.042)), bm_rd.verts.new((x0, y1, 0.042)),
        ])
        mb_road_det.box(x0, y0, 0.0, x1, y0 + 0.25, 0.14, M_CURB)
        mb_road_det.box(x0, y1 - 0.25, 0.0, x1, y1, 0.14, M_CURB)
        sx, sy = x1 - x0, y1 - y0
        if sy >= sx:
            cols = max(2, pk.get("bays", 2))
            cw = (sx - 4.0) / cols
            for ci in range(cols):
                bx0 = x0 + 2.0 + ci * cw
                bx1 = bx0 + cw * 0.42
                for sy_p in range(int(y0) + 4, int(y1) - 3, 4):
                    mb_road_det.quad((bx0, sy_p - 0.08, 0.064), (bx1, sy_p - 0.08, 0.064), (bx1, sy_p + 0.08, 0.064), (bx0, sy_p + 0.08, 0.064), M_MARK)
        else:
            rows = max(2, pk.get("bays", 2))
            rh = (sy - 4.0) / rows
            for ri in range(rows):
                by0 = y0 + 2.0 + ri * rh
                by1 = by0 + rh * 0.44
                for sx_p in range(int(x0) + 4, int(x1) - 3, 4):
                    mb_road_det.quad((sx_p - 0.08, by0, 0.064), (sx_p + 0.08, by0, 0.064), (sx_p + 0.08, by1, 0.064), (sx_p - 0.08, by1, 0.064), M_MARK)

    rd_uv = bm_rd.loops.layers.uv.new("UVMap")
    for f in bm_rd.faces:
        for l in f.loops:
            l[rd_uv].uv = (l.vert.co.x * 0.14, l.vert.co.y * 0.14)
    bmesh.ops.recalc_face_normals(bm_rd, faces=bm_rd.faces)
    rmesh = bpy.data.meshes.new("Campus_Wet_Roads")
    bm_rd.to_mesh(rmesh)
    bm_rd.free()
    rmesh.materials.append(mats["wet_asphalt"])
    link_obj(bpy.data.objects.new("Campus_Wet_Roads", rmesh), col)

    # Distinct sandstone brick pedestrian footways & Cultural Hill trails (world-space paver_brick PBR!)
    for fw_idx, fw in enumerate(data.get("footways", [])):
        pts = fw["pts"]
        w = fw.get("width", 3.0)
        z_off = (0.22 if fw.get("kind") == "hill_trail" else 0.094) + (fw_idx % 11) * 0.0018
        for si in range(len(pts) - 1):
            add_ribbon(mb_road_det, [pts[si], pts[si + 1]], w, z_off + (si % 3) * 0.0007, max_seg=5.0, mat_idx=M_FOOT, max_z=30.0)

    # Central Park circular stone hub pad capping converging garden trails cleanly
    hub_cx, hub_cy, hub_r, hub_z = -106.0, -88.0, 9.5, 0.122
    hub_ring = [(hub_cx + hub_r * math.cos(2.0 * math.pi * k / 28), hub_cy + hub_r * math.sin(2.0 * math.pi * k / 28), hub_z) for k in range(28)]
    mb_road_det._add_face([mb_road_det.bm.verts.new(p) for p in hub_ring], M_FOOT, smooth=False)
    curb_ring = [(hub_cx + (hub_r + 0.45) * math.cos(2.0 * math.pi * k / 28), hub_cy + (hub_r + 0.45) * math.sin(2.0 * math.pi * k / 28)) for k in range(28)]
    for k in range(28):
        p0, p1 = curb_ring[k], curb_ring[(k + 1) % 28]
        mb_road_det.quad((p0[0], p0[1], 0.0), (p1[0], p1[1], 0.0), (p1[0], p1[1], hub_z + 0.02), (p0[0], p0[1], hub_z + 0.02), M_CURB)

    # Low clipped boxwood hedge borders
    for hx0, hy0, hx1, hy1 in data.get("hedges", []):
        mb_road_det.box(hx0, hy0, 0.0, hx1, hy1, 1.15, M_HEDGE)

    # South Gate perimeter fence (white ashlar piers + low plinth wall + wrought-iron pickets, photo-6.jpg!)
    for fpts in data.get("perimeterFences", []):
        for fi in range(len(fpts) - 1):
            ax, ay = fpts[fi]
            bx, by = fpts[fi + 1]
            dx, dy = bx - ax, by - ay
            L = math.hypot(dx, dy)
            if L < 2.0:
                continue
            ux, uy = dx / L, dy / L
            nx_v, ny_v = -uy, ux
            # Low stone plinth wall (0.55m tall)
            for sgn_off in (-0.14, 0.14):
                mb_road_det.quad((ax + nx_v * sgn_off, ay + ny_v * sgn_off, 0.0), (bx + nx_v * sgn_off, by + ny_v * sgn_off, 0.0),
                                 (bx + nx_v * sgn_off, by + ny_v * sgn_off, 0.56), (ax + nx_v * sgn_off, ay + ny_v * sgn_off, 0.56), M_TRIM)
            mb_road_det.quad((ax - nx_v * 0.14, ay - ny_v * 0.14, 0.56), (bx - nx_v * 0.14, by - ny_v * 0.14, 0.56),
                             (bx + nx_v * 0.14, by + ny_v * 0.14, 0.56), (ax + nx_v * 0.14, ay + ny_v * 0.14, 0.56), M_TRIM)
            # Top & mid dark iron rails
            for rz in (1.05, 2.02):
                mb_road_det.quad((ax - nx_v * 0.04, ay - ny_v * 0.04, rz), (bx - nx_v * 0.04, by - ny_v * 0.04, rz),
                                 (bx - nx_v * 0.04, by - ny_v * 0.04, rz + 0.06), (ax - nx_v * 0.04, ay - ny_v * 0.04, rz + 0.06), M_BRONZE)
            pos = 0.0
            while pos <= L + 0.05:
                px, py = ax + ux * min(pos, L), ay + uy * min(pos, L)
                mb_road_det.box_c(px, py, 0.0, 0.56, 0.56, 2.38, M_TRIM)
                mb_road_det.box_c(px, py, 2.38, 0.68, 0.68, 0.14, M_TRIM)
                # Picket bars between piers
                if pos + 4.5 <= L + 0.5:
                    for pk_i in range(1, 7):
                        ppos = pos + pk_i * (4.5 / 7.0)
                        if ppos < L - 0.35:
                            mb_road_det.box_c(ax + ux * ppos, ay + uy * ppos, 0.56, 0.05, 0.05, 1.54, M_BRONZE)
                pos += 4.5

    mb_road_det.to_object("Campus_Curbs_Footways_Hedges", mats, col, auto_uv_scale=0.32)

    # Cultural Hill 3D stone retaining arcs, mountain staircases & octagonal summit viewing pavilion!
    ch = data.get("culturalHill", {})
    mb_ch = MultiBM()
    for arc in ch.get("retainingArcs", []):
        for i in range(len(arc) - 1):
            ax, ay = arc[i]
            bx, by = arc[i + 1]
            dx, dy = bx - ax, by - ay
            L = math.hypot(dx, dy)
            if L < 0.8:
                continue
            nx_v, ny_v = -dy / L * 0.32, dx / L * 0.32
            za, zb = th.surface_z(ax, ay), th.surface_z(bx, by)
            mb_ch.quad((ax + nx_v, ay + ny_v, za - 1.2), (bx + nx_v, by + ny_v, zb - 1.2),
                       (bx + nx_v, by + ny_v, zb + 1.15), (ax + nx_v, ay + ny_v, za + 1.15), M_QUAY)
            mb_ch.quad((ax - nx_v, ay - ny_v, za - 1.2), (ax + nx_v, ay + ny_v, za - 1.2),
                       (ax + nx_v, ay + ny_v, za + 1.15), (ax - nx_v, ay - ny_v, za + 1.15), M_CURB)
            mb_ch.quad((ax - nx_v, ay - ny_v, za + 1.15), (bx - nx_v, by - ny_v, zb + 1.15),
                       (bx + nx_v, by + ny_v, zb + 1.15), (ax + nx_v, ay + ny_v, za + 1.15), M_TRIM)

    for st_pts in ch.get("stairs", []):
        for i in range(len(st_pts) - 1):
            ax, ay = st_pts[i]
            bx, by = st_pts[i + 1]
            L = math.hypot(bx - ax, by - ay)
            if L < 1.0:
                continue
            n_st = max(4, int(L / 1.15))
            nx_v, ny_v = -(by - ay) / L, (bx - ax) / L
            for si in range(n_st):
                t0, t1 = si / n_st, (si + 1) / n_st
                sx, sy = ax + (bx - ax) * (t0 + t1) * 0.5, ay + (by - ay) * (t0 + t1) * 0.5
                sz = th.surface_z(sx, sy)
                mb_ch.box_c(sx, sy, sz - 0.65, 3.2, 1.35, 0.90, M_APRON)
                # Cheek wall curbs
                for sgn in (-1.68, 1.68):
                    mb_ch.box_c(sx + nx_v * sgn, sy + ny_v * sgn, sz - 0.45, 0.34, 0.34, 1.05, M_TRIM)

    sum_p = ch.get("summitPlatform")
    if sum_p:
        scx, scy, sr = sum_p["cx"], sum_p["cy"], sum_p["r"]
        sz = th.surface_z(scx, scy)
        mb_ch.frustum(scx, scy, sz - 2.6, sr + 0.5, sr + 0.2, 3.0, 20, M_QUAY, smooth=False)
        mb_ch.frustum(scx, scy, sz + 0.30, sr, sr, 0.25, 20, M_APRON, smooth=False)
        # Octagonal classical summit viewing pavilion (`山顶观景亭`)
        pz = sz + 0.55
        mb_ch.frustum(scx, scy, pz, 4.9, 4.9, 0.45, 8, M_TRIM, smooth=False)
        for k in range(8):
            ang = 2.0 * math.pi * k / 8.0 + math.pi / 8.0
            cx_k, cy_k = scx + math.cos(ang) * 4.2, scy + math.sin(ang) * 4.2
            mb_ch.frustum(cx_k, cy_k, pz + 0.45, 0.28, 0.24, 4.1, 10, M_TERRA, smooth=True)
            mb_ch.box_c(cx_k, cy_k, pz + 4.45, 0.72, 0.72, 0.35, M_TRIM)
        mb_ch.frustum(scx, scy, pz + 4.55, 4.5, 4.5, 0.55, 8, M_TRIM, smooth=False)
        mb_ch.frustum(scx, scy, pz + 5.05, 6.2, 1.6, 2.8, 8, M_SLATE, smooth=False)
        mb_ch.frustum(scx, scy, pz + 7.80, 1.6, 0.12, 1.85, 8, M_SLATE, smooth=False)
        mb_ch.frustum(scx, scy, pz + 9.55, 0.22, 0.04, 0.95, 8, M_BRONZE, smooth=True)
    mb_ch.to_object("Cultural_Hill_Terraces_And_Summit", mats, col, auto_uv_scale=0.18)

    # Elevated Highway Viaducts & River-Crossing Bridges (东四环, 京港澳高速, 明理路, 河道跨桥!)
    mb_vd = MultiBM()
    for vd in data.get("viaducts", []):
        pts = vd["pts"]
        w = float(vd.get("width", 13.0))
        hw = w * 0.5
        dz = float(vd.get("deck_z", 7.5))
        pier_sp = float(vd.get("pier_spacing", 32.0))
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            dx, dy = bx - ax, by - ay
            L = math.hypot(dx, dy)
            if L < 2.0:
                continue
            ux, uy = dx / L, dy / L
            nx_v, ny_v = -uy, ux
            # Concrete box-girder underside & sides
            pl_t, pr_t = (ax + nx_v * hw, ay + ny_v * hw, dz), (ax - nx_v * hw, ay - ny_v * hw, dz)
            ql_t, qr_t = (bx + nx_v * hw, by + ny_v * hw, dz), (bx - nx_v * hw, by - ny_v * hw, dz)
            pl_b, pr_b = (ax + nx_v * (hw - 0.8), ay + ny_v * (hw - 0.8), dz - 1.15), (ax - nx_v * (hw - 0.8), ay - ny_v * (hw - 0.8), dz - 1.15)
            ql_b, qr_b = (bx + nx_v * (hw - 0.8), by + ny_v * (hw - 0.8), dz - 1.15), (bx - nx_v * (hw - 0.8), by - ny_v * (hw - 0.8), dz - 1.15)
            mb_vd.quad(pl_t, pr_t, qr_t, ql_t, M_VIADUCT)
            mb_vd.quad(pl_b, ql_b, qr_b, pr_b, M_VIADUCT)
            mb_vd.quad(pl_b, pl_t, ql_t, ql_b, M_VIADUCT)
            mb_vd.quad(pr_t, pr_b, qr_b, qr_t, M_VIADUCT)
            # Asphalt roadway top surface & dashed center stripes
            mb_vd.quad((ax + nx_v * (hw - 0.85), ay + ny_v * (hw - 0.85), dz + 0.05),
                       (ax - nx_v * (hw - 0.85), ay - ny_v * (hw - 0.85), dz + 0.05),
                       (bx - nx_v * (hw - 0.85), by - ny_v * (hw - 0.85), dz + 0.05),
                       (bx + nx_v * (hw - 0.85), by + ny_v * (hw - 0.85), dz + 0.05), M_SLATE)
            pos = 2.0
            while pos + 3.5 < L - 1.5:
                p0x, p0y = ax + ux * pos, ay + uy * pos
                p1x, p1y = ax + ux * (pos + 3.5), ay + uy * (pos + 3.5)
                mb_vd.quad((p0x + nx_v * 0.14, p0y + ny_v * 0.14, dz + 0.08),
                           (p0x - nx_v * 0.14, p0y - ny_v * 0.14, dz + 0.08),
                           (p1x - nx_v * 0.14, p1y - ny_v * 0.14, dz + 0.08),
                           (p1x + nx_v * 0.14, p1y + ny_v * 0.14, dz + 0.08), M_MARK)
                pos += 8.0
            # Left & right concrete crash barriers
            for sgn in (-1.0, 1.0):
                o_in = sgn * (hw - 0.65)
                o_out = sgn * (hw - 0.05)
                mb_vd.quad((ax + nx_v * o_out, ay + ny_v * o_out, dz), (bx + nx_v * o_out, by + ny_v * o_out, dz),
                           (bx + nx_v * o_out, by + ny_v * o_out, dz + 1.05), (ax + nx_v * o_out, ay + ny_v * o_out, dz + 1.05), M_TRIM)
                mb_vd.quad((ax + nx_v * o_in, ay + ny_v * o_in, dz), (bx + nx_v * o_in, by + ny_v * o_in, dz),
                           (bx + nx_v * o_in, by + ny_v * o_in, dz + 1.05), (ax + nx_v * o_in, ay + ny_v * o_in, dz + 1.05), M_TRIM)
                mb_vd.quad((ax + nx_v * o_in, ay + ny_v * o_in, dz + 1.05), (bx + nx_v * o_in, by + ny_v * o_in, dz + 1.05),
                           (bx + nx_v * o_out, by + ny_v * o_out, dz + 1.05), (ax + nx_v * o_out, ay + ny_v * o_out, dz + 1.05), M_TRIM)
            # Twin cylindrical concrete piers + crosshead cap beams every pier_sp meters
            n_piers = max(1, int(L / pier_sp))
            for pk in range(n_piers + 1):
                t = pk / n_piers
                px, py = ax + dx * t, ay + dy * t
                pz_bot = min(-3.2, th.z(px, py, include_basins=True) - 1.0)
                pier_h = max(1.0, (dz - 1.75) - pz_bot)
                for sgn in (-1.0, 1.0):
                    po = sgn * (hw * 0.56)
                    mb_vd.frustum(px + nx_v * po, py + ny_v * po, pz_bot, 0.85, 0.82, pier_h, 10, M_VIADUCT, smooth=True)
                mb_vd.box_c(px, py, dz - 2.05, 1.8 if abs(ux) > abs(uy) else w - 1.8, w - 1.8 if abs(ux) > abs(uy) else 1.8, 0.95, M_VIADUCT)
    mb_vd.to_object("Viaducts_And_Bridges", mats, col, auto_uv_scale=0.14)

    # Sports: true rounded-end 400m stadium oval + grandstand + detailed east courts!
    def add_rect(name, r, z, mat):
        bm_s = bmesh.new()
        bm_s.faces.new([
            bm_s.verts.new((r[0], r[1], z)), bm_s.verts.new((r[2], r[1], z)),
            bm_s.verts.new((r[2], r[3], z)), bm_s.verts.new((r[0], r[3], z)),
        ])
        bmesh.ops.recalc_face_normals(bm_s, faces=bm_s.faces)
        sm = bpy.data.meshes.new(name)
        bm_s.to_mesh(sm)
        bm_s.free()
        sm.materials.append(mat)
        link_obj(bpy.data.objects.new(name, sm), col)

    def capsule_pts(cx, cy, straight, rad, seg_half=20):
        hs = straight * 0.5
        pts = []
        for k in range(seg_half + 1):
            a = math.pi * k / seg_half  # 0 -> pi (north semicircle)
            pts.append((cx + rad * math.cos(a), cy + hs + rad * math.sin(a)))
        for k in range(seg_half + 1):
            a = math.pi + math.pi * k / seg_half  # pi -> 2pi (south semicircle)
            pts.append((cx + rad * math.cos(a), cy - hs + rad * math.sin(a)))
        return pts

    def add_poly_obj(name, poly, z, mat):
        bm_s = bmesh.new()
        f = bm_s.faces.new([bm_s.verts.new((p[0], p[1], z)) for p in poly])
        bmesh.ops.triangulate(bm_s, faces=[f])
        bmesh.ops.recalc_face_normals(bm_s, faces=bm_s.faces)
        sm = bpy.data.meshes.new(name)
        bm_s.to_mesh(sm)
        bm_s.free()
        sm.materials.append(mat)
        link_obj(bpy.data.objects.new(name, sm), col)

    def add_closed_line(mb_t, poly, width, z, mat_idx):
        for i in range(len(poly)):
            ax, ay = poly[i]
            bx, by = poly[(i + 1) % len(poly)]
            L = math.hypot(bx - ax, by - ay)
            if L < 0.2:
                continue
            nx_v, ny_v = -(by - ay) / L * (width * 0.5), (bx - ax) / L * (width * 0.5)
            mb_t.quad((ax - nx_v, ay - ny_v, z), (ax + nx_v, ay + ny_v, z), (bx + nx_v, by + ny_v, z), (bx - nx_v, by - ny_v, z), mat_idx)

    def add_rect_lines(mb_t, r, width, z, mat_idx):
        x0, y0, x1, y1 = r
        add_closed_line(mb_t, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], width, z, mat_idx)

    def add_fence_perimeter(mb_t, r, height=3.2):
        x0, y0, x1, y1 = r
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        for i in range(4):
            ax, ay = corners[i]
            bx, by = corners[(i + 1) % 4]
            L = math.hypot(bx - ax, by - ay)
            n_posts = max(2, int(L / 8.0))
            for k in range(n_posts + 1):
                px = ax + (bx - ax) * (k / n_posts)
                py = ay + (by - ay) * (k / n_posts)
                mb_t.box_c(px, py, 0.0, 0.14, 0.14, height, M_FENCE)
            # Top & mid slim rails
            for rz in (height * 0.5, height - 0.08):
                nx_v, ny_v = -(by - ay) / L * 0.05, (bx - ax) / L * 0.05
                mb_t.quad((ax - nx_v, ay - ny_v, rz), (bx - nx_v, by - ny_v, rz), (bx - nx_v, by - ny_v, rz + 0.08), (ax - nx_v, ay - ny_v, rz + 0.08), M_FENCE)

    mb_sp = MultiBM()
    tr = data["sports"]["track"]
    st_len = tr.get("straight", 84.0)
    tr_rad = tr.get("radius", 47.0)
    outer_oval = capsule_pts(tr["cx"], tr["cy"], st_len, tr_rad, 20)
    inner_oval = capsule_pts(tr["cx"], tr["cy"], st_len, tr_rad - 11.2, 20)
    add_poly_obj("Track_Red", outer_oval, 0.08, mats["track_red"])
    add_poly_obj("Track_Turf", inner_oval, 0.11, mats["turf"])
    # White running lane ovals + soccer pitch markings
    for lr in (tr_rad - 1.2, tr_rad - 5.2, tr_rad - 9.2, tr_rad - 11.2):
        add_closed_line(mb_sp, capsule_pts(tr["cx"], tr["cy"], st_len, lr, 18), 0.16, 0.118, M_MARK)
    sx0, sy0, sx1, sy1 = tr["cx"] - 31.0, tr["cy"] - 48.0, tr["cx"] + 31.0, tr["cy"] + 48.0
    add_rect_lines(mb_sp, [sx0, sy0, sx1, sy1], 0.18, 0.125, M_MARK)
    add_closed_line(mb_sp, [(sx0, tr["cy"]), (sx1, tr["cy"])], 0.18, 0.125, M_MARK)
    add_closed_line(mb_sp, [(tr["cx"] + 9.0 * math.cos(2 * math.pi * k / 20), tr["cy"] + 9.0 * math.sin(2 * math.pi * k / 20)) for k in range(20)], 0.18, 0.125, M_MARK)
    # West concrete grandstand with stepped seating tiers + white structural canopy!
    gs = tr.get("grandstand")
    if gs:
        gx0, gy0, gx1, gy1 = gs
        tiers = 6
        for ti in range(tiers):
            tx0 = gx0 + (gx1 - gx0) * (tiers - 1 - ti) / tiers
            tx1 = gx1
            tz = (ti + 1) * 1.15
            mb_sp.box(tx0, gy0, 0.0, tx1, gy1, tz, M_CURB if ti % 2 == 0 else M_STONE)
        # Canopy roof & slim steel columns
        mb_sp.box(gx0 - 0.8, gy0 - 1.0, 9.8, gx1 + 1.8, gy1 + 1.0, 10.6, M_TRIM)
        mb_sp.box(gx0 - 0.5, gy0 - 0.6, 10.6, gx1 + 1.2, gy1 + 0.6, 11.1, M_SLATE)
        for cy_p in (gy0 + 3.0, gy0 + 34.0, gy0 + 68.0, gy1 - 3.0):
            mb_sp.box_c(gx0 + 1.0, cy_p, 0.0, 0.7, 0.7, 9.8, M_BRONZE)

    # East sports courts: red surrounds, 8 teal tennis courts + nets, mini-soccer + goals, 4 blue basketball + hoops
    for c in data["sports"].get("east_courts", []):
        cid = c["id"]
        if cid == "tennis_bank":
            mb_sp.box(c["rect"][0], c["rect"][1], 0.02, c["rect"][2], c["rect"][3], 0.085, M_COURT_R)
            add_fence_perimeter(mb_sp, c["rect"], 3.4)
            for sc in c.get("subcourts", []):
                add_rect(f"Tennis_{sc[0]}_{sc[1]}", sc, 0.105, mats["court_teal"])
                add_rect_lines(mb_sp, sc, 0.14, 0.122, M_MARK)
                mcx, mcy = (sc[0] + sc[2]) * 0.5, (sc[1] + sc[3]) * 0.5
                # Center net + posts
                mb_sp.box(sc[0] + 0.6, mcy - 0.06, 0.11, sc[2] - 0.6, mcy + 0.06, 1.02, M_MARK)
                mb_sp.box_c(sc[0] + 0.6, mcy, 0.1, 0.14, 0.14, 1.12, M_FENCE)
                mb_sp.box_c(sc[2] - 0.6, mcy, 0.1, 0.14, 0.14, 1.12, M_FENCE)
        elif cid == "mini_soccer":
            add_rect("Court_MiniSoccer", c["rect"], 0.095, mats["turf"])
            add_fence_perimeter(mb_sp, c["rect"], 3.2)
            r = c["rect"]
            add_rect_lines(mb_sp, [r[0] + 3.0, r[1] + 4.0, r[2] - 3.0, r[3] - 4.0], 0.16, 0.12, M_MARK)
            mcy = (r[1] + r[3]) * 0.5
            mcx = (r[0] + r[2]) * 0.5
            add_closed_line(mb_sp, [(r[0] + 3.0, mcy), (r[2] - 3.0, mcy)], 0.16, 0.12, M_MARK)
            # 2 Soccer goals
            for gy_p in (r[1] + 4.0, r[3] - 4.0):
                mb_sp.box_c(mcx - 3.6, gy_p, 0.1, 0.16, 0.16, 2.4, M_MARK)
                mb_sp.box_c(mcx + 3.6, gy_p, 0.1, 0.16, 0.16, 2.4, M_MARK)
                mb_sp.box(mcx - 3.6, gy_p - 0.08, 2.34, mcx + 3.6, gy_p + 0.08, 2.5, M_MARK)
        elif cid == "basketball_bank":
            mb_sp.box(c["rect"][0], c["rect"][1], 0.02, c["rect"][2], c["rect"][3], 0.085, M_COURT_R)
            add_fence_perimeter(mb_sp, c["rect"], 3.0)
            for sc in c.get("subcourts", []):
                add_rect(f"Basket_{sc[0]}_{sc[1]}", sc, 0.105, mats["court_blue"])
                add_rect_lines(mb_sp, sc, 0.14, 0.122, M_MARK)
                mcy = (sc[1] + sc[3]) * 0.5
                add_closed_line(mb_sp, [((sc[0] + sc[2]) * 0.5, sc[1]), ((sc[0] + sc[2]) * 0.5, sc[3])], 0.14, 0.122, M_MARK)
                # 2 Basketball hoop poles + white backboards
                for hx, sgn in ((sc[0] + 0.5, 1.0), (sc[2] - 0.5, -1.0)):
                    mb_sp.box_c(hx, mcy, 0.1, 0.18, 0.18, 3.2, M_BRONZE)
                    mb_sp.box_c(hx + sgn * 0.65, mcy, 2.85, 0.12, 1.75, 1.05, M_TRIM)

    mb_sp.to_object("Campus_Sports_Details", mats, col)


# ---------------------------------------------------------------------------
# Organic multi-cluster instanced foliage (18-22 irregular sub-clusters!)
# ---------------------------------------------------------------------------
def build_tree_meshes(mats):
    """5 shared botanical meshes w/ tapered forked trunks & curved crossed alpha-cutout leaf-twig cards."""
    def add_curved_card(bm, uv_layer, mat_xform, w, h, bend, mat_idx=1):
        hw = w * 0.5
        hh = h * 0.5
        pts = [
            Vector((-hw, 0.0, -hh)), Vector((hw, 0.0, -hh)),
            Vector((-hw, bend, 0.0)), Vector((hw, bend, 0.0)),
            Vector((-hw, -bend * 0.45, hh)), Vector((hw, -bend * 0.45, hh)),
        ]
        vs = [bm.verts.new(mat_xform @ p) for p in pts]
        for idxs, uvs in (
            ((0, 1, 3, 2), ((0.0, 0.0), (1.0, 0.0), (1.0, 0.5), (0.0, 0.5))),
            ((2, 3, 5, 4), ((0.0, 0.5), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0))),
        ):
            try:
                f = bm.faces.new([vs[i] for i in idxs])
                f.material_index = mat_idx
                f.smooth = True
                for l, uv in zip(f.loops, uvs):
                    l[uv_layer].uv = uv
            except ValueError:
                pass

    def make_tree(name, leaf_mat, base_r, canopy_z, crown_h, droop, trunk_h, r_base, r_top, n_cards, seed, style="broad"):
        rng = random.Random(seed)
        bm = bmesh.new()
        uv_layer = bm.loops.layers.uv.new("UVMap")

        # Tapered bark trunk + 4 primary forked boughs (slot 0 = bark)
        if style != "shrub":
            bmesh.ops.create_cone(
                bm, cap_ends=False, segments=7, radius1=r_base, radius2=r_top, depth=trunk_h,
                matrix=Matrix.Translation((0.0, 0.0, trunk_h * 0.5)),
            )
            for bi in range(4):
                ba = bi * (0.5 * math.pi) + rng.uniform(-0.32, 0.32)
                m_b = (Matrix.Translation((0, 0, trunk_h * 0.62))
                       @ Matrix.Rotation(ba, 4, "Z")
                       @ Matrix.Rotation(0.62 if style != "pine" else 0.95, 4, "X")
                       @ Matrix.Translation((0, 0, 1.3)))
                bmesh.ops.create_cone(bm, cap_ends=False, segments=5, radius1=r_top * 0.65, radius2=r_top * 0.22, depth=2.6, matrix=m_b)
        else:
            for bi in range(3):
                ba = bi * (2.0 * math.pi / 3.0) + rng.uniform(-0.3, 0.3)
                m_b = Matrix.Translation((0, 0, 0.45)) @ Matrix.Rotation(ba, 4, "Z") @ Matrix.Rotation(0.55, 4, "X") @ Matrix.Translation((0, 0, 0.55))
                bmesh.ops.create_cone(bm, cap_ends=False, segments=5, radius1=0.14, radius2=0.05, depth=1.1, matrix=m_b)

        for f in bm.faces:
            f.material_index = 0
            f.smooth = True
            for l in f.loops:
                l[uv_layer].uv = (0.0, 0.0)

        # Curved crossed leaf-twig cards mapped cleanly 0..1 to RGBA leaf atlases (slot 1 = leaf_mat)
        if style == "pine":
            tiers = 6
            idx = 0
            for ti in range(tiers):
                frac = ti / (tiers - 1)
                zz = canopy_z + frac * crown_h
                ring_r = base_r * (1.0 - frac * 0.78)
                n_ring = max(4, int(round((n_cards / tiers) * (1.3 - frac * 0.7))))
                for ri in range(n_ring):
                    ang = 2.0 * math.pi * ri / n_ring + ti * 0.85 + rng.uniform(-0.18, 0.18)
                    ox = math.cos(ang) * ring_r * 0.48
                    oy = math.sin(ang) * ring_r * 0.48
                    cw = max(1.6, ring_r * rng.uniform(1.05, 1.45))
                    ch = cw * rng.uniform(0.85, 1.15)
                    xf = (Matrix.Translation((ox, oy, zz))
                          @ Euler((rng.uniform(0.52, 0.96), rng.uniform(-0.25, 0.25), ang + math.pi * 0.5), "XYZ").to_matrix().to_4x4())
                    add_curved_card(bm, uv_layer, xf, cw, ch, 0.28, 1)
                    idx += 1
        else:
            for ci in range(n_cards):
                u = (ci + 0.5) / n_cards
                ang = ci * 2.399963 + rng.uniform(-0.25, 0.25)  # golden angle
                r_frac = math.sqrt(u) * rng.uniform(0.65, 1.05) if style != "shrub" else math.sqrt(u) * 0.92
                elev = rng.uniform(-0.32, 0.88)
                ox = math.cos(ang) * base_r * r_frac * 0.78
                oy = math.sin(ang) * base_r * r_frac * 0.78
                oz = canopy_z + crown_h * (0.30 + elev * 0.54) - (r_frac * droop * 0.65)
                if style == "shrub":
                    cw = rng.uniform(1.6, 2.3)
                    ch = cw * rng.uniform(0.85, 1.12)
                elif style == "willow":
                    cw = rng.uniform(2.5, 3.6)
                    ch = cw * rng.uniform(1.08, 1.38)
                else:
                    cw = rng.uniform(2.7, 3.9)
                    ch = cw * rng.uniform(0.92, 1.18)
                pitch = rng.uniform(-0.65, 0.65) if style != "willow" else rng.uniform(-0.32, 0.32)
                roll = rng.uniform(-0.55, 0.55)
                yaw = ang + rng.uniform(-1.0, 1.0)
                xf = Matrix.Translation((ox, oy, oz)) @ Euler((pitch, roll, yaw), "XYZ").to_matrix().to_4x4()
                add_curved_card(bm, uv_layer, xf, cw, ch, 0.34 if style != "shrub" else 0.22, 1)

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mats["bark"])
        mesh.materials.append(leaf_mat)
        return mesh

    plane_a = make_tree("Tree_PlaneA", mats["foliage_plane"], 3.9, 6.2, 4.4, 0.5, 5.8, 0.42, 0.20, 56, 101, style="broad")
    plane_b = make_tree("Tree_PlaneB", mats["foliage_olive"], 3.6, 5.9, 4.2, 0.45, 5.4, 0.38, 0.18, 52, 202, style="broad")
    willow = make_tree("Tree_Willow", mats["foliage_willow"], 3.9, 5.6, 4.1, 2.3, 4.6, 0.38, 0.18, 56, 303, style="willow")
    pine = make_tree("Tree_Pine", mats["foliage_pine"], 2.9, 3.6, 7.2, 0.0, 5.2, 0.30, 0.14, 52, 404, style="pine")
    autumn = make_tree("Tree_AutumnShrub", mats["foliage_autumn"], 2.1, 1.5, 2.1, 0.15, 1.2, 0.16, 0.08, 32, 505, style="shrub")
    return {0: plane_a, 1: willow, 2: pine, 3: plane_b, 4: autumn}


def build_rain_streaks_mesh(mats, col):
    """Subtle angled camera-space falling rain streaks curtain (rendered only when rain > 0.35, excluded from GLB)."""
    bm = bmesh.new()
    rng = random.Random(777)
    for _ in range(160):
        x = rng.uniform(-11.5, 11.5)
        y = rng.uniform(-6.8, 6.8)
        z = -rng.uniform(5.5, 17.5)
        ln = rng.uniform(0.42, 0.92)
        w = 0.0032
        tilt = 0.075
        v0 = bm.verts.new((x - w, y, z))
        v1 = bm.verts.new((x + w, y, z))
        v2 = bm.verts.new((x + w + tilt, y + ln, z))
        v3 = bm.verts.new((x - w + tilt, y + ln, z))
        bm.faces.new((v0, v1, v2, v3))
    mesh = bpy.data.meshes.new("Rain_Streaks")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mats["rain_streaks"])
    obj = bpy.data.objects.new("Rain_Streaks", mesh)
    obj.visible_shadow = False
    obj.hide_render = True
    link_obj(obj, col)
    return obj


def build_foliage_and_lamps(data, mats, th, col_fol, col_lgt):
    meshes = build_tree_meshes(mats)
    rng = random.Random(2026)
    for idx, (tx, ty, sc, kind) in enumerate(data["trees"]):
        tz = th.surface_z(tx, ty) - 0.15
        obj = bpy.data.objects.new(f"Tree_{idx}", meshes.get(kind, meshes[0]))
        obj.location = (tx, ty, tz)
        obj.rotation_euler = Euler((0.0, 0.0, rng.uniform(0.0, 2.0 * math.pi)), "XYZ")
        obj.scale = (sc, sc, sc * rng.uniform(0.92, 1.10))
        link_obj(obj, col_fol)

    # Ornate fluted cast-iron twin-arm streetlamp (matching photo-1, photo-3, photo-6!)
    pm = bpy.data.meshes.new("LampPole")
    bm = bmesh.new()
    # Octagonal stepped pedestal base
    bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.36, radius2=0.32, depth=0.35, matrix=Matrix.Translation((0, 0, 0.175)))
    bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.25, radius2=0.21, depth=1.05, matrix=Matrix.Translation((0, 0, 0.875)))
    bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=0.26, radius2=0.17, depth=0.32, matrix=Matrix.Translation((0, 0, 1.56)))
    # Tapered fluted shaft + decorative collar rings + spire finial
    bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=0.14, radius2=0.075, depth=4.6, matrix=Matrix.Translation((0, 0, 4.0)))
    bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=0.15, radius2=0.11, depth=0.22, matrix=Matrix.Translation((0, 0, 5.45)))
    bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.08, radius2=0.02, depth=0.55, matrix=Matrix.Translation((0, 0, 6.55)))
    # Twin curved scrolling bracket arms holding lantern globes
    for sgn in (-1.0, 1.0):
        for seg in range(5):
            t0, t1 = seg / 5.0, (seg + 1) / 5.0
            x0, z0 = sgn * (0.06 + t0 * 0.72), 5.65 + math.sin(t0 * math.pi) * 0.48
            x1, z1 = sgn * (0.06 + t1 * 0.72), 5.65 + math.sin(t1 * math.pi) * 0.48
            mx, mz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
            ang = math.atan2(z1 - z0, x1 - x0)
            m_arm = Matrix.Translation((mx, 0.0, mz)) @ Matrix.Rotation(math.pi * 0.5 - ang, 4, "Y")
            bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=0.036, radius2=0.030, depth=math.hypot(x1 - x0, z1 - z0) + 0.04, matrix=m_arm)
        bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.22, radius2=0.04, depth=0.24, matrix=Matrix.Translation((sgn * 0.78, 0.0, 6.18)))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(pm); bm.free(); pm.materials.append(mats["lamp_metal"])

    gm = bpy.data.meshes.new("LampGlobe")
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.14, radius2=0.24, depth=0.42)
    bm.to_mesh(gm); bm.free(); gm.materials.append(mats["lamp_globe"])

    lights = []
    for idx, (lx, ly, kind) in enumerate(data["lamps"]):
        lz = th.surface_z(lx, ly)
        if kind == 0:
            po = bpy.data.objects.new(f"Lamp_{idx}", pm)
            po.location = (lx, ly, lz)
            link_obj(po, col_lgt)
            for ox in (-0.78, 0.78):
                go = bpy.data.objects.new(f"Globe_{idx}_{ox}", gm)
                go.location = (lx + ox, ly, lz + 5.88)
                link_obj(go, col_lgt)
            if idx % 2 == 0 or (85 <= lx <= 160 and -160 <= ly <= 130):
                ld = bpy.data.lights.new(f"PtLamp_{idx}", type="POINT")
                ld.color = (1.0, 0.76, 0.40)
                ld.shadow_soft_size = 0.65
                ld.energy = 0.0
                lo = bpy.data.objects.new(f"PtLamp_{idx}", ld)
                lo.location = (lx, ly, lz + 5.85)
                link_obj(lo, col_lgt)
                lights.append((ld, 1900.0))
        elif kind == 1:
            go = bpy.data.objects.new(f"Bollard_{idx}", gm)
            go.location = (lx, ly, lz + 1.35)
            go.scale = (0.55, 0.55, 0.75)
            link_obj(go, col_lgt)

    for up in data["uplights"]:
        ld = bpy.data.lights.new(f"Up_{up['name']}", type="POINT")
        ld.color = (1.0, 0.78, 0.44)
        ld.shadow_soft_size = 4.0
        ld.energy = 0.0
        lo = bpy.data.objects.new(f"Up_{up['name']}", ld)
        lo.location = (up["x"], up["y"], up["z"] + 12.0)
        link_obj(lo, col_lgt)
        lights.append((ld, 24000.0))
    return lights


# ---------------------------------------------------------------------------
# Materials (Blender 4.2 safe, dynamic handles for showcase mode!)
# ---------------------------------------------------------------------------
def build_materials(sat_path, pbr_dir=""):
    mats = {}
    dyn = {}
    img_cache = {}

    def load_pbr(fname, colorspace="sRGB"):
        if not pbr_dir or not fname:
            return None
        path = os.path.join(pbr_dir, fname)
        if not os.path.exists(path):
            return None
        if (path, colorspace) in img_cache:
            return img_cache[(path, colorspace)]
        img = bpy.data.images.load(path, check_existing=True)
        try:
            img.colorspace_settings.name = colorspace
        except Exception:
            pass
        img_cache[(path, colorspace)] = img
        return img

    def new_mat(name):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return m, nt, bsdf, out

    def add_tex(nt, fname, colorspace="sRGB", ext="REPEAT"):
        img = load_pbr(fname, colorspace)
        if img is None:
            return None
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        tex.extension = ext
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nt.links.new(tc.outputs["UV"], tex.inputs["Vector"])
        return tex

    def make_pbr_mat(name, prefix, fallback_col, base_rough=0.55, bump_str=0.14, bump_dist=0.04, metallic=0.0, coat_rough=0.12):
        m, nt, b, _ = new_mat(name)
        t_alb = add_tex(nt, f"{prefix}_albedo.png", "sRGB")
        if t_alb:
            nt.links.new(t_alb.outputs["Color"], b.inputs["Base Color"])
        else:
            set_bsdf(b, "Base Color", (*fallback_col, 1.0))
        t_rgh = add_tex(nt, f"{prefix}_rough.png", "Non-Color")
        r_mul = None
        if t_rgh:
            r_mul = nt.nodes.new("ShaderNodeMath")
            r_mul.operation = "MULTIPLY"
            r_mul.use_clamp = True
            r_mul.inputs[1].default_value = 1.0
            nt.links.new(t_rgh.outputs["Color"], r_mul.inputs[0])
            nt.links.new(r_mul.outputs["Value"], b.inputs["Roughness"])
        else:
            set_bsdf(b, "Roughness", base_rough)
        t_bmp = add_tex(nt, f"{prefix}_bump.png", "Non-Color")
        if t_bmp:
            bmp = nt.nodes.new("ShaderNodeBump")
            bmp.inputs["Strength"].default_value = bump_str
            bmp.inputs["Distance"].default_value = bump_dist
            nt.links.new(t_bmp.outputs["Color"], bmp.inputs["Height"])
            nt.links.new(bmp.outputs["Normal"], b.inputs["Normal"])
        set_bsdf(b, "Metallic", metallic)
        set_bsdf(b, ["Coat Roughness", "Clearcoat Roughness"], coat_rough)
        return m, b, r_mul

    # 1. Pale ivory-grey dry-hung ashlar limestone (photo-1/2/6)
    mats["limestone"], dyn["limestone_bsdf"], dyn["limestone_rmul"] = make_pbr_mat(
        "HENAU_Limestone", "ashlar_limestone", (0.60, 0.57, 0.52), base_rough=0.58, bump_str=0.16, bump_dist=0.04, coat_rough=0.14
    )

    # 2. Carved lighter limestone trim (columns, cornices, ribs, balustrades, South Gate attic)
    m, _, b, _ = new_mat("HENAU_Trim")
    set_bsdf(b, "Base Color", (0.74, 0.71, 0.65, 1.0))
    set_bsdf(b, "Roughness", 0.52)
    set_bsdf(b, ["Coat Roughness", "Clearcoat Roughness"], 0.12)
    mats["trim"] = m
    dyn["trim_bsdf"] = b

    # 3. Dark diamond slate roof tiles (photo-1/2)
    mats["slate"], dyn["slate_bsdf"], dyn["slate_rmul"] = make_pbr_mat(
        "HENAU_Slate", "slate_tiles", (0.045, 0.052, 0.068), base_rough=0.36, bump_str=0.22, bump_dist=0.05, metallic=0.18, coat_rough=0.06
    )

    # 3b. Dark weathered bronze-slate dome shell (photo-2.jpg #3C383B)
    m, nt, b, _ = new_mat("HENAU_DomeShell")
    set_bsdf(b, "Base Color", (0.052, 0.044, 0.046, 1.0))
    set_bsdf(b, "Metallic", 0.34)
    set_bsdf(b, "Roughness", 0.34)
    set_bsdf(b, ["Coat Roughness", "Clearcoat Roughness"], 0.08)
    tb = add_tex(nt, "slate_tiles_bump.png", "Non-Color")
    if tb:
        bmp = nt.nodes.new("ShaderNodeBump")
        bmp.inputs["Strength"].default_value = 0.08
        bmp.inputs["Distance"].default_value = 0.03
        nt.links.new(tb.outputs["Color"], bmp.inputs["Height"])
        nt.links.new(bmp.outputs["Normal"], b.inputs["Normal"])
    mats["dome_shell"] = m
    dyn["dome_bsdf"] = b

    # 3c. Weathered vertical rain/algae-stained quay wall (explicit V=0..1 UV darkening at waterline, photo-1/2/3!)
    mats["quay_wall"], dyn["quay_bsdf"], dyn["quay_rmul"] = make_pbr_mat(
        "HENAU_QuayWall", "quay_weathered", (0.32, 0.30, 0.25), base_rough=0.68, bump_str=0.22, bump_dist=0.05, coat_rough=0.10
    )

    # 4. Dark bronze mullions, louvers & cast-iron finials
    m, _, b, _ = new_mat("HENAU_Bronze")
    set_bsdf(b, "Base Color", (0.08, 0.08, 0.09, 1.0))
    set_bsdf(b, "Metallic", 0.65)
    set_bsdf(b, "Roughness", 0.30)
    mats["bronze"] = m

    # 5. Reflective architectural window glass
    m, _, b, _ = new_mat("HENAU_Glass")
    set_bsdf(b, "Base Color", (0.05, 0.08, 0.11, 1.0))
    set_bsdf(b, "Metallic", 0.20)
    set_bsdf(b, "Roughness", 0.04)
    set_bsdf(b, "IOR", 1.52)
    set_bsdf(b, ["Coat Weight", "Clearcoat"], 1.0)
    set_bsdf(b, ["Coat Roughness", "Clearcoat Roughness"], 0.02)
    set_bsdf(b, ["Transmission Weight", "Transmission"], 0.52)
    mats["glass"] = m

    # 6. Recessed interior backing planes
    for key, base, em, name in [
        ("room_warm", (0.06, 0.05, 0.04), (1.0, 0.72, 0.34), "HENAU_RoomWarm"),
        ("room_cool", (0.05, 0.06, 0.08), (0.76, 0.88, 1.0), "HENAU_RoomCool"),
        ("room_dark", (0.025, 0.035, 0.05), (0.0, 0.0, 0.0), "HENAU_RoomDark"),
    ]:
        m, _, b, _ = new_mat(name)
        set_bsdf(b, "Base Color", (*base, 1.0))
        set_bsdf(b, "Roughness", 0.85)
        set_bsdf(b, ["Emission Color", "Emission"], (*em, 1.0))
        set_bsdf(b, "Emission Strength", 0.0)
        mats[key] = m
        if key != "room_dark":
            dyn[key + "_bsdf"] = b

    # 7. Skylight atrium glass (Admin, Library, Nanyuan Canteen pergola!)
    m, _, b, _ = new_mat("HENAU_Skylight")
    set_bsdf(b, "Base Color", (0.20, 0.36, 0.40, 1.0))
    set_bsdf(b, "Metallic", 0.22)
    set_bsdf(b, "Roughness", 0.06)
    set_bsdf(b, "IOR", 1.52)
    set_bsdf(b, ["Coat Weight", "Clearcoat"], 1.0)
    set_bsdf(b, ["Transmission Weight", "Transmission"], 0.42)
    set_bsdf(b, ["Emission Color", "Emission"], (0.65, 0.82, 0.90, 1.0))
    set_bsdf(b, "Emission Strength", 0.0)
    mats["skylight"] = m
    dyn["skylight_bsdf"] = b

    # 8. Dorm ochre/sandstone (photo-7!), 18F dusty-sandstone highrise, curtain glass
    m, _, b, _ = new_mat("HENAU_Dorm")
    set_bsdf(b, "Base Color", (0.72, 0.62, 0.49, 1.0))
    set_bsdf(b, "Roughness", 0.66)
    mats["dorm_ochre"] = m

    mats["dorm_sandstone"], dyn["sand_bsdf"], dyn["sand_rmul"] = make_pbr_mat(
        "HENAU_DormSandstone", "dorm_sandstone", (0.62, 0.54, 0.41), base_rough=0.64, bump_str=0.14, bump_dist=0.04, coat_rough=0.14
    )

    m, _, b, _ = new_mat("HENAU_Highrise")
    set_bsdf(b, "Base Color", (0.49, 0.37, 0.29, 1.0))
    set_bsdf(b, "Roughness", 0.66)
    mats["highrise"] = m

    m, _, b, _ = new_mat("HENAU_CurtainGlass")
    set_bsdf(b, "Base Color", (0.10, 0.17, 0.24, 1.0))
    set_bsdf(b, "Metallic", 0.62)
    set_bsdf(b, "Roughness", 0.06)
    set_bsdf(b, ["Coat Weight", "Clearcoat"], 1.0)
    set_bsdf(b, ["Emission Color", "Emission"], (0.95, 0.82, 0.55, 1.0))
    set_bsdf(b, "Emission Strength", 0.0)
    mats["curtain_glass"] = m
    dyn["curtain_bsdf"] = b

    # 8b. Nanyuan Canteen vertical louvered illuminated sign & 1F retail storefronts (photo-4.jpg)
    def make_sign_mat(name, alb_file, em_file, rough=0.32):
        m, nt, b, _ = new_mat(name)
        ta = add_tex(nt, alb_file, "sRGB", ext="CLIP")
        if ta:
            nt.links.new(ta.outputs["Color"], b.inputs["Base Color"])
        else:
            set_bsdf(b, "Base Color", (0.18, 0.16, 0.14, 1.0))
        te = add_tex(nt, em_file, "sRGB", ext="CLIP")
        if te:
            nt.links.new(te.outputs["Color"], get_bsdf_input(b, ["Emission Color", "Emission"]))
        else:
            set_bsdf(b, ["Emission Color", "Emission"], (1.0, 0.78, 0.36, 1.0))
        set_bsdf(b, "Emission Strength", 0.0)
        set_bsdf(b, "Roughness", rough)
        set_bsdf(b, ["Coat Weight", "Clearcoat"], 0.45)
        return m, b

    mats["nanyuan_sign"], dyn["nanyuan_sign_bsdf"] = make_sign_mat("HENAU_NanyuanSign", "canteen_nanyuan_sign.png", "canteen_nanyuan_sign_em.png", rough=0.28)
    mats["retail_strip"], dyn["retail_strip_bsdf"] = make_sign_mat("HENAU_RetailStrip", "canteen_retail_strip.png", "canteen_retail_strip_em.png", rough=0.18)

    # 9. Physical Raytraced Olive-Jade Lake Water (photo-1/2/3/7) & Blue Reflecting Canal
    def make_water(name, base_col, wave_scale):
        m, nt, b, _ = new_mat(name)
        set_bsdf(b, "Base Color", (*base_col, 1.0))
        set_bsdf(b, "Roughness", 0.015)
        set_bsdf(b, "IOR", 1.333)
        set_bsdf(b, ["Specular IOR Level", "Specular"], 0.65)
        set_bsdf(b, ["Transmission Weight", "Transmission"], 0.66)
        geom_w = nt.nodes.new("ShaderNodeNewGeometry")
        wn = nt.nodes.new("ShaderNodeTexNoise")
        wn.inputs["Scale"].default_value = wave_scale
        wn.inputs["Detail"].default_value = 4.0
        nt.links.new(geom_w.outputs["Position"], wn.inputs["Vector"])
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.022
        bump.inputs["Distance"].default_value = 0.05
        nt.links.new(wn.outputs["Fac"], bump.inputs["Height"])
        rn = nt.nodes.new("ShaderNodeTexNoise")
        rn.inputs["Scale"].default_value = 0.90
        rn.inputs["Detail"].default_value = 6.0
        rn.inputs["Roughness"].default_value = 0.55
        nt.links.new(geom_w.outputs["Position"], rn.inputs["Vector"])
        b2 = nt.nodes.new("ShaderNodeBump")
        b2.inputs["Strength"].default_value = 0.0
        b2.inputs["Distance"].default_value = 0.03
        nt.links.new(rn.outputs["Fac"], b2.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], b2.inputs["Normal"])
        nt.links.new(b2.outputs["Normal"], b.inputs["Normal"])
        return m, b, bump, b2

    m_w, bw, bmp_w, b2_w = make_water("HENAU_Water", (0.055, 0.088, 0.048), 0.24)
    mats["water"] = m_w
    dyn["water"] = (bw, bmp_w, b2_w)

    m_c, bc, bmp_c, b2_c = make_water("HENAU_CanalWater", (0.05, 0.14, 0.16), 0.30)
    mats["canal_water"] = m_c
    dyn["canal_water"] = (bc, bmp_c, b2_c)

    # 10. v6: ZERO satellite ground wallpaper (solid PBR terrain materials built in section 13 below)

    # 11. PBR Wet Flamed Grey Granite Plaza & Asphalt Roads w/ Physical Puddle Mirrors (photo-2/4/6!)
    def make_wet_pbr_surface(name, prefix, fallback_col, dry_rough, wet_dark, puddle_scale=0.055, bump_str=0.14):
        m, nt, b, _ = new_mat(name)
        geom_p = nt.nodes.new("ShaderNodeNewGeometry")
        pn = nt.nodes.new("ShaderNodeTexNoise")
        pn.inputs["Scale"].default_value = puddle_scale
        pn.inputs["Detail"].default_value = 5.0
        pn.inputs["Roughness"].default_value = 0.56
        nt.links.new(geom_p.outputs["Position"], pn.inputs["Vector"])

        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.60
        ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
        ramp.color_ramp.elements[1].position = 0.78
        ramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
        nt.links.new(pn.outputs["Fac"], ramp.inputs["Fac"])

        t_alb = add_tex(nt, f"{prefix}_albedo.png", "sRGB")
        mix_c = nt.nodes.new("ShaderNodeMix")
        mix_c.data_type = "RGBA"
        mix_c.blend_type = "MULTIPLY"
        mix_c.inputs[0].default_value = 0.0  # factor driven by wetness
        if t_alb:
            nt.links.new(t_alb.outputs["Color"], mix_c.inputs[6])
        else:
            mix_c.inputs[6].default_value = (*fallback_col, 1.0)
        dark_col = nt.nodes.new("ShaderNodeMix")
        dark_col.data_type = "RGBA"
        dark_col.blend_type = "MIX"
        dark_col.inputs[6].default_value = (1.0, 1.0, 1.0, 1.0)
        dark_col.inputs[7].default_value = (wet_dark, wet_dark, wet_dark * 1.03, 1.0)
        nt.links.new(ramp.outputs["Color"], dark_col.inputs[0])
        nt.links.new(dark_col.outputs[2], mix_c.inputs[7])
        nt.links.new(mix_c.outputs[2], b.inputs["Base Color"])

        t_rgh = add_tex(nt, f"{prefix}_rough.png", "Non-Color")
        mix_r = nt.nodes.new("ShaderNodeMix")
        mix_r.data_type = "FLOAT"
        nt.links.new(ramp.outputs["Color"], mix_r.inputs[0])
        r_damp = nt.nodes.new("ShaderNodeMath")
        r_damp.operation = "MULTIPLY"
        r_damp.use_clamp = True
        r_damp.inputs[1].default_value = 1.0
        if t_rgh:
            nt.links.new(t_rgh.outputs["Color"], r_damp.inputs[0])
        else:
            r_damp.inputs[0].default_value = dry_rough
        nt.links.new(r_damp.outputs["Value"], mix_r.inputs[2])
        mix_r.inputs[3].default_value = 0.014  # mirror puddle roughness!
        nt.links.new(mix_r.outputs[0], b.inputs["Roughness"])

        set_bsdf(b, "Coat IOR", 1.333)
        set_bsdf(b, ["Coat Roughness", "Clearcoat Roughness"], 0.025)

        rv = nt.nodes.new("ShaderNodeTexWave")
        rv.wave_type = "RINGS"
        rv.inputs["Scale"].default_value = 3.2
        rv.inputs["Distortion"].default_value = 2.0
        nt.links.new(geom_p.outputs["Position"], rv.inputs["Vector"])
        bmp_rain = nt.nodes.new("ShaderNodeBump")
        bmp_rain.inputs["Strength"].default_value = 0.0
        nt.links.new(rv.outputs["Fac"], bmp_rain.inputs["Height"])

        t_bmp = add_tex(nt, f"{prefix}_bump.png", "Non-Color")
        if t_bmp:
            bmp_tile = nt.nodes.new("ShaderNodeBump")
            bmp_tile.inputs["Strength"].default_value = bump_str
            bmp_tile.inputs["Distance"].default_value = 0.035
            nt.links.new(t_bmp.outputs["Color"], bmp_tile.inputs["Height"])
            nt.links.new(bmp_rain.outputs["Normal"], bmp_tile.inputs["Normal"])
            nt.links.new(bmp_tile.outputs["Normal"], b.inputs["Normal"])
        else:
            nt.links.new(bmp_rain.outputs["Normal"], b.inputs["Normal"])
        return m, (b, ramp, mix_c, r_damp, bmp_rain, dry_rough, wet_dark)

    mats["wet_asphalt"], dyn["asphalt"] = make_wet_pbr_surface("HENAU_WetAsphalt", "asphalt", (0.10, 0.11, 0.12), 0.78, 0.42, puddle_scale=0.045, bump_str=0.14)
    mats["wet_plaza"], dyn["plaza"] = make_wet_pbr_surface("HENAU_WetPlaza", "granite_slabs", (0.34, 0.35, 0.36), 0.62, 0.56, puddle_scale=0.065, bump_str=0.12)

    # 12. Botanical RGBA cutout leaf-atlas materials (direct TexImage -> Base Color & Alpha for clean glTF MASK export!)
    def make_leaf_atlas(name, fname, fallback_col, sss=0.08):
        m, nt, b, _ = new_mat(name)
        tex = add_tex(nt, fname, "sRGB", ext="CLIP")
        if tex:
            nt.links.new(tex.outputs["Color"], b.inputs["Base Color"])
            nt.links.new(tex.outputs["Alpha"], b.inputs["Alpha"])
        else:
            set_bsdf(b, "Base Color", (*fallback_col, 1.0))
        set_bsdf(b, "Roughness", 0.66)
        set_bsdf(b, ["Subsurface Weight", "Subsurface"], sss)
        set_bsdf(b, ["Coat Roughness", "Clearcoat Roughness"], 0.12)
        try:
            m.use_backface_culling = False
        except Exception:
            pass
        return m, b

    mats["foliage_plane"], dyn["fol_plane"] = make_leaf_atlas("HENAU_PlaneLeaf", "leaf_plane.png", (0.06, 0.16, 0.035))
    mats["foliage_olive"], dyn["fol_olive"] = make_leaf_atlas("HENAU_OliveLeaf", "leaf_plane.png", (0.08, 0.18, 0.04))
    mats["foliage_willow"], dyn["fol_willow"] = make_leaf_atlas("HENAU_WillowLeaf", "leaf_willow.png", (0.07, 0.19, 0.04))
    mats["foliage_pine"], dyn["fol_pine"] = make_leaf_atlas("HENAU_PineLeaf", "leaf_pine.png", (0.03, 0.085, 0.025), sss=0.04)
    mats["foliage_autumn"], dyn["fol_autumn"] = make_leaf_atlas("HENAU_AutumnLeaf", "leaf_autumn.png", (0.45, 0.16, 0.05), sss=0.10)

    # 12b. Subtle camera-space rain streaks shader (transparent + faint cool overcast highlight)
    m_rs = bpy.data.materials.new("HENAU_RainStreaks")
    m_rs.use_nodes = True
    rnt = m_rs.node_tree
    rnt.nodes.clear()
    r_out = rnt.nodes.new("ShaderNodeOutputMaterial")
    r_tr = rnt.nodes.new("ShaderNodeBsdfTransparent")
    r_em = rnt.nodes.new("ShaderNodeEmission")
    r_em.inputs["Color"].default_value = (0.80, 0.85, 0.92, 1.0)
    r_em.inputs["Strength"].default_value = 0.58
    r_mx = rnt.nodes.new("ShaderNodeMixShader")
    r_mx.inputs["Fac"].default_value = 0.06
    rnt.links.new(r_tr.outputs["BSDF"], r_mx.inputs[1])
    rnt.links.new(r_em.outputs["Emission"], r_mx.inputs[2])
    rnt.links.new(r_mx.outputs["Shader"], r_out.inputs["Surface"])
    mats["rain_streaks"] = m_rs

    def simple_mat(name, col, rough=0.80, em=None, em_s=0.0, metallic=0.0):
        m, _, b, _ = new_mat(name)
        set_bsdf(b, "Base Color", (*col, 1.0))
        set_bsdf(b, "Roughness", rough)
        set_bsdf(b, "Metallic", metallic)
        if em is not None:
            set_bsdf(b, ["Emission Color", "Emission"], (*em, 1.0))
            set_bsdf(b, "Emission Strength", em_s)
        return m, b

    # 13. v6 Solid-Ground Direct-Linked PBR Materials (100% exported into GLB — ZERO satellite wallpaper!)
    mats["footway"], dyn["footway_bsdf"], dyn["footway_rmul"] = make_pbr_mat(
        "HENAU_Footway", "paver_brick", (0.56, 0.49, 0.37), base_rough=0.72, bump_str=0.20, bump_dist=0.03, coat_rough=0.12
    )
    mats["meadow"], dyn["meadow_bsdf"], dyn["meadow_rmul"] = make_pbr_mat(
        "HENAU_Meadow", "turf_grass", (0.12, 0.28, 0.055), base_rough=0.84, bump_str=0.22, bump_dist=0.04, coat_rough=0.16
    )
    mats["terrain_sat"] = mats["meadow"]
    dyn["terrain_bsdf"] = dyn["meadow_bsdf"]
    mats["forest_floor"], dyn["forest_bsdf"], dyn["forest_rmul"] = make_pbr_mat(
        "HENAU_ForestFloor", "forest_mulch", (0.11, 0.13, 0.07), base_rough=0.90, bump_str=0.24, bump_dist=0.05, coat_rough=0.18
    )
    mats["riparian_bank"], _ = simple_mat("HENAU_RiparianBank", (0.25, 0.24, 0.20), 0.78)
    mats["urban_paving"], _ = simple_mat("HENAU_UrbanPaving", (0.27, 0.29, 0.31), 0.78)
    mats["building_apron"], dyn["apron_bsdf"] = simple_mat("HENAU_BuildingApron", (0.46, 0.44, 0.40), 0.60)
    mats["viaduct_concrete"], _ = simple_mat("HENAU_ViaductConcrete", (0.36, 0.37, 0.39), 0.70)

    mats["curb"], _ = simple_mat("HENAU_Curb", (0.50, 0.50, 0.49), 0.78)
    mats["lane_mark"], _ = simple_mat("HENAU_LaneMark", (0.86, 0.86, 0.83), 0.58)
    # Muted warm tan-ochre (#AE8C6C) for Nanyuan Canteen 1 & 2 (photo-4.jpg)
    mats["dorm_terracotta"], dyn["terra_bsdf"] = simple_mat("HENAU_DormTerracotta", (0.42, 0.29, 0.18), 0.62)
    mats["canteen_glass"], dyn["canteen_glass_bsdf"] = simple_mat("HENAU_CanteenGlass", (0.08, 0.12, 0.16), 0.07, (1.0, 0.78, 0.42), 0.0, metallic=0.24)
    set_bsdf(dyn["canteen_glass_bsdf"], ["Coat Weight", "Clearcoat"], 1.0)
    mats["solar_panel"], _ = simple_mat("HENAU_SolarPanel", (0.03, 0.06, 0.16), 0.14, metallic=0.78)
    mats["hedge"], _ = simple_mat("HENAU_Hedge", (0.035, 0.13, 0.032), 0.86)
    mats["court_red"], _ = simple_mat("HENAU_CourtRed", (0.48, 0.14, 0.11), 0.60)
    mats["fence"], _ = simple_mat("HENAU_Fence", (0.07, 0.22, 0.12), 0.46, metallic=0.55)

    mats["bark"], _ = simple_mat("HENAU_Bark", (0.19, 0.14, 0.09), 0.90)
    mats["wood_deck"], _ = simple_mat("HENAU_Boardwalk", (0.39, 0.26, 0.15), 0.65)
    mats["track_red"], _ = simple_mat("HENAU_TrackRed", (0.56, 0.16, 0.13), 0.62)
    mats["turf"], _ = simple_mat("HENAU_Turf", (0.10, 0.30, 0.09), 0.84)
    mats["court_teal"], _ = simple_mat("HENAU_CourtTeal", (0.08, 0.42, 0.36), 0.56)
    mats["court_blue"], _ = simple_mat("HENAU_CourtBlue", (0.11, 0.28, 0.56), 0.56)
    mats["lamp_metal"], _ = simple_mat("HENAU_LampMetal", (0.06, 0.065, 0.072), 0.32, metallic=0.72)
    mats["lamp_globe"], dyn["lamp_globe"] = simple_mat("HENAU_LampGlobe", (1.0, 0.82, 0.46), 0.12, (1.0, 0.78, 0.38), 0.5)
    mats["horizon_ground"], _ = simple_mat("HENAU_Horizon", (0.17, 0.20, 0.16), 0.96)
    return mats, dyn


def setup_world_and_compositor():
    scene = bpy.context.scene
    world = bpy.data.worlds.new("HENAU_Nishita_World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.altitude = 95.0
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Safe aerial perspective via Mist Pass (NEVER infinite World VolumeScatter with Nishita sky!)
    scene.view_layers[0].use_pass_mist = True
    world.mist_settings.use_mist = True
    world.mist_settings.start = 240.0
    world.mist_settings.depth = 1550.0
    world.mist_settings.falloff = "QUADRATIC"

    sun_data = bpy.data.lights.new("Zhengzhou_Sun", type="SUN")
    sun_obj = bpy.data.objects.new("Zhengzhou_Sun", sun_data)
    scene.collection.objects.link(sun_obj)

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    scene.use_nodes = True
    ct = scene.node_tree
    ct.nodes.clear()
    rl = ct.nodes.new("CompositorNodeRLayers")
    mist_mul = ct.nodes.new("CompositorNodeMath")
    mist_mul.operation = "MULTIPLY"
    mist_mul.inputs[1].default_value = 0.16
    mix_mist = ct.nodes.new("CompositorNodeMixRGB")
    mix_mist.blend_type = "MIX"
    mix_mist.inputs[2].default_value = (0.68, 0.76, 0.88, 1.0)
    glare = ct.nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "HIGH"
    glare.threshold = 1.6
    glare.size = 7
    glare.mix = -0.35
    comp = ct.nodes.new("CompositorNodeComposite")

    ct.links.new(rl.outputs["Mist"], mist_mul.inputs[0])
    ct.links.new(mist_mul.outputs["Value"], mix_mist.inputs["Fac"])
    ct.links.new(rl.outputs["Image"], mix_mist.inputs[1])
    ct.links.new(mix_mist.outputs["Image"], glare.inputs["Image"])
    ct.links.new(glare.outputs["Image"], comp.inputs["Image"])

    return {"sky": sky, "bg": bg, "sun": sun_data, "sun_obj": sun_obj, "mist_mul": mist_mul, "mist_mix": mix_mist}


def update_lighting_and_weather(hour, weather, wetness_ov, rain_ov, fog_ov, world_refs, dyn, lights, rain_obj=None, active_cam=None):
    wd = WEATHER_DEFAULTS[weather]
    wet = wd["wet"] if wetness_ov < 0 else wetness_ov
    rain = wd["rain"] if rain_ov < 0 else rain_ov
    fog = wd["fog"] if fog_ov < 0 else fog_ov
    cloud = wd["cloud"]

    elev, az, elev_deg, night = zhengzhou_sun(hour)
    sky = world_refs["sky"]
    bg = world_refs["bg"]
    sky.sun_disc = False
    sky.sun_elevation = max(math.radians(-6.0), elev)
    sky.sun_rotation = az
    sky.air_density = 1.2 + fog * 1.4
    sky.dust_density = 1.0 + fog * 2.0
    sky.ozone_density = 1.85

    day_k = max(0.0, min(1.0, (elev_deg + 8.0) / 26.0))
    if weather == "rainy_day":
        # Bright luminous ~6400K overcast sky matching photo-1/2/4/6!
        bg.inputs["Strength"].default_value = 0.24 + 0.36 * day_k
    else:
        bg.inputs["Strength"].default_value = (0.055 + 0.44 * day_k) * (1.0 - cloud * 0.48)

    sun = world_refs["sun"]
    sun_obj = world_refs["sun_obj"]
    if weather != "rainy_day" and elev_deg > -2.5 and cloud < 0.78:
        sun.energy = max(0.0, 2.9 * (1.0 - cloud * 0.72) * min(1.0, (elev_deg + 2.5) / 18.0))
        sun.angle = math.radians(0.65 + cloud * 4.2)
        warmth = max(0.0, min(1.0, (20.0 - elev_deg) / 20.0))
        sun.color = (1.0, 1.0 - warmth * 0.30, 1.0 - warmth * 0.60)
        sun_obj.rotation_euler = Euler((math.pi * 0.5 - max(0.05, elev), 0.0, az + math.pi), "XYZ")
    else:
        sun.energy = 0.0

    world_refs["mist_mul"].inputs[1].default_value = min(0.45, 0.06 + fog * 0.36)
    if night > 0.45:
        world_refs["mist_mix"].inputs[2].default_value = (0.03, 0.06, 0.13, 1.0)
        bpy.context.scene.view_settings.exposure = 0.75
    elif weather == "rainy_day":
        world_refs["mist_mix"].inputs[2].default_value = (0.66, 0.70, 0.74, 1.0)
        bpy.context.scene.view_settings.exposure = -0.25 if day_k > 0.4 else 0.15
    elif elev_deg < 10.0:
        world_refs["mist_mix"].inputs[2].default_value = (0.55, 0.43, 0.39, 1.0)
        bpy.context.scene.view_settings.exposure = 0.25
    else:
        world_refs["mist_mix"].inputs[2].default_value = (0.64, 0.75, 0.88, 1.0)
        bpy.context.scene.view_settings.exposure = -0.50

    # Update wet-coat PBR sheen across masonry, roofs, domes, quay wall & dorms
    set_bsdf(dyn["limestone_bsdf"], ["Coat Weight", "Clearcoat"], wet * 0.55)
    if dyn.get("limestone_rmul"):
        dyn["limestone_rmul"].inputs[1].default_value = max(0.42, 1.0 - wet * 0.45)
    set_bsdf(dyn["trim_bsdf"], ["Coat Weight", "Clearcoat"], wet * 0.48)
    set_bsdf(dyn["slate_bsdf"], ["Coat Weight", "Clearcoat"], wet * 0.95)
    if dyn.get("slate_rmul"):
        dyn["slate_rmul"].inputs[1].default_value = max(0.28, 1.0 - wet * 0.58)
    set_bsdf(dyn["dome_bsdf"], ["Coat Weight", "Clearcoat"], wet * 0.90)
    set_bsdf(dyn["dome_bsdf"], "Roughness", max(0.14, 0.34 - wet * 0.16))
    set_bsdf(dyn["quay_bsdf"], ["Coat Weight", "Clearcoat"], wet * 0.72)
    if dyn.get("quay_rmul"):
        dyn["quay_rmul"].inputs[1].default_value = max(0.40, 1.0 - wet * 0.48)
    set_bsdf(dyn["sand_bsdf"], ["Coat Weight", "Clearcoat"], wet * 0.42)
    if dyn.get("sand_rmul"):
        dyn["sand_rmul"].inputs[1].default_value = max(0.55, 1.0 - wet * 0.36)
    set_bsdf(dyn["terra_bsdf"], ["Coat Weight", "Clearcoat"], wet * 0.45)
    set_bsdf(dyn["footway_bsdf"], ["Coat Weight", "Clearcoat"], wet * 0.65)
    if dyn.get("footway_rmul"):
        dyn["footway_rmul"].inputs[1].default_value = max(0.45, 1.0 - wet * 0.48)
    else:
        set_bsdf(dyn["footway_bsdf"], "Roughness", max(0.28, 0.72 - wet * 0.36))
    set_bsdf(dyn["meadow_bsdf"], ["Coat Weight", "Clearcoat"], wet * 0.25)
    if dyn.get("apron_bsdf"):
        set_bsdf(dyn["apron_bsdf"], ["Coat Weight", "Clearcoat"], wet * 0.55)

    is_rainy = (rain > 0.35)
    em_win = max(0.0, night * 7.0 + (1.6 if is_rainy else 0.0))
    set_bsdf(dyn["room_warm_bsdf"], "Emission Strength", em_win)
    set_bsdf(dyn["room_cool_bsdf"], "Emission Strength", em_win * 0.80)
    set_bsdf(dyn["canteen_glass_bsdf"], "Emission Strength", night * 4.2 + (0.18 if is_rainy else 0.0))
    set_bsdf(dyn["nanyuan_sign_bsdf"], "Emission Strength", night * 9.0 + (5.2 if is_rainy else 0.5))
    set_bsdf(dyn["retail_strip_bsdf"], "Emission Strength", night * 6.5 + (3.8 if is_rainy else 0.4))
    set_bsdf(dyn["skylight_bsdf"], "Emission Strength", night * 2.2)
    set_bsdf(dyn["curtain_bsdf"], "Emission Strength", night * 1.8)
    set_bsdf(dyn["lamp_globe"], "Emission Strength", 26.0 if night > 0.18 else (10.0 if is_rainy else 0.5))

    for fk in ("fol_plane", "fol_olive", "fol_willow", "fol_pine", "fol_autumn"):
        set_bsdf(dyn[fk], ["Coat Weight", "Clearcoat"], wet * 0.45)

    for wk in ("water", "canal_water"):
        bw, bmp_w, b2_w = dyn[wk]
        set_bsdf(bw, "Roughness", 0.012 + rain * 0.024)
        bmp_w.inputs["Strength"].default_value = 0.020 + rain * 0.065
        b2_w.inputs["Strength"].default_value = rain * 0.14

    for sk in ("asphalt", "plaza"):
        b, ramp, mix_c, r_damp, bmp_rain, dry_rough, wet_dark = dyn[sk]
        lo = max(0.06, 0.78 - wet * 0.50)
        hi = min(0.95, lo + 0.18)
        ramp.color_ramp.elements[0].position = lo
        ramp.color_ramp.elements[1].position = hi
        mix_c.inputs[0].default_value = wet
        r_damp.inputs[1].default_value = max(0.36, 1.0 - wet * 0.56)
        set_bsdf(b, ["Coat Weight", "Clearcoat"], wet)
        bmp_rain.inputs["Strength"].default_value = rain * 0.10 * wet

    lamp_factor = max(0.0, min(1.0, night * 1.15 + (0.45 if is_rainy and elev_deg < 24 else 0.0)))
    for ld, base_e in lights:
        ld.energy = base_e * lamp_factor

    # Toggle subtle camera-space rain streaks curtain on rainy shots
    if rain_obj is not None:
        show_rain = is_rainy and active_cam is not None and active_cam.location.z < 30.0
        rain_obj.hide_render = not show_rain
        if show_rain:
            rain_obj.parent = active_cam
            rain_obj.matrix_parent_inverse = Matrix.Identity(4)
            rain_obj.location = (0.0, 0.0, 0.0)
            rain_obj.rotation_euler = (0.0, 0.0, 0.0)


def _measure_png_luma(png_path):
    """Return (mean_luma, max_luma) in [0, 1] using pure Blender API (~4,000 sampled pixels)."""
    img = bpy.data.images.load(png_path, check_existing=False)
    try:
        total_floats = len(img.pixels)
        if total_floats < 4:
            return 0.0, 0.0
        n_px = total_floats // 4
        step = max(1, n_px // 4000)
        import array
        try:
            buf = array.array("f", [0.0]) * total_floats
            img.pixels.foreach_get(buf)
            src = buf
        except Exception:
            src = img.pixels
        sum_l = 0.0
        max_l = 0.0
        cnt = 0
        for i in range(0, n_px, step):
            base = i * 4
            luma = 0.2126 * src[base] + 0.7152 * src[base + 1] + 0.0722 * src[base + 2]
            if luma > max_l:
                max_l = luma
            sum_l += luma
            cnt += 1
        return (sum_l / cnt if cnt else 0.0), max_l
    finally:
        bpy.data.images.remove(img)


def _apply_cycles_profile(backend, denoiser_mode, oidn_gpu):
    """Configure Cycles GPU backend and denoiser profile; never uses broken OptiX denoiser on Colab Linux."""
    scene = bpy.context.scene
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = backend
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == backend]
        if not gpus:
            return False
        for d in prefs.devices:
            d.use = d.type == backend
        scene.cycles.device = "GPU"
    except Exception as e:
        print(f"[Cycles] Backend {backend} unavailable: {e}")
        return False

    if denoiser_mode == "NONE":
        scene.cycles.use_denoising = False
    else:
        scene.cycles.use_denoising = True
        try:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
        except Exception as e:
            print(f"[Cycles] OIDN unavailable: {e}")
        try:
            scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        except Exception:
            pass
        try:
            scene.cycles.denoising_use_gpu = bool(oidn_gpu)
        except Exception:
            pass
    return True


def calibrate_gpu_render_backend(cams, world_refs, dyn, lights, rain_obj, out_dir):
    """Run a tiny raw-pass (use_nodes=False) probe to verify GPU raytracing + denoiser produce bright frames."""
    scene = bpy.context.scene
    if scene.cycles.device != "GPU":
        return

    probe_path = os.path.join(out_dir, "_gpu_preflight_probe.png")
    orig_cam = scene.camera
    orig_nodes = scene.use_nodes
    orig_rx = scene.render.resolution_x
    orig_ry = scene.render.resolution_y
    orig_samples = scene.cycles.samples
    orig_fp = scene.render.filepath

    profiles = [
        ("OPTIX", "OPENIMAGEDENOISE", True),
        ("OPTIX", "OPENIMAGEDENOISE", False),
        ("CUDA", "OPENIMAGEDENOISE", True),
        ("CUDA", "OPENIMAGEDENOISE", False),
        ("CUDA", "NONE", False),
    ]
    probe_cam = cams["aerial_hero_dji"]
    passed = False
    try:
        scene.camera = probe_cam
        update_lighting_and_weather(15.25, "clear", -1, -1, -1, world_refs, dyn, lights, rain_obj=rain_obj, active_cam=probe_cam)
        scene.use_nodes = False  # Critical: disable Mist compositor so it cannot mask a black raw Image pass!
        scene.render.resolution_x = 160
        scene.render.resolution_y = 90
        scene.cycles.samples = 8
        scene.render.filepath = probe_path

        for backend, den_mode, oidn_gpu in profiles:
            if not _apply_cycles_profile(backend, den_mode, oidn_gpu):
                continue
            try:
                if os.path.exists(probe_path):
                    os.remove(probe_path)
                bpy.ops.render.render(write_still=True)
                mean_l, max_l = _measure_png_luma(probe_path)
                label = f"{backend} + {den_mode}(gpu={oidn_gpu})"
                if mean_l >= 0.05 and max_l >= 0.30:
                    print(f"[Preflight] PASS {label}: mean_luma={mean_l:.4f}, max_luma={max_l:.4f}")
                    passed = True
                    break
                print(f"[Preflight] REJECT {label}: mean_luma={mean_l:.4f}, max_luma={max_l:.4f} (too dark)")
            except Exception as e:
                print(f"[Preflight] FAIL {backend}/{den_mode}(gpu={oidn_gpu}): {e}")
    finally:
        if os.path.exists(probe_path):
            try:
                os.remove(probe_path)
            except Exception:
                pass
        scene.use_nodes = orig_nodes
        scene.render.resolution_x = orig_rx
        scene.render.resolution_y = orig_ry
        scene.cycles.samples = orig_samples
        scene.camera = orig_cam
        scene.render.filepath = orig_fp

    if not passed:
        raise RuntimeError("[Preflight] All GPU Cycles profiles produced dark/black frames; aborting render!")


def _assert_render_bright(out_png, hour):
    """Fail immediately before manifest/upload if a rendered still is black or collapsed."""
    mean_l, max_l = _measure_png_luma(out_png)
    print(f"[QA] {os.path.basename(out_png)}: mean_luma={mean_l:.4f}, max_luma={max_l:.4f}")
    is_night = (hour >= 19.5 or hour <= 6.0)
    if is_night:
        ok = (max_l >= 0.45 and mean_l >= 0.012)
        rule = "max>=0.45 & mean>=0.012"
    else:
        ok = (max_l >= 0.35 and mean_l >= 0.045)
        rule = "max>=0.35 & mean>=0.045"
    if not ok:
        raise RuntimeError(
            f"[QA] Black/underexposed render detected in {os.path.basename(out_png)} "
            f"(mean={mean_l:.4f}, max={max_l:.4f}, expected {rule})!"
        )


def configure_render(res_str, samples, fast_preview, a100_optix, out_dir):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    w, h = [int(x) for x in res_str.lower().split("x")]
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.cycles.samples = 16 if fast_preview else samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.05 if fast_preview else 0.015
    scene.cycles.use_denoising = True
    if fast_preview:
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 3
        scene.cycles.transmission_bounces = 4
        scene.cycles.transparent_max_bounces = 14
    elif a100_optix:
        scene.cycles.max_bounces = 10
        scene.cycles.diffuse_bounces = 4
        scene.cycles.glossy_bounces = 6
        scene.cycles.transmission_bounces = 6
        scene.cycles.transparent_max_bounces = 24
    else:
        scene.cycles.max_bounces = 8
        scene.cycles.diffuse_bounces = 4
        scene.cycles.glossy_bounces = 4
        scene.cycles.transmission_bounces = 6
        scene.cycles.transparent_max_bounces = 16

    gpu_ok = False
    chosen_backend = None
    for backend in ("OPTIX", "CUDA"):
        if _apply_cycles_profile(backend, "OPENIMAGEDENOISE", oidn_gpu=True):
            chosen_backend = backend
            gpu_ok = True
            print(f"[Cycles] GPU enabled: {backend} raytracing + OPENIMAGEDENOISE (gpu=True)")
            break
    if not gpu_ok:
        scene.cycles.device = "CPU"
        try:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
            scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
            scene.cycles.denoising_use_gpu = False
        except Exception:
            pass
        print("[Cycles] No GPU detected; running on CPU with OPENIMAGEDENOISE (cpu).")
    os.makedirs(out_dir, exist_ok=True)


def create_cameras():
    presets = {
        "aerial_hero_dji":       ((-295, -405, 118), (65, 95, 16), 28),
        "south_gate_rainy":      ((94, -448, 2.2), (71, -408, 6.2), 24),
        "mirror_lake_rainy":     ((108, 76, 3.8), (-12, 148, 14.5), 30),
        "nanyuan_canteen_rainy": ((431, -74, 2.3), (458, -33, 9.8), 21),
        "east_dorms_canteens":   ((275, -210, 108), (455, 90, 10), 26),
        "central_park_walkways": ((-135, -205, 58), (-35, 18, 6), 24),
        "longzi_golden":         ((-810, -378, 13.5), (-365, -365, 19.0), 36),
        "library_mirror_blue":   ((74, 96, 8.0), (74, 263, 25.0), 26),
        "fanta_rainy_night":     ((108, -138, 3.8), (172, -26, 15.0), 26),
        "admin_twilight":        ((155, 178, 16.0), (-78, 92, 15.0), 32),
        "cable_bridge_panorama": ((-960, -455, 68), (-540, -485, 16), 30),
        "south_gate":            ((73, -490, 6.2), (73, -405, 9.0), 30),
        "exp1_courtyard":        ((-124, -365, 12.0), (-124, -248, 22.0), 28),
    }
    col = get_collection("Cameras")
    cams = {}
    for name, (eye, tgt, lens) in presets.items():
        cd = bpy.data.cameras.new(name)
        cd.lens = lens
        cd.clip_start = 0.5
        cd.clip_end = 4500.0
        co = bpy.data.objects.new(name, cd)
        co.location = Vector(eye)
        direction = Vector(tgt) - Vector(eye)
        co.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        link_obj(co, col)
        cams[name] = co
    return cams


SHOWCASE_SPECS = [
    ("aerial_hero_dji", 15.25, "clear", -1, -1, -1),
    ("south_gate_rainy", 14.30, "rainy_day", -1, -1, -1),
    ("mirror_lake_rainy", 14.30, "rainy_day", -1, -1, -1),
    ("nanyuan_canteen_rainy", 17.75, "rainy_day", -1, -1, -1),
    ("east_dorms_canteens", 15.25, "clear", -1, -1, -1),
    ("longzi_golden", 17.65, "clear", -1, -1, -1),
    ("library_mirror_blue", 18.75, "clear", -1, -1, -1),
    ("fanta_rainy_night", 20.50, "heavy_rain", 0.96, 0.92, 0.44),
]


def _optimize_images_for_glb():
    """Keep Web GLB compact (<14 MB) AFTER saving full 2K .blend: unlink wet ground textures & downscale arch PBR/sat maps."""
    for mname in ("HENAU_WetPlaza", "HENAU_WetAsphalt"):
        mat = bpy.data.materials.get(mname)
        if not mat or not mat.use_nodes:
            continue
        nt = mat.node_tree
        for node in list(nt.nodes):
            if node.type == "TEX_IMAGE":
                node.image = None
        print(f"[GLB-Opt] Unlinked redundant image textures on {mname} (Web Studio uses planar-reflection GLSL).")

    arch_prefixes = ("ashlar_limestone_", "slate_tiles_", "quay_weathered_", "dorm_sandstone_", "turf_grass_", "paver_brick_", "forest_mulch_")
    ground_aux = ("turf_grass_rough", "turf_grass_bump", "paver_brick_rough", "paver_brick_bump", "forest_mulch_rough", "forest_mulch_bump")
    for img in bpy.data.images:
        if img.source != "FILE" or not img.size[0]:
            continue
        nm = os.path.basename(img.filepath or img.name)
        if nm.startswith(ground_aux) and max(img.size[0], img.size[1]) > 256:
            img.scale(256, 256)
            print(f"[GLB-Opt] Scaled {nm} -> 256x256")
        elif nm.startswith(arch_prefixes) and max(img.size[0], img.size[1]) > 512:
            img.scale(512, 512)
            print(f"[GLB-Opt] Scaled {nm} -> 512x512")


def export_blend_and_glb(args, out_dir, rain_obj=None):
    if args.export_blend or args.export_assets:
        blend_path = os.path.join(out_dir, "henau_longzihu_v6_a100.blend")
        try:
            bpy.ops.file.pack_all()
        except Exception as e:
            print(f"[Export] pack_all warning: {e}")
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)
        print(f"[Export] Saved {blend_path} ({os.path.getsize(blend_path)/1024/1024:.2f} MB)")

    if args.export_glb or args.export_assets:
        _optimize_images_for_glb()
        glb_path = os.path.join(out_dir, "henau_longzihu_v6.glb")
        bpy.ops.object.select_all(action="DESELECT")
        for obj in bpy.context.scene.objects:
            if obj.type == "MESH" and obj != rain_obj:
                obj.select_set(True)
        try:
            bpy.ops.export_scene.gltf(
                filepath=glb_path,
                export_format="GLB",
                use_selection=True,
                export_apply=True,
                export_texcoords=True,
                export_normals=True,
                export_materials="EXPORT",
                export_image_format="AUTO",
                export_lights=False,
                export_cameras=False,
                export_draco_mesh_compression_enable=True,
                export_draco_mesh_compression_level=6,
            )
            print(f"[Export] Saved GLB (Draco) {glb_path} ({os.path.getsize(glb_path)/1024/1024:.2f} MB)")
        except Exception as e:
            print(f"[Export] Draco GLB failed ({e}), retrying uncompressed ...")
            try:
                bpy.ops.export_scene.gltf(
                    filepath=glb_path,
                    export_format="GLB",
                    use_selection=True,
                    export_apply=True,
                    export_texcoords=True,
                    export_normals=True,
                    export_materials="EXPORT",
                    export_image_format="AUTO",
                    export_lights=False,
                    export_cameras=False,
                )
                print(f"[Export] Saved GLB {glb_path} ({os.path.getsize(glb_path)/1024/1024:.2f} MB)")
            except Exception as e2:
                print(f"[Export] GLB skipped: {e2}")


def main():
    if bpy is None:
        return
    args = parse_args()
    pbr_size = min(1024, args.pbr_size) if args.fast_preview else args.pbr_size
    ensure_pbr_textures(args.pbr_dir, pbr_size)

    with open(args.data, "r", encoding="utf-8") as f:
        data = json.load(f)

    if args.sat_meta and os.path.exists(args.sat_meta):
        sat_meta = json.load(open(args.sat_meta, "r", encoding="utf-8"))
    else:
        sat_meta = {"x_min": -1039.665, "x_max": 968.875, "y_min": -662.573, "y_max": 1082.545}

    clear_scene()
    configure_render(args.resolution, args.samples, args.fast_preview, args.a100_optix, args.out_dir)
    world_refs = setup_world_and_compositor()
    mats, dyn = build_materials(args.sat_image, args.pbr_dir)
    th = TerrainHeight(data)

    col_env = get_collection("Environment")
    col_bld = get_collection("Architecture")
    col_fol = get_collection("Foliage")
    col_lgt = get_collection("Lighting")

    print("[Build] v6 DEM solid-ground terrain, Jialu river, viaducts, revetments, aprons, medians, crosswalks & courts ...")
    build_terrain_and_water(data, mats, sat_meta, th, col_env)
    print("[Build] Beaux-Arts hero landmarks, tri-arch South Gate, balustrades & cable-stayed bridge ...")
    build_hero_landmarks(data, mats, col_bld)
    print("[Build] Cream-sandstone East Dorms, Nanyuan Canteen sign/pergola/retail & Canteen 2 ...")
    build_east_district(data, mats, col_bld, th)
    print("[Build] Multi-bay 18F western towers & NW academic blocks ...")
    build_context_buildings(data, mats, col_bld, th)
    print("[Build] Botanical alpha-cutout trees (3,600 instances, 5 species) & ornate twin-arm lamps ...")
    lights = build_foliage_and_lamps(data, mats, th, col_fol, col_lgt)
    rain_obj = build_rain_streaks_mesh(mats, col_env)
    cams = create_cameras()
    calibrate_gpu_render_backend(cams, world_refs, dyn, lights, rain_obj, args.out_dir)

    rendered = []
    if args.showcase:
        for sname, hr, wt, wet_ov, rain_ov, fog_ov in SHOWCASE_SPECS:
            cam = cams[sname]
            bpy.context.scene.camera = cam
            update_lighting_and_weather(hr, wt, wet_ov, rain_ov, fog_ov, world_refs, dyn, lights, rain_obj=rain_obj, active_cam=cam)
            out_png = os.path.join(args.out_dir, f"{sname}_{wt}_{int(hr*100):04d}.png")
            if args.skip_existing and os.path.exists(out_png) and os.path.getsize(out_png) > 100000:
                _assert_render_bright(out_png, hr)
                print(f"[Render] Skipped existing {out_png}")
                rendered.append(os.path.basename(out_png))
                continue
            bpy.context.scene.render.filepath = out_png
            bpy.ops.render.render(write_still=True)
            _assert_render_bright(out_png, hr)
            print(f"[Render] Finished {out_png}")
            rendered.append(os.path.basename(out_png))
        update_lighting_and_weather(15.25, "clear", -1, -1, -1, world_refs, dyn, lights, rain_obj=rain_obj, active_cam=cams["aerial_hero_dji"])
        bpy.context.scene.camera = cams["aerial_hero_dji"]
        export_blend_and_glb(args, args.out_dir, rain_obj=rain_obj)
    else:
        target_shots = list(cams.keys()) if args.shot == "all" else [args.shot]
        cam0 = cams[target_shots[0]]
        bpy.context.scene.camera = cam0
        update_lighting_and_weather(args.time, args.weather, args.wetness, args.rain, args.fog, world_refs, dyn, lights, rain_obj=rain_obj, active_cam=cam0)
        export_blend_and_glb(args, args.out_dir, rain_obj=rain_obj)
        if args.render_video:
            scene = bpy.context.scene
            total = max(2, int(args.duration * args.fps))
            scene.render.fps = args.fps
            scene.frame_start = 1
            scene.frame_end = total
            start_loc = cam0.location.copy()
            for fr in (1, total):
                t = 0.0 if fr == 1 else 1.0
                cam0.location = start_loc + Vector((t * 55.0, t * 28.0, math.sin(t * math.pi) * 16.0))
                cam0.keyframe_insert(data_path="location", frame=fr)
            scene.render.filepath = os.path.join(args.out_dir, "frame_")
            bpy.ops.render.render(animation=True)
        else:
            for sname in target_shots:
                cam = cams[sname]
                bpy.context.scene.camera = cam
                update_lighting_and_weather(args.time, args.weather, args.wetness, args.rain, args.fog, world_refs, dyn, lights, rain_obj=rain_obj, active_cam=cam)
                out_png = os.path.join(args.out_dir, f"{sname}_{args.weather}_{int(args.time*100):04d}.png")
                bpy.context.scene.render.filepath = out_png
                bpy.ops.render.render(write_still=True)
                _assert_render_bright(out_png, args.time)
                print(f"[Render] Finished {out_png}")
                rendered.append(os.path.basename(out_png))

    manifest = {
        "schema": "v6",
        "profile": "a100_optix" if args.a100_optix else ("fast_preview" if args.fast_preview else "default"),
        "campus": data["meta"]["name"],
        "sat_wallpaper": False,
        "dem_source": (data.get("elevationGrid") or {}).get("source", "engineered"),
        "resolution": args.resolution,
        "samples": 16 if args.fast_preview else args.samples,
        "pbr_size": pbr_size,
        "rendered": rendered,
        "assets": [f for f in ("henau_longzihu_v6_a100.blend", "henau_longzihu_v6.glb") if os.path.exists(os.path.join(args.out_dir, f))],
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[Done] Wrote manifest.json with {len(rendered)} render(s) and {len(manifest['assets'])} asset(s).")


if __name__ == "__main__":
    main()
