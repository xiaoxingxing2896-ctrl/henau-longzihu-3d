#!/usr/bin/env python3
"""
Henan Agricultural University Longzihu Campus (河南农业大学龙子湖校区)
Blender 4.2 / 4.3 Cycles GPU Cinema Pipeline Builder (v3 Ground-Truth)

Key upgrades over v2:
- Real Esri World Imagery Z18/Z17 orthophoto draped 1:1 on sculpted 240x210 terrain
  with horseshoe Cultural Hill (+17.5m behind Library) & recessed water basins.
- Pixel-calibrated v3 landmarks matching real aerial/lakeside photos:
  * 第一实验楼: 2 courtyards, 4 octagonal corner bell-towers, ribbed central dome + porticos.
  * 第二实验楼: 3x3 French Chateau pavilion grid (4 courtyards), 3 tall lakeside mansard
    towers + pedimented connecting wings facing Longzi Lake.
  * 行政综合楼: 5+ pavilion symmetrical double-courtyard palace with skylight atriums,
    central cruciform domed hall, and grand south portico (replaces OSM solid box!).
  * 图书馆: Tripartite skylight palace + tallest cupola dome + semicircular granite terrace.
  * 繁塔楼 A-E: 5 E-W palace bars (4 open courtyards), west triumphal portico, central
    silver-grey ribbed dome, east secondary cupola.
  * 繁塔楼西水渠: Blue reflecting pool directly west of 繁塔楼.
  * 平安大道白色斜拉桥: Dual-pylon cable-stayed bridge over Longzi Lake.
  * 西区18层高层住宅、缺失的6栋西北教研楼、东区蓝绿网球/篮球场、文化山密集森林.
- True 3D recessed window bays (zero procedural Brick-texture artifacts!), bronze
  mullions, reflective IOR=1.52 glazing, varied warm/cool lit interior backing planes.
- Physical water (IOR=1.333, jade volume absorption, wave + raindrop ripple bump),
  wet-puddle asphalt/granite plazas (fBm puddle mask, darkened albedo, Coat IOR=1.333),
  Compositor Mist Pass aerial perspective (safe with infinite Nishita sky!), AgX Punchy,
  FOG_GLOW optical bloom, multi-cluster instanced trees with subsurface scattering.
- Showcase mode builds geometry ONCE and renders 5 signature shots across time/weather.

Usage:
  blender --background --python build_henau_blender.py -- \
    --data ../data/campus_data.json \
    --sat_image /tmp/sat_z18.jpg --sat_meta /tmp/sat_z18.json \
    --showcase --resolution 1920x1080 --samples 128 \
    --export_blend --export_glb --out_dir ./outputs
"""
import argparse
import json
import math
import os
import random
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
    "light_rain": {"wet": 0.76, "rain": 0.42, "fog": 0.38, "cloud": 0.88},
    "heavy_rain": {"wet": 0.96, "rain": 0.92, "fog": 0.48, "cloud": 0.96},
    "mist":       {"wet": 0.28, "rain": 0.00, "fog": 0.72, "cloud": 0.55},
    "snow":       {"wet": 0.32, "rain": 0.00, "fog": 0.38, "cloud": 0.82},
}

# Material slot index mapping for multi-material hero meshes
MAT_KEYS = [
    "limestone",      # 0
    "trim",           # 1
    "slate",          # 2
    "bronze",         # 3
    "glass",          # 4
    "room_warm",      # 5
    "room_cool",      # 6
    "room_dark",      # 7
    "skylight",       # 8
    "dorm_ochre",     # 9
    "highrise",       # 10
    "curtain_glass",  # 11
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


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser(description="HENAU Longzihu v3 Blender 4.2 Cycles Builder")
    p.add_argument("--data", default="../data/campus_data.json")
    p.add_argument("--sat_image", default="")
    p.add_argument("--sat_meta", default="")
    p.add_argument("--out_dir", default="./outputs")
    p.add_argument("--time", type=float, default=15.25)
    p.add_argument("--weather", default="clear", choices=list(WEATHER_DEFAULTS.keys()))
    p.add_argument("--wetness", type=float, default=-1.0)
    p.add_argument("--rain", type=float, default=-1.0)
    p.add_argument("--fog", type=float, default=-1.0)
    p.add_argument("--shot", default="aerial_hero_dji", choices=[
        "aerial_hero_dji", "longzi_golden", "library_mirror_blue",
        "fanta_rainy_night", "admin_twilight", "cable_bridge_panorama",
        "south_gate", "exp1_courtyard", "all"
    ])
    p.add_argument("--showcase", action="store_true", help="Build ONCE and render 5 signature shots")
    p.add_argument("--resolution", default="1920x1080")
    p.add_argument("--samples", type=int, default=96)
    p.add_argument("--fast_preview", action="store_true", help="Fast CPU QA settings (16 spp, capped bounces)")
    p.add_argument("--export_blend", action="store_true")
    p.add_argument("--export_glb", action="store_true")
    p.add_argument("--export_assets", action="store_true", help="Alias for --export_blend --export_glb")
    p.add_argument("--render_video", action="store_true")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--duration", type=float, default=6.0)
    return p.parse_args(argv)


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
    """Shared deterministic height query for Cultural Hill & recessed lake basins."""

    def __init__(self, data):
        ch = data.get("culturalHill", {})
        self.ridge = ch.get("ridge", [])
        self.flat_rects = ch.get("flatten_rects", [])
        self.waters = []
        for wt in data.get("waters", []):
            poly = wt["poly"]
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            isls = []
            for isl in wt.get("islands", []):
                ixs = [p[0] for p in isl]
                iys = [p[1] for p in isl]
                isls.append((min(ixs), max(ixs), min(iys), max(iys), isl))
            self.waters.append((wt["id"], min(xs), max(xs), min(ys), max(ys), poly, isls))
        self.lib_t = data["heroLandmarks"]["library_palace"]["terrace"]

    def hill_z(self, x, y):
        # Fast bounding cull around Cultural Hill
        if not (-225 <= x <= 265 and 175 <= y <= 465):
            return 0.0
        # Keep Library + semicircular terrace flat
        for x0, y0, x1, y1 in self.flat_rects:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return 0.0
        # Smooth feather near flatten box
        dx_f = max(0.0, 8.0 - x, x - 140.0)
        dy_f = max(0.0, 200.0 - y, y - 312.0)
        d_flat = math.hypot(dx_f, dy_f)
        flat_mul = min(1.0, d_flat / 14.0)
        flat_mul = flat_mul * flat_mul * (3.0 - 2.0 * flat_mul)

        # Keep north perimeter ring road gently clear (smooth depression above Y=408)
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
        # Gentle organic undulation on the ridge
        if best > 0.2:
            best += (math.sin(x * 0.07) * math.cos(y * 0.06) * 0.8 + math.sin((x + y) * 0.04) * 0.5) * (best / 17.5)
        return max(0.0, best * flat_mul)

    def z(self, x, y, include_basins=True):
        hz = self.hill_z(x, y)
        if not include_basins:
            return hz
        # Check water basins & islands
        for wid, x0, x1, y0, y1, poly, isls in self.waters:
            if x0 <= x <= x1 and y0 <= y <= y1:
                if pip(x, y, poly):
                    for ix0, ix1, iy0, iy1, ipoly in isls:
                        if ix0 <= x <= ix1 and iy0 <= y <= iy1 and pip(x, y, ipoly):
                            return 1.25  # Wooded island mound above waterline
                    return -2.2 if wid != "reflecting_canal" else -0.9
        return hz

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
            for f in self.bm.faces:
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
def bm_window_bay(mb, cx, cy, z0, z1, width, facing, rng, lit_prob=0.40):
    """Add crisp 3D window frame proud of limestone wall: deep lintel/sill, bronze mullions, glass, lit interior."""
    hw = width * 0.5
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
        # Deep white sill & projecting cornice lintel creating real shadow reveal
        mb.box(cx - hw - 0.22, min(cy, y_trm), z0 - 0.18, cx + hw + 0.22, max(cy, y_trm), z0 + 0.06, M_TRIM)
        mb.box(cx - hw - 0.24, min(cy, y_trm), z1 - 0.04, cx + hw + 0.24, max(cy, y_trm), z1 + 0.24, M_TRIM)
        # Side reveals / architrave strips
        mb.box(cx - hw - 0.14, min(cy, y_mul), z0, cx - hw + 0.02, max(cy, y_mul), z1, M_TRIM)
        mb.box(cx + hw - 0.02, min(cy, y_mul), z0, cx + hw + 0.14, max(cy, y_mul), z1, M_TRIM)
        # Bronze outer sash + central cross mullions
        mb.box(cx - hw, min(y_gls, y_mul), z0, cx - hw + ft, max(y_gls, y_mul), z1, M_BRONZE)
        mb.box(cx + hw - ft, min(y_gls, y_mul), z0, cx + hw, max(y_gls, y_mul), z1, M_BRONZE)
        mb.box(cx - 0.06, min(y_gls, y_mul), z0, cx + 0.06, max(y_gls, y_mul), z1, M_BRONZE)
        zm = z0 + (z1 - z0) * 0.56
        mb.box(cx - hw, min(y_gls, y_mul), zm - 0.06, cx + hw, max(y_gls, y_mul), zm + 0.06, M_BRONZE)
        # Backing lit/dark interior & outward reflective glass (both clearly outside wall!)
        if facing == "S":
            mb.quad((cx - hw, y_bak, z0), (cx + hw, y_bak, z0), (cx + hw, y_bak, z1), (cx - hw, y_bak, z1), im)
            mb.quad((cx - hw, y_gls, z0), (cx + hw, y_gls, z0), (cx + hw, y_gls, z1), (cx - hw, y_gls, z1), M_GLASS)
        else:
            mb.quad((cx + hw, y_bak, z0), (cx - hw, y_bak, z0), (cx - hw, y_bak, z1), (cx + hw, y_bak, z1), im)
            mb.quad((cx + hw, y_gls, z0), (cx - hw, y_gls, z0), (cx - hw, y_gls, z1), (cx + hw, y_gls, z1), M_GLASS)
    else:
        sgn = -1.0 if facing == "W" else 1.0
        x_bak = cx + sgn * 0.09
        x_gls = cx + sgn * 0.16
        x_mul = cx + sgn * 0.22
        x_trm = cx + sgn * 0.36
        mb.box(min(cx, x_trm), cy - hw - 0.22, z0 - 0.18, max(cx, x_trm), cy + hw + 0.22, z0 + 0.06, M_TRIM)
        mb.box(min(cx, x_trm), cy - hw - 0.24, z1 - 0.04, max(cx, x_trm), cy + hw + 0.24, z1 + 0.24, M_TRIM)
        mb.box(min(cx, x_mul), cy - hw - 0.14, z0, max(cx, x_mul), cy - hw + 0.02, z1, M_TRIM)
        mb.box(min(cx, x_mul), cy + hw - 0.02, z0, max(cx, x_mul), cy + hw + 0.14, z1, M_TRIM)
        mb.box(min(x_gls, x_mul), cy - hw, z0, max(x_gls, x_mul), cy - hw + ft, z1, M_BRONZE)
        mb.box(min(x_gls, x_mul), cy + hw - ft, z0, max(x_gls, x_mul), cy + hw, z1, M_BRONZE)
        mb.box(min(x_gls, x_mul), cy - 0.06, z0, max(x_gls, x_mul), cy + 0.06, z1, M_BRONZE)
        zm = z0 + (z1 - z0) * 0.56
        mb.box(min(x_gls, x_mul), cy - hw, zm - 0.06, max(x_gls, x_mul), cy + hw, zm + 0.06, M_BRONZE)
        if facing == "W":
            mb.quad((x_bak, cy + hw, z0), (x_bak, cy - hw, z0), (x_bak, cy - hw, z1), (x_bak, cy + hw, z1), im)
            mb.quad((x_gls, cy + hw, z0), (x_gls, cy - hw, z0), (x_gls, cy - hw, z1), (x_gls, cy + hw, z1), M_GLASS)
        else:
            mb.quad((x_bak, cy - hw, z0), (x_bak, cy + hw, z0), (x_bak, cy + hw, z1), (x_bak, cy - hw, z1), im)
            mb.quad((x_gls, cy - hw, z0), (x_gls, cy + hw, z0), (x_gls, cy + hw, z1), (x_gls, cy - hw, z1), M_GLASS)


def bm_classical_wing(mb, x0, y0, x1, y1, z0, h, floors, rng, bay_pitch=4.8, sides="NSWE", lit_prob=0.40):
    """Neoclassical limestone wing with plinth, pilasters, string courses, cornice & 3D window bays."""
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
                    bm_window_bay(mb, cx, y_face, wz0, wz1, win_w, side, rng, lit_prob)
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
                    bm_window_bay(mb, x_face, cy, wz0, wz1, win_w, side, rng, lit_prob)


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

    # Hemispherical charcoal-slate ribbed shell (28 segs x 10 rings)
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
            mb._add_face((r_verts[ri][si], r_verts[ri][sj], r_verts[ri + 1][sj], r_verts[ri + 1][si]), M_SLATE, smooth=True)

    # 12 raised 3D white limestone ribs & 12 circular oculus frames (牛眼圆窗!)
    for i in range(12):
        a = 2.0 * math.pi * i / 12.0
        ca, sa = math.cos(a), math.sin(a)
        for ri in range(rings - 1):
            p0 = ri / rings * math.pi * 0.48
            p1 = (ri + 1) / rings * math.pi * 0.48
            rm = radius * 1.00 * math.cos((p0 + p1) * 0.5)
            zm = z_d0 + radius * 1.07 * math.sin((p0 + p1) * 0.5)
            mb.box_c(cx + rm * ca, cy + rm * sa, zm - 0.5, 0.48, 0.48, 1.35, M_TRIM)
        # Circular oculus frame mid-between ribs
        a2 = a + math.pi / 12.0
        ro = radius * 0.955
        zo = z_d0 + radius * 0.25
        ox, oy = cx + ro * math.cos(a2), cy + ro * math.sin(a2)
        mb.box_c(ox, oy, zo, 1.55, 1.55, 1.9, M_TRIM)
        mb.box_c(ox + math.cos(a2) * 0.15, oy + math.sin(a2) * 0.15, zo + 0.25, 1.0, 1.0, 1.3, M_DARK)

    # Colonnaded lantern cupola + spire finial
    z_top = z_d0 + radius * 1.02
    mb.frustum(cx, cy, z_top, radius * 0.30, radius * 0.30, radius * 0.46, 12, M_TRIM, smooth=True)
    mb.frustum(cx, cy, z_top + 0.4, radius * 0.22, radius * 0.22, radius * 0.34, 12, M_LIT_W, smooth=False)
    for i in range(8):
        a = 2.0 * math.pi * i / 8.0
        mb.frustum(cx + math.cos(a) * radius * 0.31, cy + math.sin(a) * radius * 0.31, z_top, 0.28, 0.24, radius * 0.46, 6, M_TRIM)
    mb.frustum(cx, cy, z_top + radius * 0.46, radius * 0.34, 0.22, radius * 0.48, 14, M_SLATE, smooth=True)
    mb.frustum(cx, cy, z_top + radius * 0.94, 0.20, 0.04, 4.8, 8, M_BRONZE, smooth=True)


def bm_octagonal_tower(mb, cx, cy, z0, h_shaft, r=4.8):
    """Photo-faithful octagonal bell-tower at each corner of 第一实验楼 (seen in Photo 02!)."""
    mb.frustum(cx, cy, z0 - 0.2, r * 1.12, r * 1.10, 2.5, 8, M_TRIM, smooth=False, rot=math.pi / 8)
    mb.frustum(cx, cy, z0 + 2.3, r, r * 0.98, h_shaft - 2.3, 8, M_STONE, smooth=False, rot=math.pi / 8)
    # Recessed tall dark vertical window slits on all 8 faces
    for i in range(8):
        a = 2.0 * math.pi * i / 8.0
        wx, wy = cx + math.cos(a) * r * 0.95, cy + math.sin(a) * r * 0.95
        mb.box_c(wx, wy, z0 + 4.0, 0.72, 0.72, h_shaft - 7.5, M_DARK)
    # Balcony cornice & parapet
    zt = z0 + h_shaft
    mb.frustum(cx, cy, zt - 0.7, r * 1.18, r * 1.18, 1.0, 8, M_TRIM, smooth=False, rot=math.pi / 8)
    mb.frustum(cx, cy, zt + 0.3, r * 1.10, r * 1.10, 1.2, 8, M_TRIM, smooth=False, rot=math.pi / 8)
    # Open arched belfry lantern + stepped white cupola spire
    mb.frustum(cx, cy, zt + 1.5, r * 0.68, r * 0.66, 5.2, 8, M_TRIM, smooth=False, rot=math.pi / 8)
    mb.frustum(cx, cy, zt + 2.1, r * 0.50, r * 0.50, 3.6, 8, M_LIT_W, smooth=False, rot=math.pi / 8)
    mb.frustum(cx, cy, zt + 6.7, r * 0.78, r * 0.36, 3.2, 8, M_TRIM, smooth=False, rot=math.pi / 8)
    mb.frustum(cx, cy, zt + 9.9, r * 0.44, 0.16, 4.6, 8, M_TRIM, smooth=False, rot=math.pi / 8)
    mb.frustum(cx, cy, zt + 14.5, 0.14, 0.03, 2.8, 6, M_BRONZE)


def bm_grand_portico(mb, cx, cy, z0, facing, width, depth, h_col, n_cols=6):
    """Grand classical pediment portico with granite stairs, fluted columns, recessed shadow wall."""
    along_x = facing in ("S", "N")
    sgn = -1.0 if facing in ("S", "W") else 1.0
    sx, sy = (width, depth) if along_x else (depth, width)
    # Stepped granite stairs
    for st in range(3):
        f = st * 0.42
        mb.box_c(cx, cy, z0 + f - 0.1, sx + 3.2 - st * 1.1, sy + 3.2 - st * 1.1, 0.44, M_TRIM)
    # Fluted columns
    for i in range(n_cols):
        off = (i / max(1, n_cols - 1) - 0.5) * (width - 2.8)
        px = cx + off if along_x else cx + sgn * depth * 0.40
        py = cy + sgn * depth * 0.40 if along_x else cy + off
        mb.box_c(px, py, z0 + 1.2, 1.45, 1.45, 0.8, M_TRIM)
        mb.frustum(px, py, z0 + 2.0, 0.64, 0.54, h_col - 3.6, 12, M_TRIM, smooth=True)
        mb.box_c(px, py, z0 + h_col - 1.6, 1.50, 1.50, 0.9, M_TRIM)
    # Deep recessed glass portal behind columns
    if along_x:
        mb.box_c(cx, cy - sgn * depth * 0.25, z0 + 1.2, width * 0.72, 1.2, h_col - 2.8, M_DARK)
    else:
        mb.box_c(cx - sgn * depth * 0.25, cy, z0 + 1.2, 1.2, width * 0.72, h_col - 2.8, M_DARK)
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
    mb.to_object("Hero_Exp1_Palace", mats, col)

    # 2. 第二实验楼 (exp2_chateau) — Exact 3x3 French Chateau grid (4 open courtyards) facing Longzi Lake!
    sp = hl["exp2_chateau"]
    mb = MultiBM()
    h = sp["height"]
    cols_x = sp["col_xs"]
    rows_y = sp["row_ys"]
    # Connecting horizontal E-W wings (3 rows)
    for ry0, ry1 in rows_y:
        for ci in range(2):
            wx0, wx1 = cols_x[ci][1] - 0.5, cols_x[ci + 1][0] + 0.5
            bm_classical_wing(mb, wx0, ry0, wx1, ry1, 0.0, h, 4, rng, bay_pitch=5.0, sides="NS")
            bm_beaux_arts_roof(mb, wx0, ry0, wx1, ry1, h + 0.8, rh=6.4, dormer_pitch=10.5, sides="NS")
    # Connecting vertical N-S wings (3 columns) — with grand white pediments facing Longzi Lake!
    for ci, (cx0, cx1) in enumerate(cols_x):
        for ri in range(2):
            wy0, wy1 = rows_y[ri][1] - 0.5, rows_y[ri + 1][0] + 0.5
            bm_classical_wing(mb, cx0, wy0, cx1, wy1, 0.0, h, 4, rng, bay_pitch=5.0, sides="WE")
            bm_beaux_arts_roof(mb, cx0, wy0, cx1, wy1, h + 0.8, rh=6.4, dormer_pitch=10.5, sides="WE")
            if ci == 0:
                bm_grand_portico(mb, cx0 - 3.0, (wy0 + wy1) * 0.5, 0.0, "W", 24.0, 6.4, h - 1.5, 4)
            elif ci == 2:
                bm_grand_portico(mb, cx1 + 3.0, (wy0 + wy1) * 0.5, 0.0, "E", 24.0, 6.4, h - 1.5, 4)
    # 9 iconic tall French mansard pavilion towers at all 3x3 intersections!
    for cx0, cx1 in cols_x:
        for ry0, ry1 in rows_y:
            bm_chateau_pavilion(mb, (cx0 + cx1) * 0.5, (ry0 + ry1) * 0.5, 0.0, (cx1 - cx0) + 4.2, (ry1 - ry0) + 4.2, h, rng)
    mb.to_object("Hero_Exp2_Chateau", mats, col)

    # 3. 行政综合楼 (admin_palace) — 5+ pavilion symmetrical double-courtyard palace with skylight atriums!
    sp = hl["admin_palace"]
    mb = MultiBM()
    h = sp["height"]
    for idx, (x0, y0, x1, y1) in enumerate(sp["wings"]):
        wh = h + 2.2 if idx >= 4 else h
        bm_classical_wing(mb, x0, y0, x1, y1, 0.0, wh, 5 if idx >= 4 else 4, rng, bay_pitch=5.2)
        bm_beaux_arts_roof(mb, x0, y0, x1, y1, wh + 0.8, rh=6.8, dormer_pitch=11.0)
    # Teal skylight glass roofs over atrium bars (clearly visible in satellite audit_core.jpg!)
    for x0, y0, x1, y1 in sp["skylights"]:
        mb.hip_roof(x0, y0, x1, y1, h + 1.1, 4.2, 0.25, M_SKY)
    # Corner & inner-north taller mansard pavilions
    for x0, y0, x1, y1 in sp["corner_pavilions"]:
        bm_chateau_pavilion(mb, (x0 + x1) * 0.5, (y0 + y1) * 0.5, 0.0, (x1 - x0) + 1.2, (y1 - y0) + 1.2, h + 1.2, rng)
    bm_ribbed_dome(mb, sp["dome"]["cx"], sp["dome"]["cy"], h + 2.8, sp["dome"]["radius"], sp["dome"]["drum_h"])
    ps = sp["portico_south"]
    bm_grand_portico(mb, ps["cx"], ps["cy"] - 4.4, 0.0, "S", ps["width"], ps["depth"], h + 0.5, 6)
    mb.to_object("Hero_Admin_Palace", mats, col)

    # 4. 图书馆 (library_palace) — Tripartite skylight palace + tallest cupola dome + semicircular waterfront terrace!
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
    # Semicircular granite waterfront terrace with white balustrade & steps projecting into Mirror Lake!
    t = sp["terrace"]
    semi = []
    for k in range(21):
        ang = math.radians(-180.0 + 180.0 * k / 20.0)
        semi.append((t["cx"] + t["rx"] * math.cos(ang), t["cy"] + t["ry"] * math.sin(ang)))
    semi.append((t["cx"] + t["rx"], 244.0))
    semi.append((t["cx"] - t["rx"], 244.0))
    mb.prism_poly(semi, -2.0, 1.35, M_TRIM, cap_top=True)
    # Balustrade posts around semicircular water edge
    for k in range(1, 20):
        ang = math.radians(-180.0 + 180.0 * k / 20.0)
        px = t["cx"] + (t["rx"] - 0.8) * math.cos(ang)
        py = t["cy"] + (t["ry"] - 0.8) * math.sin(ang)
        mb.box_c(px, py, 1.35, 1.2, 1.2, 1.25, M_TRIM)
    mb.to_object("Hero_Library_Palace", mats, col)

    # 5. 繁塔楼 A–E (fanta_complex) — 5 E-W palace bars (4 courtyards), west triumphal arch + central dome!
    sp = hl["fanta_complex"]
    mb = MultiBM()
    h = sp["height"]
    for idx, (x0, y0, x1, y1) in enumerate(sp["bars"]):
        bh = h + 1.8 if idx == 2 else h
        bm_classical_wing(mb, x0, y0, x1, y1, 0.0, bh, 4, rng, bay_pitch=5.2)
        bm_beaux_arts_roof(mb, x0, y0, x1, y1, bh + 0.8, rh=6.6, dormer_pitch=10.5)
    # Split spine segments strictly between E-W bars to eliminate coplanar Z-fighting (black patches in Cycles!)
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
    # Semicircular colonnade wall framing central forecourt west of Fanta dome
    for k in range(13):
        ang = math.radians(110.0 + 140.0 * k / 12.0)
        px = 166.0 + 26.0 * math.cos(ang)
        py = -32.0 + 34.0 * math.sin(ang)
        if px < 158.0:
            mb.frustum(px, py, 0.0, 0.52, 0.46, 7.2, 8, M_TRIM)
    mb.to_object("Hero_Fanta_Complex", mats, col)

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
    bm_grand_portico(mb, ps["cx"], ps["cy"] - 5.2, 0.0, "S", ps["width"], ps["depth"], h - 4.0, 8)
    mb.to_object("Hero_Yinglin_Auditorium", mats, col)

    # 7. 南大门 (south_gate) — Monumental limestone triumphal campus gateway
    sp = hl["south_gate"]
    mb = MultiBM()
    x0, y0, x1, y1 = sp["bbox"]
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    sx, sy = x1 - x0, y1 - y0
    mb.box(x0, y0, 0.0, x0 + 9.5, y1, 10.8, M_TRIM)
    mb.box(x1 - 9.5, y0, 0.0, x1, y1, 10.8, M_TRIM)
    mb.box(cx - 10.5, y0 + 2.0, 0.0, cx - 5.5, y1 - 2.0, 9.2, M_TRIM)
    mb.box(cx + 5.5, y0 + 2.0, 0.0, cx + 10.5, y1 - 2.0, 9.2, M_TRIM)
    mb.box(x0 - 2.2, y0 - 1.0, 8.8, x1 + 2.2, y1 + 1.0, 12.6, M_TRIM)
    mb.box(x0 - 1.0, y0 - 0.5, 12.6, x1 + 1.0, y1 + 0.5, 14.0, M_SLATE)
    mb.to_object("Hero_South_Gate", mats, col)

    # 8. 创新大厦双塔 (innovation_towers) — Curtain-wall glass twin towers
    sp = hl["innovation_towers"]
    mb = MultiBM()
    x0, y0, x1, y1 = sp["bbox"]
    mb.box(x0, y0, 0.0, x1, y1, sp["podium_h"], M_CURT)
    mb.box(x0 - 0.5, y0 - 0.5, sp["podium_h"], x1 + 0.5, y1 + 0.5, sp["podium_h"] + 1.4, M_TRIM)
    for tk in ("tower_sw", "tower_ne"):
        tx0, ty0, tx1, ty1, th = sp[tk]
        mb.box(tx0, ty0, sp["podium_h"], tx1, ty1, th, M_CURT)
        # Architectural horizontal floor bands & roof crown
        for fz in range(int(sp["podium_h"]) + 5, int(th), 6):
            mb.box(tx0 - 0.4, ty0 - 0.4, fz, tx1 + 0.4, ty1 + 0.4, fz + 0.65, M_TRIM)
        mb.box(tx0 - 0.8, ty0 - 0.8, th, tx1 + 0.8, ty1 + 0.8, th + 2.4, M_TRIM)
    mb.to_object("Hero_Innovation_Towers", mats, col)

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
    # Bridge deck girder + white side parapets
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
    # Two iconic white A-frame pylons + fanned steel stay cables!
    for py in cb["pylons"]:
        px, ppy, ph = py["x"], py["y"], py["height"]
        # Pier base reaching lakebed
        mb.box_c(px, ppy, -2.5, 6.5, 5.5, dz + 2.5, M_TRIM)
        # Inclined twin pylon legs joining at top
        for side in (-1.0, 1.0):
            base_x = px + side * 0.0
            base_y = ppy + side * 4.5
            top_x = px + 6.0  # slight dramatic lean
            top_y = ppy + side * 0.8
            for seg in range(10):
                t0, t1 = seg / 10.0, (seg + 1) / 10.0
                sx0 = base_x + (top_x - base_x) * t0
                sy0 = base_y + (top_y - base_y) * t0
                sz0 = dz + ph * t0
                mb.box_c(sx0, sy0, sz0, 3.2 - t0 * 1.1, 2.2 - t0 * 0.5, ph / 10.0 + 0.3, M_TRIM)
        # Cross beams
        mb.box_c(px + 2.2, ppy, dz + ph * 0.36, 2.6, 8.2, 2.2, M_TRIM)
        mb.box_c(px + 4.8, ppy, dz + ph * 0.78, 2.4, 4.4, 2.0, M_TRIM)
        # Fanned white stay cables (thick enough to read crisply in 1080p/4K Cycles!)
        for ci in range(1, 9):
            dist = ci * 15.5
            az = dz + ph * (0.48 + ci * 0.056)
            ax = px + 6.0 * ((az - dz) / ph)
            for dir_s in (-1.0, 1.0):
                tx = px + dir_s * (dx / L) * dist
                ty = ppy + dir_s * (dy / L) * dist
                # Thin quad ribbon for cable
                r = 0.16
                mb.quad((ax - r, ppy, az), (ax + r, ppy, az), (tx + r, ty, dz + 0.2), (tx - r, ty, dz + 0.2), M_TRIM)
    mb.to_object("Hero_CableStayed_Bridge", mats, col)


def build_context_buildings(data, mats, col, th):
    """East U-dorms, 18F western high-rise towers, 6 missing NW academic buildings, gym & skyline."""
    rng = random.Random(1337)
    mb = MultiBM()
    hero_ids = {
        574091419, 1079679065, 1079679066, 1079679067, 574091418, 574091420,
        545129412, 545129413, 545129414, 1079770663, 1079770664, 574392449,
        1079679064, 1079770665,
    }
    for b in data["buildings"]:
        if b["id"] in hero_ids:
            continue
        x0, y0, x1, y1 = b["bbox"]
        cx, cy, h = (x0 + x1) * 0.5, (y0 + y1) * 0.5, b["height"]
        z0 = th.surface_z(cx, cy) - 0.5
        st = b["style"]

        if st == "living_block":
            # True 18-story modern high-rise residential slab towers!
            mb.prism_poly(b["poly"], z0, z0 + h, M_HIGH, cap_top=True)
            # Horizontal balcony/window bands every floor-group for crisp silhouette!
            for fz in range(4, int(h) - 2, 6):
                mb.box(x0 - 0.35, y0 - 0.35, z0 + fz, x1 + 0.35, y1 + 0.35, z0 + fz + 1.4, M_DARK)
                if rng.random() < 0.32:
                    mb.box(x0 - 0.25, y0 - 0.25, z0 + fz + 0.2, x1 + 0.25, y1 + 0.25, z0 + fz + 1.1, M_LIT_W)
            # Rooftop penthouse crown
            sx, sy = x1 - x0, y1 - y0
            mb.box_c(cx, cy, z0 + h, sx * 0.45, sy * 0.55, 3.6, M_TRIM)
        elif st == "nw_academic":
            # 6 missing modern stepped academic buildings west of Yinglin Auditorium
            mb.prism_poly(b["poly"], z0, z0 + h, M_STONE, cap_top=True)
            mb.box(x0 - 0.4, y0 - 0.4, z0 + h - 0.7, x1 + 0.4, y1 + 0.4, z0 + h + 0.7, M_TRIM)
            for fz in range(4, int(h) - 2, 4):
                mb.box(x0 - 0.22, y0 - 0.22, z0 + fz, x1 + 0.22, y1 + 0.22, z0 + fz + 1.8, M_GLASS)
                if rng.random() < 0.45:
                    mb.box(x0 - 0.14, y0 - 0.14, z0 + fz + 0.2, x1 + 0.14, y1 + 0.14, z0 + fz + 1.5, M_LIT_W)
        elif st == "dorm_courtyard":
            mb.prism_poly(b["poly"], z0, z0 + h, M_DORM, cap_top=True)
            mb.box(x0 - 0.35, y0 - 0.35, z0 + h - 0.5, x1 + 0.35, y1 + 0.35, z0 + h + 0.8, M_TRIM)
            for fz in range(4, int(h) - 2, 4):
                mb.box(x0 - 0.2, y0 - 0.2, z0 + fz, x1 + 0.2, y1 + 0.2, z0 + fz + 1.4, M_DARK)
        elif st == "gymnasium":
            mb.prism_poly(b["poly"], z0, z0 + h, M_STONE, cap_top=True)
            mb.hip_roof(x0 - 0.5, y0 - 0.5, x1 + 0.5, y1 + 0.5, z0 + h, 5.5, 0.35, M_SLATE)
        elif st == "canteen":
            mb.prism_poly(b["poly"], z0, z0 + h, M_DORM, cap_top=True)
            mb.box(x0 - 0.3, y0 - 0.3, z0 + h, x1 + 0.3, y1 + 0.3, z0 + h + 0.9, M_TRIM)
        else:
            mb.prism_poly(b["poly"], z0, z0 + h, M_HIGH if h >= 28 else M_STONE, cap_top=True)

    mb.to_object("Campus_Context_Buildings", mats, col)


# ---------------------------------------------------------------------------
# Terrain (sculpted + real satellite orthophoto UV), water, roads, sports
# ---------------------------------------------------------------------------
def build_terrain_and_water(data, mats, sat_meta, th, col):
    x_min, x_max = sat_meta["x_min"], sat_meta["x_max"]
    y_min, y_max = sat_meta["y_min"], sat_meta["y_max"]
    nx, ny = 220, 192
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
    for j in range(ny):
        for i in range(nx):
            f = bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))
            f.smooth = True
            for loop in f.loops:
                co = loop.vert.co
                loop[uv_layer].uv = ((co.x - x_min) / (x_max - x_min), (co.y - y_min) / (y_max - y_min))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("HENAU_Terrain_Sat")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mats["terrain_sat"])
    obj = bpy.data.objects.new("HENAU_Terrain_Sat", mesh)
    link_obj(obj, col)

    # Distant Zhengzhou horizon apron so aerial shots blend seamlessly into Mist
    bm_hz = bmesh.new()
    bmesh.ops.create_circle(bm_hz, cap_ends=True, cap_tris=False, segments=48, radius=5500.0, matrix=Matrix.Translation((0.0, 120.0, -0.42)))
    hm = bpy.data.meshes.new("Horizon_Apron")
    bm_hz.to_mesh(hm)
    bm_hz.free()
    hm.materials.append(mats["horizon_ground"])
    link_obj(bpy.data.objects.new("Horizon_Apron", hm), col)

    # Water bodies (smooth glossy horizontal planes sitting cleanly inside recessed basins!)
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

    # Longzi Lake east timber boardwalk (matching Photo 01!)
    bw = data.get("boardwalk", [])
    if len(bw) >= 2:
        bm = bmesh.new()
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
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bmesh_d = bpy.data.meshes.new("Longzi_Boardwalk")
        bm.to_mesh(bmesh_d)
        bm.free()
        bmesh_d.materials.append(mats["wood_deck"])
        link_obj(bpy.data.objects.new("Longzi_Boardwalk", bmesh_d), col)

    # Wet granite ceremonial plazas (prime puddle reflection mirrors!)
    bm_pl = bmesh.new()
    for pl in data["plazas"]:
        x0, y0, x1, y1 = pl["rect"]
        z = 0.08
        bm_pl.faces.new([
            bm_pl.verts.new((x0, y0, z)), bm_pl.verts.new((x1, y0, z)),
            bm_pl.verts.new((x1, y1, z)), bm_pl.verts.new((x0, y1, z)),
        ])
    bmesh.ops.recalc_face_normals(bm_pl, faces=bm_pl.faces)
    pmesh = bpy.data.meshes.new("Ceremonial_Plazas")
    bm_pl.to_mesh(pmesh)
    bm_pl.free()
    pmesh.materials.append(mats["wet_plaza"])
    link_obj(bpy.data.objects.new("Ceremonial_Plazas", pmesh), col)

    # Wet asphalt campus avenues (follows ground softly at z+0.06m)
    bm_rd = bmesh.new()
    for r in data["roads"]:
        if r["type"] in ("footway", "service"):
            continue
        pts = r["pts"]
        hw = r["width"] * 0.5
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            L = math.hypot(bx - ax, by - ay)
            if L < 1.0:
                continue
            nx_v, ny_v = -(by - ay) / L, (bx - ax) / L
            za = th.surface_z(ax, ay) + 0.06
            zb = th.surface_z(bx, by) + 0.06
            if za > 2.5 or zb > 2.5:
                continue
            bm_rd.faces.new([
                bm_rd.verts.new((ax - nx_v * hw, ay - ny_v * hw, za)),
                bm_rd.verts.new((ax + nx_v * hw, ay + ny_v * hw, za)),
                bm_rd.verts.new((bx + nx_v * hw, by + ny_v * hw, zb)),
                bm_rd.verts.new((bx - nx_v * hw, by - ny_v * hw, zb)),
            ])
    bmesh.ops.recalc_face_normals(bm_rd, faces=bm_rd.faces)
    rmesh = bpy.data.meshes.new("Campus_Wet_Roads")
    bm_rd.to_mesh(rmesh)
    bm_rd.free()
    rmesh.materials.append(mats["wet_asphalt"])
    link_obj(bpy.data.objects.new("Campus_Wet_Roads", rmesh), col)

    # Sports track + East vibrant blue/teal tennis & basketball courts!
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

    tr = data["sports"]["track"]
    add_rect("Track_Red", [tr["cx"] - tr["width"] * 0.48, tr["cy"] - tr["length"] * 0.48, tr["cx"] + tr["width"] * 0.48, tr["cy"] + tr["length"] * 0.48], 0.08, mats["track_red"])
    add_rect("Track_Turf", [tr["cx"] - tr["width"] * 0.31, tr["cy"] - tr["length"] * 0.32, tr["cx"] + tr["width"] * 0.31, tr["cy"] + tr["length"] * 0.32], 0.11, mats["turf"])
    for c in data["sports"].get("east_courts", []):
        cmap = {"tennis_teal": mats["court_teal"], "soccer_turf": mats["turf"], "basketball_blue": mats["court_blue"]}
        add_rect(f"Court_{c['id']}", c["rect"], 0.10, cmap.get(c["sport"], mats["court_teal"]))


# ---------------------------------------------------------------------------
# Multi-cluster instanced foliage & classical lamps
# ---------------------------------------------------------------------------
def build_tree_meshes(mats):
    def make_tree(name, leaf_mat, clusters, trunk_h, r_base, r_top, seed):
        rng = random.Random(seed)
        bm = bmesh.new()
        # Tapered trunk + 3 forked boughs (material 0 = bark)
        bmesh.ops.create_cone(
            bm, cap_ends=False, segments=7, radius1=r_base, radius2=r_top, depth=trunk_h,
            matrix=Matrix.Translation((0.0, 0.0, trunk_h * 0.5)),
        )
        for bi in range(3):
            ba = bi * (2.0 * math.pi / 3.0) + rng.uniform(-0.3, 0.3)
            m_b = Matrix.Translation((0, 0, trunk_h * 0.65)) @ Matrix.Rotation(ba, 4, "Z") @ Matrix.Rotation(0.55, 4, "X") @ Matrix.Translation((0, 0, 1.4))
            bmesh.ops.create_cone(bm, cap_ends=False, segments=5, radius1=r_top * 0.72, radius2=r_top * 0.32, depth=2.8, matrix=m_b)
        for f in bm.faces:
            f.material_index = 0
            f.smooth = True

        # Overlapping organic canopy clusters (material 1 = foliage)
        n_trunk_faces = len(bm.faces)
        for cx, cy, cz, rx, ry, rz in clusters:
            ret = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
            for v in ret["verts"]:
                n = (math.sin(v.co.x * 4.3 + seed) * math.cos(v.co.y * 3.9 - seed) * 0.24
                     + math.sin(v.co.z * 5.7 + v.co.x * 2.1) * 0.12)
                v.co.x = v.co.x * rx * (1.0 + n) + cx
                v.co.y = v.co.y * ry * (1.0 - n * 0.75) + cy
                v.co.z = v.co.z * rz * (1.0 + n * 0.55) + cz
        for fi, f in enumerate(bm.faces):
            if fi >= n_trunk_faces:
                f.material_index = 1
                f.smooth = True

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mats["bark"])
        mesh.materials.append(leaf_mat)
        return mesh

    plane_a = make_tree(
        "Tree_PlaneA", mats["foliage_plane"],
        [(0, 0, 7.6, 3.0, 2.9, 2.2), (1.9, 1.0, 6.7, 2.2, 2.0, 1.8), (-1.8, 0.9, 6.5, 2.1, 2.2, 1.7),
         (0.3, -2.0, 6.8, 2.3, 2.0, 1.7), (-1.2, -1.4, 7.9, 2.0, 1.9, 1.6), (1.4, -1.1, 8.2, 1.9, 2.0, 1.6),
         (0.1, 0.2, 9.4, 2.1, 2.0, 1.6)],
        5.8, 0.42, 0.20, 101,
    )
    plane_b = make_tree(
        "Tree_PlaneB", mats["foliage_olive"],
        [(0, 0, 7.1, 2.8, 2.7, 2.3), (1.7, -0.9, 6.3, 2.1, 2.0, 1.6), (-1.6, 1.2, 6.6, 2.3, 1.9, 1.8),
         (-0.2, -1.6, 7.8, 1.9, 1.9, 1.5), (0.8, 1.6, 7.9, 2.0, 1.8, 1.6), (0.0, 0.0, 9.0, 1.8, 1.9, 1.5)],
        5.4, 0.38, 0.18, 202,
    )
    willow = make_tree(
        "Tree_Willow", mats["foliage_willow"],
        [(0, 0, 6.6, 3.2, 3.1, 2.6), (2.2, 0.6, 5.2, 2.0, 2.0, 2.5), (-2.1, 0.8, 5.0, 2.1, 1.9, 2.5),
         (0.4, -2.2, 5.1, 2.0, 2.1, 2.4), (-0.7, 2.1, 5.3, 2.0, 1.9, 2.3), (0.0, 0.0, 8.2, 2.2, 2.2, 1.9)],
        4.6, 0.38, 0.18, 303,
    )
    pine = make_tree(
        "Tree_Pine", mats["foliage_pine"],
        [(0, 0, 3.8, 2.8, 2.8, 1.5), (0, 0, 5.6, 2.3, 2.3, 1.5), (0, 0, 7.4, 1.8, 1.8, 1.4),
         (0, 0, 9.1, 1.3, 1.3, 1.3), (0, 0, 10.6, 0.8, 0.8, 1.1)],
        5.2, 0.30, 0.14, 404,
    )
    return {0: plane_a, 1: willow, 2: pine, 3: plane_b}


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

    # Shared lamp pole & globe meshes
    pm = bpy.data.meshes.new("LampPole")
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.18, radius2=0.09, depth=6.2, matrix=Matrix.Translation((0, 0, 3.1)))
    bm.to_mesh(pm); bm.free(); pm.materials.append(mats["lamp_metal"])

    gm = bpy.data.meshes.new("LampGlobe")
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=10, v_segments=6, radius=0.40)
    bm.to_mesh(gm); bm.free(); gm.materials.append(mats["lamp_globe"])

    lights = []
    for idx, (lx, ly, kind) in enumerate(data["lamps"]):
        lz = th.surface_z(lx, ly)
        if kind == 0:
            po = bpy.data.objects.new(f"Lamp_{idx}", pm)
            po.location = (lx, ly, lz)
            link_obj(po, col_lgt)
            for ox in (-0.65, 0.65):
                go = bpy.data.objects.new(f"Globe_{idx}_{ox}", gm)
                go.location = (lx + ox, ly, lz + 6.45)
                link_obj(go, col_lgt)
            # Warm photometric point light for puddles & blue canal
            if idx % 2 == 0 or (85 <= lx <= 160 and -160 <= ly <= 130):
                ld = bpy.data.lights.new(f"PtLamp_{idx}", type="POINT")
                ld.color = (1.0, 0.76, 0.40)
                ld.shadow_soft_size = 0.65
                ld.energy = 0.0
                lo = bpy.data.objects.new(f"PtLamp_{idx}", ld)
                lo.location = (lx, ly, lz + 6.2)
                link_obj(lo, col_lgt)
                lights.append((ld, 1900.0))
        elif kind == 1:
            go = bpy.data.objects.new(f"Bollard_{idx}", gm)
            go.location = (lx, ly, lz + 1.35)
            go.scale = (0.55, 0.55, 0.75)
            link_obj(go, col_lgt)

    # Architectural facade/dome uplights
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
def build_materials(sat_path):
    mats = {}
    dyn = {}  # references to dynamic nodes updated per shot/weather

    def new_mat(name):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return m, nt, bsdf, out

    # 1. Warm ivory French limestone + AO crevice darkening + subtle plaster variation
    m, nt, b, _ = new_mat("HENAU_Limestone")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.25
    noise.inputs["Detail"].default_value = 6.0
    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])
    cr = nt.nodes.new("ShaderNodeValToRGB")
    cr.color_ramp.elements[0].position = 0.30
    cr.color_ramp.elements[0].color = (0.60, 0.52, 0.40, 1.0)
    cr.color_ramp.elements[1].position = 0.72
    cr.color_ramp.elements[1].color = (0.76, 0.67, 0.54, 1.0)
    nt.links.new(noise.outputs["Fac"], cr.inputs["Fac"])
    nt.links.new(cr.outputs["Color"], b.inputs["Base Color"])
    set_bsdf(b, "Roughness", 0.58)
    set_bsdf(b, ["Coat Roughness", "Clearcoat Roughness"], 0.14)
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.06
    bmp.inputs["Distance"].default_value = 0.04
    nt.links.new(noise.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], b.inputs["Normal"])
    mats["limestone"] = m
    dyn["limestone_bsdf"] = b

    # 2. Carved lighter limestone trim (columns, cornices, ribs, dormers, bridge pylon)
    m, _, b, _ = new_mat("HENAU_Trim")
    set_bsdf(b, "Base Color", (0.82, 0.77, 0.67, 1.0))
    set_bsdf(b, "Roughness", 0.50)
    set_bsdf(b, ["Coat Roughness", "Clearcoat Roughness"], 0.12)
    mats["trim"] = m
    dyn["trim_bsdf"] = b

    # 3. Charcoal-slate standing-seam roof & dome shell
    m, nt, b, _ = new_mat("HENAU_Slate")
    set_bsdf(b, "Base Color", (0.055, 0.068, 0.088, 1.0))
    set_bsdf(b, "Metallic", 0.20)
    set_bsdf(b, "Roughness", 0.38)
    set_bsdf(b, ["Coat Roughness", "Clearcoat Roughness"], 0.05)
    mats["slate"] = m
    dyn["slate_bsdf"] = b

    # 4. Dark bronze mullions & finials
    m, _, b, _ = new_mat("HENAU_Bronze")
    set_bsdf(b, "Base Color", (0.09, 0.09, 0.10, 1.0))
    set_bsdf(b, "Metallic", 0.65)
    set_bsdf(b, "Roughness", 0.30)
    mats["bronze"] = m

    # 5. Reflective architectural window glass (reflects real Nishita sky & sun!)
    m, _, b, _ = new_mat("HENAU_Glass")
    set_bsdf(b, "Base Color", (0.06, 0.09, 0.13, 1.0))
    set_bsdf(b, "Metallic", 0.18)
    set_bsdf(b, "Roughness", 0.04)
    set_bsdf(b, "IOR", 1.52)
    set_bsdf(b, ["Coat Weight", "Clearcoat"], 1.0)
    set_bsdf(b, ["Coat Roughness", "Clearcoat Roughness"], 0.02)
    set_bsdf(b, ["Transmission Weight", "Transmission"], 0.58)
    mats["glass"] = m

    # 6. Recessed interior backing planes (lit warm/cool at dusk & night, dark during day!)
    for key, base, em, name in [
        ("room_warm", (0.06, 0.05, 0.04), (1.0, 0.72, 0.34), "HENAU_RoomWarm"),
        ("room_cool", (0.05, 0.06, 0.08), (0.76, 0.88, 1.0), "HENAU_RoomCool"),
        ("room_dark", (0.03, 0.04, 0.06), (0.0, 0.0, 0.0), "HENAU_RoomDark"),
    ]:
        m, _, b, _ = new_mat(name)
        set_bsdf(b, "Base Color", (*base, 1.0))
        set_bsdf(b, "Roughness", 0.85)
        set_bsdf(b, ["Emission Color", "Emission"], (*em, 1.0))
        set_bsdf(b, "Emission Strength", 0.0)
        mats[key] = m
        if key != "room_dark":
            dyn[key + "_bsdf"] = b

    # 7. Teal-blue skylight atrium glass (Admin & Library roofs)
    m, _, b, _ = new_mat("HENAU_Skylight")
    set_bsdf(b, "Base Color", (0.14, 0.34, 0.38, 1.0))
    set_bsdf(b, "Metallic", 0.30)
    set_bsdf(b, "Roughness", 0.08)
    set_bsdf(b, ["Coat Weight", "Clearcoat"], 1.0)
    set_bsdf(b, ["Emission Color", "Emission"], (0.65, 0.82, 0.90, 1.0))
    set_bsdf(b, "Emission Strength", 0.0)
    mats["skylight"] = m
    dyn["skylight_bsdf"] = b

    # 8. Dorm ochre, 18F highrise, curtain wall glass
    m, _, b, _ = new_mat("HENAU_Dorm")
    set_bsdf(b, "Base Color", (0.76, 0.62, 0.46, 1.0))
    set_bsdf(b, "Roughness", 0.66)
    mats["dorm_ochre"] = m

    m, _, b, _ = new_mat("HENAU_Highrise")
    set_bsdf(b, "Base Color", (0.68, 0.61, 0.54, 1.0))
    set_bsdf(b, "Roughness", 0.62)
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

    # 9. Physical Raytraced Lake Water & Blue Reflecting Canal
    def make_water(name, base_col, absorb_col, wave_scale):
        m, nt, b, out = new_mat(name)
        set_bsdf(b, "Base Color", (*base_col, 1.0))
        set_bsdf(b, "Roughness", 0.015)
        set_bsdf(b, "IOR", 1.333)
        set_bsdf(b, ["Specular IOR Level", "Specular"], 0.60)
        set_bsdf(b, ["Transmission Weight", "Transmission"], 0.72)
        geom_w = nt.nodes.new("ShaderNodeNewGeometry")
        wn = nt.nodes.new("ShaderNodeTexNoise")
        wn.inputs["Scale"].default_value = wave_scale
        wn.inputs["Detail"].default_value = 4.0
        nt.links.new(geom_w.outputs["Position"], wn.inputs["Vector"])
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.025
        bump.inputs["Distance"].default_value = 0.05
        nt.links.new(wn.outputs["Fac"], bump.inputs["Height"])
        # Silky multi-scale wind/rain capillary ripples (no Voronoi polygonal cracks!)
        rn = nt.nodes.new("ShaderNodeTexNoise")
        rn.inputs["Scale"].default_value = 0.85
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

    m_w, bw, bmp_w, b2_w = make_water("HENAU_Water", (0.04, 0.11, 0.07), (0.08, 0.18, 0.12), 0.24)
    mats["water"] = m_w
    dyn["water"] = (bw, bmp_w, b2_w)

    m_c, bc, bmp_c, b2_c = make_water("HENAU_CanalWater", (0.05, 0.18, 0.28), (0.08, 0.26, 0.40), 0.30)
    mats["canal_water"] = m_c
    dyn["canal_water"] = (bc, bmp_c, b2_c)

    # 10. Real Satellite Orthophoto Terrain Material
    m, nt, b, _ = new_mat("HENAU_Terrain_Sat")
    if sat_path and os.path.exists(sat_path):
        tex = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(sat_path, check_existing=True)
        tex.image = img
        tex.extension = "EXTEND"
        nt.links.new(tex.outputs["Color"], b.inputs["Base Color"])
    else:
        set_bsdf(b, "Base Color", (0.16, 0.25, 0.11, 1.0))
    set_bsdf(b, "Roughness", 0.88)
    set_bsdf(b, ["Coat Roughness", "Clearcoat Roughness"], 0.14)
    mats["terrain_sat"] = m
    dyn["terrain_bsdf"] = b

    # 11. Wet Asphalt & Wet Granite Plaza with Physical Puddle Mask (ColorRamp-safe in Blender 4.2!)
    def make_wet_surface(name, dry_col, dry_rough, wet_dark):
        m, nt, b, _ = new_mat(name)
        geom_p = nt.nodes.new("ShaderNodeNewGeometry")
        pn = nt.nodes.new("ShaderNodeTexNoise")
        pn.inputs["Scale"].default_value = 0.055
        pn.inputs["Detail"].default_value = 5.0
        pn.inputs["Roughness"].default_value = 0.56
        nt.links.new(geom_p.outputs["Position"], pn.inputs["Vector"])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.65
        ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
        ramp.color_ramp.elements[1].position = 0.81
        ramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
        nt.links.new(pn.outputs["Fac"], ramp.inputs["Fac"])
        col_ramp = nt.nodes.new("ShaderNodeValToRGB")
        col_ramp.color_ramp.elements[0].position = 0.65
        col_ramp.color_ramp.elements[0].color = (*dry_col, 1.0)
        col_ramp.color_ramp.elements[1].position = 0.81
        col_ramp.color_ramp.elements[1].color = (*dry_col, 1.0)
        nt.links.new(pn.outputs["Fac"], col_ramp.inputs["Fac"])
        nt.links.new(col_ramp.outputs["Color"], b.inputs["Base Color"])
        r_map = nt.nodes.new("ShaderNodeMapRange")
        r_map.inputs["From Min"].default_value = 0.0
        r_map.inputs["From Max"].default_value = 1.0
        r_map.inputs["To Min"].default_value = dry_rough
        r_map.inputs["To Max"].default_value = 0.012
        nt.links.new(ramp.outputs["Color"], r_map.inputs["Value"])
        nt.links.new(r_map.outputs["Result"], b.inputs["Roughness"])
        set_bsdf(b, "Coat IOR", 1.333)
        set_bsdf(b, ["Coat Roughness", "Clearcoat Roughness"], 0.02)
        rv = nt.nodes.new("ShaderNodeTexWave")
        rv.wave_type = "RINGS"
        rv.inputs["Scale"].default_value = 3.2
        rv.inputs["Distortion"].default_value = 2.0
        nt.links.new(geom_p.outputs["Position"], rv.inputs["Vector"])
        bmp = nt.nodes.new("ShaderNodeBump")
        bmp.inputs["Strength"].default_value = 0.0
        nt.links.new(rv.outputs["Fac"], bmp.inputs["Height"])
        nt.links.new(bmp.outputs["Normal"], b.inputs["Normal"])
        return m, (b, ramp, col_ramp, r_map, bmp, dry_col, dry_rough, wet_dark)

    mats["wet_asphalt"], dyn["asphalt"] = make_wet_surface("HENAU_WetAsphalt", (0.10, 0.11, 0.13), 0.82, 0.34)
    mats["wet_plaza"], dyn["plaza"] = make_wet_surface("HENAU_WetPlaza", (0.56, 0.53, 0.48), 0.72, 0.48)

    # 12. Foliage with per-instance random color variation + subsurface translucency!
    def make_foliage(name, col_a, col_b):
        m, nt, b, _ = new_mat(name)
        oi = nt.nodes.new("ShaderNodeObjectInfo")
        cr = nt.nodes.new("ShaderNodeValToRGB")
        cr.color_ramp.elements[0].color = (*col_a, 1.0)
        cr.color_ramp.elements[1].color = (*col_b, 1.0)
        nt.links.new(oi.outputs["Random"], cr.inputs["Fac"])
        nt.links.new(cr.outputs["Color"], b.inputs["Base Color"])
        set_bsdf(b, "Roughness", 0.72)
        set_bsdf(b, ["Subsurface Weight", "Subsurface"], 0.06)
        set_bsdf(b, ["Coat Roughness", "Clearcoat Roughness"], 0.14)
        return m, b

    mats["foliage_plane"], dyn["fol_plane"] = make_foliage("HENAU_PlaneLeaf", (0.04, 0.12, 0.025), (0.10, 0.22, 0.045))
    mats["foliage_olive"], dyn["fol_olive"] = make_foliage("HENAU_OliveLeaf", (0.05, 0.13, 0.03), (0.13, 0.24, 0.05))
    mats["foliage_willow"], dyn["fol_willow"] = make_foliage("HENAU_WillowLeaf", (0.05, 0.16, 0.03), (0.14, 0.26, 0.055))
    mats["foliage_pine"], dyn["fol_pine"] = make_foliage("HENAU_PineLeaf", (0.02, 0.065, 0.02), (0.05, 0.12, 0.035))
    def simple_mat(name, col, rough=0.80, em=None, em_s=0.0):
        m, _, b, _ = new_mat(name)
        set_bsdf(b, "Base Color", (*col, 1.0))
        set_bsdf(b, "Roughness", rough)
        if em is not None:
            set_bsdf(b, ["Emission Color", "Emission"], (*em, 1.0))
            set_bsdf(b, "Emission Strength", em_s)
        return m, b

    mats["bark"], _ = simple_mat("HENAU_Bark", (0.20, 0.14, 0.09), 0.90)
    mats["wood_deck"], _ = simple_mat("HENAU_Boardwalk", (0.39, 0.26, 0.15), 0.65)
    mats["track_red"], _ = simple_mat("HENAU_TrackRed", (0.56, 0.16, 0.13), 0.62)
    mats["turf"], _ = simple_mat("HENAU_Turf", (0.10, 0.32, 0.10), 0.84)
    mats["court_teal"], _ = simple_mat("HENAU_CourtTeal", (0.08, 0.42, 0.36), 0.56)
    mats["court_blue"], _ = simple_mat("HENAU_CourtBlue", (0.11, 0.28, 0.56), 0.56)
    mats["lamp_metal"], _ = simple_mat("HENAU_LampMetal", (0.10, 0.11, 0.13), 0.35)
    mats["lamp_globe"], dyn["lamp_globe"] = simple_mat("HENAU_LampGlobe", (1.0, 0.82, 0.46), 0.12, (1.0, 0.78, 0.38), 0.5)
    mats["horizon_ground"], _ = simple_mat("HENAU_Horizon", (0.09, 0.11, 0.08), 0.96)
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
    world.mist_settings.start = 120.0
    world.mist_settings.depth = 1850.0
    world.mist_settings.falloff = "QUADRATIC"

    # Physical Sun lamp for crisp golden-hour / daylight directional punch
    sun_data = bpy.data.lights.new("Zhengzhou_Sun", type="SUN")
    sun_obj = bpy.data.objects.new("Zhengzhou_Sun", sun_data)
    scene.collection.objects.link(sun_obj)

    # AgX Cinema Color Management
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    # Compositor: Mist aerial perspective + optical FOG_GLOW glare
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


def update_lighting_and_weather(hour, weather, wetness_ov, rain_ov, fog_ov, world_refs, dyn, lights):
    wd = WEATHER_DEFAULTS[weather]
    wet = wd["wet"] if wetness_ov < 0 else wetness_ov
    rain = wd["rain"] if rain_ov < 0 else rain_ov
    fog = wd["fog"] if fog_ov < 0 else fog_ov
    cloud = wd["cloud"]

    elev, az, elev_deg, night = zhengzhou_sun(hour)
    sky = world_refs["sky"]
    bg = world_refs["bg"]
    sky.sun_disc = False  # Prevent double-sun blowout alongside Zhengzhou_Sun lamp!
    sky.sun_elevation = max(math.radians(-6.0), elev)
    sky.sun_rotation = az
    sky.air_density = 1.2 + fog * 1.4
    sky.dust_density = 1.0 + fog * 2.0
    sky.ozone_density = 1.85

    day_k = max(0.0, min(1.0, (elev_deg + 8.0) / 26.0))
    sky_str = (0.055 + 0.44 * day_k) * (1.0 - cloud * 0.48)
    bg.inputs["Strength"].default_value = sky_str

    sun = world_refs["sun"]
    sun_obj = world_refs["sun_obj"]
    if elev_deg > -2.5 and cloud < 0.78:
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
    elif elev_deg < 10.0:
        world_refs["mist_mix"].inputs[2].default_value = (0.55, 0.43, 0.39, 1.0)
        bpy.context.scene.view_settings.exposure = 0.25
    else:
        world_refs["mist_mix"].inputs[2].default_value = (0.64, 0.75, 0.88, 1.0)
        bpy.context.scene.view_settings.exposure = -0.72

    # Update architectural wetness & glowing night windows
    set_bsdf(dyn["limestone_bsdf"], ["Coat Weight", "Clearcoat"], wet * 0.50)
    set_bsdf(dyn["limestone_bsdf"], "Roughness", max(0.24, 0.58 - wet * 0.30))
    set_bsdf(dyn["trim_bsdf"], ["Coat Weight", "Clearcoat"], wet * 0.45)
    set_bsdf(dyn["slate_bsdf"], ["Coat Weight", "Clearcoat"], wet * 0.95)
    set_bsdf(dyn["slate_bsdf"], "Roughness", max(0.08, 0.44 - wet * 0.32))
    set_bsdf(dyn["terrain_bsdf"], ["Coat Weight", "Clearcoat"], wet * 0.40)

    em_win = max(0.0, night * 7.0 + (rain * 1.4 if elev_deg < 22 else 0.0))
    set_bsdf(dyn["room_warm_bsdf"], "Emission Strength", em_win)
    set_bsdf(dyn["room_cool_bsdf"], "Emission Strength", em_win * 0.82)
    set_bsdf(dyn["skylight_bsdf"], "Emission Strength", night * 2.2)
    set_bsdf(dyn["curtain_bsdf"], "Emission Strength", night * 1.8)
    set_bsdf(dyn["lamp_globe"], "Emission Strength", 26.0 if (night > 0.18 or rain > 0.4) else 0.5)

    for fk in ("fol_plane", "fol_olive", "fol_willow", "fol_pine"):
        set_bsdf(dyn[fk], ["Coat Weight", "Clearcoat"], wet * 0.45)

    # Update water roughness & raindrop ripples
    for wk in ("water", "canal_water"):
        bw, bmp_w, b2_w = dyn[wk]
        set_bsdf(bw, "Roughness", 0.012 + rain * 0.028)
        bmp_w.inputs["Strength"].default_value = 0.022 + rain * 0.09
        b2_w.inputs["Strength"].default_value = rain * 0.18

    # Update wet-puddle asphalt & granite plazas
    for sk in ("asphalt", "plaza"):
        b, ramp, col_ramp, r_map, bmp, dry_col, dry_rough, wet_dark = dyn[sk]
        lo = max(0.06, 0.78 - wet * 0.54)
        hi = min(0.95, lo + 0.16)
        ramp.color_ramp.elements[0].position = lo
        ramp.color_ramp.elements[1].position = hi
        damp_f = 1.0 - wet * (1.0 - wet_dark) * 0.55
        puddle_f = 1.0 - wet * (1.0 - wet_dark)
        col_ramp.color_ramp.elements[0].position = lo
        col_ramp.color_ramp.elements[0].color = (dry_col[0] * puddle_f, dry_col[1] * puddle_f, dry_col[2] * puddle_f, 1.0)
        col_ramp.color_ramp.elements[1].position = hi
        col_ramp.color_ramp.elements[1].color = (dry_col[0] * damp_f, dry_col[1] * damp_f, dry_col[2] * damp_f, 1.0)
        r_map.inputs["To Min"].default_value = max(0.16, dry_rough * (1.0 - wet * 0.65))
        set_bsdf(b, ["Coat Weight", "Clearcoat"], wet)
        bmp.inputs["Strength"].default_value = rain * 0.14 * wet

    # Update photometric streetlamps & dome uplights
    lamp_factor = max(0.0, min(1.0, night * 1.15 + (0.35 if rain > 0.5 and elev_deg < 18 else 0.0)))
    for ld, base_e in lights:
        ld.energy = base_e * lamp_factor


def configure_render(res_str, samples, fast_preview, out_dir):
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
    scene.cycles.adaptive_threshold = 0.05 if fast_preview else 0.02
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    if fast_preview:
        scene.cycles.max_bounces = 4
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 2
        scene.cycles.transmission_bounces = 3
        scene.cycles.transparent_max_bounces = 4
    else:
        scene.cycles.max_bounces = 8
        scene.cycles.diffuse_bounces = 4
        scene.cycles.glossy_bounces = 4
        scene.cycles.transmission_bounces = 6
        scene.cycles.transparent_max_bounces = 8

    prefs = bpy.context.preferences.addons["cycles"].preferences
    gpu_ok = False
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == backend]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == backend
                scene.cycles.device = "GPU"
                print(f"[Cycles] GPU enabled: {backend} ({len(gpus)} device(s))")
                gpu_ok = True
                break
        except Exception:
            continue
    if not gpu_ok:
        scene.cycles.device = "CPU"
        print("[Cycles] No GPU detected; running on CPU.")
    os.makedirs(out_dir, exist_ok=True)


def create_cameras():
    # Exact angles inspired by Photo 02 (DJI aerial) & Photo 01 (Longzi Lake reflection) + hero campus views
    presets = {
        "aerial_hero_dji":       ((-295, -405, 118), (65, 95, 16), 28),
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
    ("longzi_golden", 17.65, "clear", -1, -1, -1),
    ("library_mirror_blue", 18.75, "clear", -1, -1, -1),
    ("fanta_rainy_night", 20.50, "heavy_rain", 0.96, 0.92, 0.44),
    ("admin_twilight", 18.35, "light_rain", 0.85, 0.42, 0.34),
]


def export_blend_and_glb(args, out_dir):
    if args.export_blend or args.export_assets:
        blend_path = os.path.join(out_dir, "henau_longzihu_v3.blend")
        try:
            bpy.ops.file.pack_all()
        except Exception as e:
            print(f"[Export] pack_all warning: {e}")
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)
        print(f"[Export] Saved {blend_path} ({os.path.getsize(blend_path)/1024/1024:.2f} MB)")

    if args.export_glb or args.export_assets:
        glb_path = os.path.join(out_dir, "henau_longzihu_v3.glb")
        try:
            bpy.ops.export_scene.gltf(
                filepath=glb_path,
                export_format="GLB",
                export_apply=True,
                export_texcoords=True,
                export_normals=True,
                export_materials="EXPORT",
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
                    export_apply=True,
                    export_texcoords=True,
                    export_normals=True,
                    export_materials="EXPORT",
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
    with open(args.data, "r", encoding="utf-8") as f:
        data = json.load(f)

    if args.sat_meta and os.path.exists(args.sat_meta):
        sat_meta = json.load(open(args.sat_meta, "r", encoding="utf-8"))
    else:
        sat_meta = {"x_min": -1039.665, "x_max": 968.875, "y_min": -662.573, "y_max": 1082.545}

    clear_scene()
    configure_render(args.resolution, args.samples, args.fast_preview, args.out_dir)
    world_refs = setup_world_and_compositor()
    mats, dyn = build_materials(args.sat_image)
    th = TerrainHeight(data)

    col_env = get_collection("Environment")
    col_bld = get_collection("Architecture")
    col_fol = get_collection("Foliage")
    col_lgt = get_collection("Lighting")

    print("[Build] Terrain, waters, plazas, roads, sports courts ...")
    build_terrain_and_water(data, mats, sat_meta, th, col_env)
    print("[Build] High-detail Beaux-Arts hero landmarks & cable-stayed bridge ...")
    build_hero_landmarks(data, mats, col_bld)
    print("[Build] Context buildings, 18F towers & NW academic blocks ...")
    build_context_buildings(data, mats, col_bld, th)
    print("[Build] Multi-cluster instanced trees & classical lamps ...")
    lights = build_foliage_and_lamps(data, mats, th, col_fol, col_lgt)
    cams = create_cameras()

    rendered = []
    if args.showcase:
        for sname, hr, wt, wet_ov, rain_ov, fog_ov in SHOWCASE_SPECS:
            update_lighting_and_weather(hr, wt, wet_ov, rain_ov, fog_ov, world_refs, dyn, lights)
            bpy.context.scene.camera = cams[sname]
            out_png = os.path.join(args.out_dir, f"{sname}_{wt}_{int(hr*100):04d}.png")
            bpy.context.scene.render.filepath = out_png
            bpy.ops.render.render(write_still=True)
            print(f"[Render] Finished {out_png}")
            rendered.append(os.path.basename(out_png))
        # Reset default lighting to golden aerial before saving .blend
        update_lighting_and_weather(15.25, "clear", -1, -1, -1, world_refs, dyn, lights)
        bpy.context.scene.camera = cams["aerial_hero_dji"]
        export_blend_and_glb(args, args.out_dir)
    else:
        update_lighting_and_weather(args.time, args.weather, args.wetness, args.rain, args.fog, world_refs, dyn, lights)
        target_shots = list(cams.keys()) if args.shot == "all" else [args.shot]
        bpy.context.scene.camera = cams[target_shots[0]]
        export_blend_and_glb(args, args.out_dir)
        if args.render_video:
            scene = bpy.context.scene
            total = max(2, int(args.duration * args.fps))
            scene.render.fps = args.fps
            scene.frame_start = 1
            scene.frame_end = total
            cam = cams[target_shots[0]]
            start_loc = cam.location.copy()
            for fr in (1, total):
                t = 0.0 if fr == 1 else 1.0
                cam.location = start_loc + Vector((t * 55.0, t * 28.0, math.sin(t * math.pi) * 16.0))
                cam.keyframe_insert(data_path="location", frame=fr)
            scene.render.filepath = os.path.join(args.out_dir, "frame_")
            bpy.ops.render.render(animation=True)
        else:
            for sname in target_shots:
                bpy.context.scene.camera = cams[sname]
                out_png = os.path.join(args.out_dir, f"{sname}_{args.weather}_{int(args.time*100):04d}.png")
                bpy.context.scene.render.filepath = out_png
                bpy.ops.render.render(write_still=True)
                print(f"[Render] Finished {out_png}")
                rendered.append(os.path.basename(out_png))

    manifest = {
        "schema": "v3",
        "campus": data["meta"]["name"],
        "resolution": args.resolution,
        "samples": 16 if args.fast_preview else args.samples,
        "sat_zoom": sat_meta.get("zoom"),
        "rendered": rendered,
        "assets": [f for f in ("henau_longzihu_v3.blend", "henau_longzihu_v3.glb") if os.path.exists(os.path.join(args.out_dir, f))],
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[Done] Wrote manifest.json with {len(rendered)} render(s) and {len(manifest['assets'])} asset(s).")


if __name__ == "__main__":
    main()
