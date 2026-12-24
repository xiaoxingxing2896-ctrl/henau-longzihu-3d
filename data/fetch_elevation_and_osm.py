#!/usr/bin/env python3
"""
Fetch AWS Terrarium Z15 DEM tiles, cross-check against Open-Meteo elevation API,
and query a wide Overpass bounding box for Henan Agricultural University Longzihu Campus.

Pure Python stdlib + Pillow (zero numpy dependency).
Outputs:
  - data/elevation_dem.json
  - data/raw/overpass_v6_wide.json
"""
import io
import json
import math
import os
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "raw")
FALLBACK_OSM = os.path.join(RAW_DIR, "export.json")
OUT_DEM = os.path.join(BASE_DIR, "elevation_dem.json")
OUT_OSM = os.path.join(RAW_DIR, "overpass_v6_wide.json")

LAT0 = 34.7995
LON0 = 113.8160
COS_LAT = math.cos(math.radians(LAT0))
DATUM_ASL = 83.50

DEM_ZOOM = 15
TILE_X_RANGE = range(26742, 26745)  # 26742, 26743, 26744
TILE_Y_RANGE = range(13000, 13003)  # 13000, 13001, 13002
TILE_SIZE = 256

GRID_X_MIN = -1450.0
GRID_X_MAX = 980.0
GRID_Y_MIN = -1050.0
GRID_Y_MAX = 1050.0
GRID_NX = 96
GRID_NY = 88

TERRARIUM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
OPEN_METEO_URL = (
    "https://api.open-meteo.com/v1/elevation"
    "?latitude=34.7995,34.8031,34.7958&longitude=113.8160,113.8156,113.8168"
)
OVERPASS_URL = "https://maps.mail.ru/osm/tools/overpass/api/interpreter"
OVERPASS_QUERY = """[out:json][timeout:30];
(
  way["building"](34.790,113.801,34.811,113.831);
  way["highway"](34.790,113.801,34.811,113.831);
  way["waterway"](34.790,113.801,34.811,113.831);
  way["natural"="water"](34.790,113.801,34.811,113.831);
  way["leisure"](34.790,113.801,34.811,113.831);
  way["landuse"](34.790,113.801,34.811,113.831);
  way["amenity"="parking"](34.790,113.801,34.811,113.831);
);
(._;>;);
out body qt;"""

UA = "HENAU-Longzihu-3D-Campus/6.0 (Educational Blender Cycles Pipeline)"


def local_to_latlon(x_east: float, y_north: float):
    lon = LON0 + x_east / (111320.0 * COS_LAT)
    lat = LAT0 + y_north / 110540.0
    return lat, lon


def latlon_to_local(lat: float, lon: float):
    x_east = (lon - LON0) * 111320.0 * COS_LAT
    y_north = (lat - LAT0) * 110540.0
    return x_east, y_north


def latlon_to_tile_px(lat: float, lon: float, z: int, x0: int, y0: int):
    n = float(1 << z)
    tx = (lon + 180.0) / 360.0 * n
    lat_rad = math.radians(lat)
    ty = (1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n
    px = (tx - x0) * TILE_SIZE - 0.5
    py = (ty - y0) * TILE_SIZE - 0.5
    return px, py


def tile_to_latlon(tx: float, ty: float, z: int):
    n = float(1 << z)
    lon = tx / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * ty / n))))
    return lat, lon


def http_get(url: str, timeout: int = 25, retries: int = 3) -> bytes:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}")
                return resp.read()
        except (urllib.error.URLError, RuntimeError, OSError, TimeoutError) as exc:
            last_err = exc
            time.sleep(0.8 * (2 ** attempt))
    raise RuntimeError(f"GET failed for {url}: {last_err}")


def fetch_terrarium_mosaic():
    xs = list(TILE_X_RANGE)
    ys = list(TILE_Y_RANGE)
    w = len(xs) * TILE_SIZE
    h = len(ys) * TILE_SIZE
    elev = [[0.0] * w for _ in range(h)]
    print(f"[dem] Fetching {len(xs)}x{len(ys)} AWS Terrarium Z{DEM_ZOOM} tiles ...")
    for iy, ty in enumerate(ys):
        for ix, tx in enumerate(xs):
            url = TERRARIUM_URL.format(z=DEM_ZOOM, x=tx, y=ty)
            raw = http_get(url, timeout=25, retries=3)
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            if img.size != (TILE_SIZE, TILE_SIZE):
                raise RuntimeError(f"Unexpected tile size {img.size} for {tx}/{ty}")
            pixels = img.load()
            ox = ix * TILE_SIZE
            oy = iy * TILE_SIZE
            for r_i in range(TILE_SIZE):
                row_out = elev[oy + r_i]
                for c_i in range(TILE_SIZE):
                    r, g, b = pixels[c_i, r_i]
                    row_out[ox + c_i] = (r * 256.0 + g + b / 256.0) - 32768.0
    lat_n, lon_w = tile_to_latlon(xs[0], ys[0], DEM_ZOOM)
    lat_s, lon_e = tile_to_latlon(xs[-1] + 1, ys[-1] + 1, DEM_ZOOM)
    xn, yn = latlon_to_local(lat_n, lon_w)
    xs_e, ys_s = latlon_to_local(lat_s, lon_e)
    print(
        f"[dem] Mosaic {w}x{h} px covers local X=[{xn:.1f}, {xs_e:.1f}] Y=[{ys_s:.1f}, {yn:.1f}] "
        f"(lat [{lat_s:.5f}, {lat_n:.5f}], lon [{lon_w:.5f}, {lon_e:.5f}])"
    )
    return elev, w, h, xs[0], ys[0]


def gaussian_smooth_5x5(grid, w: int, h: int, passes: int = 1):
    """Separable 5-tap Gaussian [1, 4, 6, 4, 1] / 16 (equivalent to 5x5 Gaussian kernel)."""
    cur = grid
    weights = (1.0, 4.0, 6.0, 4.0, 1.0)
    for _ in range(passes):
        tmp = [[0.0] * w for _ in range(h)]
        for y in range(h):
            src = cur[y]
            dst = tmp[y]
            for x in range(w):
                acc = 0.0
                for k, wt in enumerate(weights, start=-2):
                    sx = x + k
                    if sx < 0:
                        sx = 0
                    elif sx >= w:
                        sx = w - 1
                    acc += src[sx] * wt
                dst[x] = acc * (1.0 / 16.0)
        out = [[0.0] * w for _ in range(h)]
        for y in range(h):
            r0 = tmp[max(0, y - 2)]
            r1 = tmp[max(0, y - 1)]
            r2 = tmp[y]
            r3 = tmp[min(h - 1, y + 1)]
            r4 = tmp[min(h - 1, y + 2)]
            dst = out[y]
            for x in range(w):
                dst[x] = (r0[x] + 4.0 * r1[x] + 6.0 * r2[x] + 4.0 * r3[x] + r4[x]) * (1.0 / 16.0)
        cur = out
    return cur


def sample_bilinear(grid, w: int, h: int, px: float, py: float) -> float:
    px = max(0.0, min(w - 1.0, px))
    py = max(0.0, min(h - 1.0, py))
    x0 = int(math.floor(px))
    y0 = int(math.floor(py))
    x1 = min(w - 1, x0 + 1)
    y1 = min(h - 1, y0 + 1)
    fx = px - x0
    fy = py - y0
    v00 = grid[y0][x0]
    v10 = grid[y0][x1]
    v01 = grid[y1][x0]
    v11 = grid[y1][x1]
    top = v00 + (v10 - v00) * fx
    bot = v01 + (v11 - v01) * fx
    return top + (bot - top) * fy


def clamp_smooth(val: float, lo: float = -1.5, hi: float = 4.0) -> float:
    """Hard-bounded smooth clamp keeping raw outer relief inside [lo, hi]."""
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def check_open_meteo(raw_grid, smooth_grid, w: int, h: int, x0: int, y0: int):
    points = [
        (34.7995, 113.8160, "origin"),
        (34.8031, 113.8156, "north_axis"),
        (34.7958, 113.8168, "south_gate"),
    ]
    result = {
        "ok": False,
        "url": OPEN_METEO_URL,
        "points": [],
    }
    try:
        data = json.loads(http_get(OPEN_METEO_URL, timeout=15, retries=2).decode("utf-8"))
        elevs = data.get("elevation", [])
        result["ok"] = len(elevs) == len(points)
        for i, (lat, lon, label) in enumerate(points):
            px, py = latlon_to_tile_px(lat, lon, DEM_ZOOM, x0, y0)
            dem_raw = sample_bilinear(raw_grid, w, h, px, py)
            dem_sm = sample_bilinear(smooth_grid, w, h, px, py)
            om_val = float(elevs[i]) if i < len(elevs) else None
            diff = (dem_sm - om_val) if om_val is not None else None
            entry = {
                "label": label,
                "lat": lat,
                "lon": lon,
                "openMeteoAsl": round(om_val, 2) if om_val is not None else None,
                "terrariumRawAsl": round(dem_raw, 2),
                "terrariumSmoothAsl": round(dem_sm, 2),
                "diffM": round(diff, 2) if diff is not None else None,
            }
            result["points"].append(entry)
            print(
                f"[dem] Open-Meteo check {label}: OM={entry['openMeteoAsl']}m | "
                f"DEM raw={entry['terrariumRawAsl']}m smooth={entry['terrariumSmoothAsl']}m | "
                f"diff={entry['diffM']}m"
            )
    except Exception as exc:
        result["error"] = str(exc)
        print(f"[dem] WARNING: Open-Meteo unreachable ({exc}); continuing with Terrarium DEM only")
        for lat, lon, label in points:
            px, py = latlon_to_tile_px(lat, lon, DEM_ZOOM, x0, y0)
            dem_raw = sample_bilinear(raw_grid, w, h, px, py)
            dem_sm = sample_bilinear(smooth_grid, w, h, px, py)
            result["points"].append({
                "label": label,
                "lat": lat,
                "lon": lon,
                "openMeteoAsl": None,
                "terrariumRawAsl": round(dem_raw, 2),
                "terrariumSmoothAsl": round(dem_sm, 2),
                "diffM": None,
            })
    return result


def build_dem_json():
    try:
        raw_elev, w, h, tx0, ty0 = fetch_terrarium_mosaic()
        source = "AWS Terrain Tiles (Terrarium Z15, 3x3 mosaic, 5x5 Gaussian smoothed)"
        # Pre-check raw range over mosaic
        raw_min = min(min(r) for r in raw_elev)
        raw_max = max(max(r) for r in raw_elev)
        raw_mean = sum(sum(r) for r in raw_elev) / (w * h)
        print(f"[dem] Raw mosaic ASL: min={raw_min:.2f}m, max={raw_max:.2f}m, mean={raw_mean:.2f}m")

        # Gentle 5x5 Gaussian smoothing to suppress DSM building-top spikes
        smooth_elev = gaussian_smooth_5x5(raw_elev, w, h, passes=1)
        om_check = check_open_meteo(raw_elev, smooth_elev, w, h, tx0, ty0)

        # Sample regular 96 x 88 local-meter grid (row 0 = yMin, row ny-1 = yMax)
        out_rows = []
        raw_rel_min = 1e9
        raw_rel_max = -1e9
        clamped_min = 1e9
        clamped_max = -1e9
        for iy in range(GRID_NY):
            y_m = GRID_Y_MIN + (GRID_Y_MAX - GRID_Y_MIN) * (iy / (GRID_NY - 1))
            row = []
            for ix in range(GRID_NX):
                x_m = GRID_X_MIN + (GRID_X_MAX - GRID_X_MIN) * (ix / (GRID_NX - 1))
                lat, lon = local_to_latlon(x_m, y_m)
                px, py = latlon_to_tile_px(lat, lon, DEM_ZOOM, tx0, ty0)
                asl = sample_bilinear(smooth_elev, w, h, px, py)
                rel_raw = asl - DATUM_ASL
                raw_rel_min = min(raw_rel_min, rel_raw)
                raw_rel_max = max(raw_rel_max, rel_raw)
                rel_z = clamp_smooth(rel_raw, -1.5, 4.0)
                clamped_min = min(clamped_min, rel_z)
                clamped_max = max(clamped_max, rel_z)
                row.append(round(rel_z, 2))
            out_rows.append(row)

        print(
            f"[dem] Grid {GRID_NX}x{GRID_NY} rel_z (datum={DATUM_ASL}m): "
            f"unclamped=[{raw_rel_min:.2f}, {raw_rel_max:.2f}]m, "
            f"clamped=[{clamped_min:.2f}, {clamped_max:.2f}]m"
        )
    except Exception as exc:
        print(f"[dem] WARNING: Terrarium fetch failed ({exc}); generating flat fallback DEM")
        source = f"Flat fallback (Terrarium fetch failed: {exc})"
        om_check = {"ok": False, "error": str(exc), "points": []}
        out_rows = [[0.0] * GRID_NX for _ in range(GRID_NY)]

    dem_doc = {
        "datumAsl": DATUM_ASL,
        "source": source,
        "openMeteoCheck": om_check,
        "xMin": GRID_X_MIN,
        "xMax": GRID_X_MAX,
        "yMin": GRID_Y_MIN,
        "yMax": GRID_Y_MAX,
        "nx": GRID_NX,
        "ny": GRID_NY,
        "grid": out_rows,
    }
    os.makedirs(os.path.dirname(OUT_DEM), exist_ok=True)
    with open(OUT_DEM, "w", encoding="utf-8") as f:
        json.dump(dem_doc, f, ensure_ascii=False, separators=(",", ":"))
    print(f"[dem] Saved {OUT_DEM} ({os.path.getsize(OUT_DEM) / 1024:.1f} KB)")


def fetch_overpass_wide():
    os.makedirs(RAW_DIR, exist_ok=True)
    print(f"[osm] Querying Overpass MailRu mirror ({OVERPASS_URL}) ...")
    payload = urllib.parse.urlencode({"data": OVERPASS_QUERY}).encode("utf-8")
    last_err = None
    for attempt in range(2):
        try:
            req = urllib.request.Request(
                OVERPASS_URL,
                data=payload,
                headers={
                    "User-Agent": UA,
                    "Content-Type": "application/x-www-form-urlencoded",
                },
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}")
                body = resp.read()
            parsed = json.loads(body.decode("utf-8"))
            elements = parsed.get("elements", [])
            if not elements:
                raise RuntimeError("Empty Overpass elements list")
            with open(OUT_OSM, "wb") as f:
                f.write(body)
            n_nodes = sum(1 for e in elements if e.get("type") == "node")
            n_ways = sum(1 for e in elements if e.get("type") == "way")
            print(
                f"[osm] Saved {OUT_OSM} ({os.path.getsize(OUT_OSM) / 1024:.1f} KB): "
                f"{len(elements)} elements ({n_nodes} nodes, {n_ways} ways)"
            )
            return
        except Exception as exc:
            last_err = exc
            print(f"[osm] Attempt {attempt + 1} failed: {exc}")
            time.sleep(1.5)

    print(f"[osm] WARNING: Overpass mirror failed ({last_err}); falling back to {FALLBACK_OSM}")
    if os.path.exists(FALLBACK_OSM):
        shutil.copyfile(FALLBACK_OSM, OUT_OSM)
        with open(OUT_OSM, "r", encoding="utf-8") as f:
            parsed = json.load(f)
        elements = parsed.get("elements", [])
        n_nodes = sum(1 for e in elements if e.get("type") == "node")
        n_ways = sum(1 for e in elements if e.get("type") == "way")
        print(
            f"[osm] Fallback copied to {OUT_OSM}: {len(elements)} elements "
            f"({n_nodes} nodes, {n_ways} ways)"
        )
    else:
        raise RuntimeError(f"Both Overpass and fallback {FALLBACK_OSM} unavailable")


def main():
    build_dem_json()
    fetch_overpass_wide()


if __name__ == "__main__":
    main()
