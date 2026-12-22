#!/usr/bin/env python3
"""
Fetch and stitch real Esri World Imagery satellite orthophoto tiles covering
Henan Agricultural University Longzihu Campus (河南农业大学龙子湖校区).

Local coordinate projection matches data/build_campus_data.py:
  origin_lat = 34.7995, origin_lon = 113.8160
  x_east_m = (lon - origin_lon) * 111320.0 * cos(radians(origin_lat))
  y_north_m = (lat - origin_lat) * 110540.0

Usage:
  python3 fetch_satellite.py --zoom 18 --out /tmp/sat_z18.jpg --spring_grade
  python3 fetch_satellite.py --zoom 17 --out /tmp/sat_z17.jpg
"""
import argparse
import concurrent.futures
import io
import json
import math
import os
import time
import urllib.error
import urllib.request

from PIL import Image, ImageEnhance

ORIGIN_LAT = 34.7995
ORIGIN_LON = 113.8160
COS_LAT = math.cos(math.radians(ORIGIN_LAT))

TILE_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{z}/{y}/{x}"
)

# Exact tile bounds (same WGS-84 ground footprint at Z17 and Z18)
TILE_RANGES = {
    17: (106971, 106978, 52002, 52008),  # 8 x 7 = 2048 x 1792 (~0.98 m/px)
    18: (213942, 213957, 104004, 104017),  # 16 x 14 = 4096 x 3584 (~0.49 m/px)
}


def tile_to_latlon(tx: float, ty: float, z: int):
    n = 2.0 ** z
    lon = tx / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * ty / n))))
    return lat, lon


def latlon_to_local(lat: float, lon: float):
    x = (lon - ORIGIN_LON) * 111320.0 * COS_LAT
    y = (lat - ORIGIN_LAT) * 110540.0
    return x, y


def fetch_tile(z: int, x: int, y: int, retries: int = 4, timeout: int = 20):
    url = TILE_URL.format(z=z, y=y, x=x)
    headers = {
        "User-Agent": "HENAU-Longzihu-3D-Campus/3.0 (Educational Blender Cycles Pipeline)",
        "Accept": "image/jpeg,image/png,*/*",
    }
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}")
                data = resp.read()
            img = Image.open(io.BytesIO(data)).convert("RGB")
            return x, y, img
        except (urllib.error.URLError, RuntimeError, OSError) as exc:
            last_err = exc
            time.sleep(0.6 * (2 ** attempt))
    raise RuntimeError(f"Failed tile z={z} x={x} y={y}: {last_err}")


def apply_spring_grade(img: Image.Image) -> Image.Image:
    """Subtle shadow lift and warm spring foliage balance without crushing roads/roofs."""
    # Gentle S-curve / shadow lift LUT: lifts deep winter shadows slightly
    def lift_curve(v):
        x = v / 255.0
        # Slight gamma lift (0.91) blended lightly with linear
        y = 0.65 * (x ** 0.90) + 0.35 * x
        return max(0, min(255, int(round(y * 255.0))))

    r, g, b = img.split()
    r = r.point([lift_curve(i) for i in range(256)])
    g = g.point([min(255, int(round(lift_curve(i) * 1.03))) for i in range(256)])
    b = b.point([max(0, int(round(lift_curve(i) * 0.97))) for i in range(256)])
    graded = Image.merge("RGB", (r, g, b))
    graded = ImageEnhance.Color(graded).enhance(1.10)
    graded = ImageEnhance.Contrast(graded).enhance(1.03)
    return graded


def main():
    p = argparse.ArgumentParser(description="Fetch Esri World Imagery campus orthophoto")
    p.add_argument("--zoom", type=int, default=18, choices=[17, 18])
    p.add_argument("--out", default="/tmp/sat_z18.jpg")
    p.add_argument("--meta", default=None, help="Output JSON metadata path (default: <out_stem>.json)")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--quality", type=int, default=93)
    p.add_argument("--spring_grade", action="store_true", help="Gentle shadow lift & foliage warmth")
    p.add_argument("--fallback_z17", action="store_true", help="Fallback to Z17 if Z18 fetch fails")
    args = p.parse_args()

    out_path = os.path.abspath(args.out)
    meta_path = (
        os.path.abspath(args.meta)
        if args.meta
        else os.path.splitext(out_path)[0] + ".json"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    zooms_to_try = [args.zoom]
    if args.fallback_z17 and args.zoom == 18:
        zooms_to_try.append(17)

    last_exc = None
    for z in zooms_to_try:
        x0, x1, y0, y1 = TILE_RANGES[z]
        cols = x1 - x0 + 1
        rows = y1 - y0 + 1
        total = cols * rows
        print(f"[sat] Fetching Esri World Imagery Z{z}: {cols}x{rows} = {total} tiles ...")
        coords = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
        mosaic = Image.new("RGB", (cols * 256, rows * 256))
        done = 0
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.threads) as ex:
                futs = [ex.submit(fetch_tile, z, x, y) for (x, y) in coords]
                for fut in concurrent.futures.as_completed(futs):
                    tx, ty, tile_img = fut.result()
                    mosaic.paste(tile_img, ((tx - x0) * 256, (ty - y0) * 256))
                    done += 1
                    if done % 32 == 0 or done == total:
                        print(f"[sat]   progress {done}/{total}")
            if args.spring_grade:
                print("[sat] Applying gentle spring color grade ...")
                mosaic = apply_spring_grade(mosaic)

            ext = os.path.splitext(out_path)[1].lower()
            if ext == ".png":
                mosaic.save(out_path, optimize=False)
            else:
                mosaic.save(out_path, format="JPEG", quality=args.quality, subsampling=0)

            lat_n, lon_w = tile_to_latlon(x0, y0, z)
            lat_s, lon_e = tile_to_latlon(x1 + 1, y1 + 1, z)
            x_min, y_max = latlon_to_local(lat_n, lon_w)
            x_max, y_min = latlon_to_local(lat_s, lon_e)

            meta = {
                "source": "Esri World Imagery",
                "zoom": z,
                "tiles": {"x0": x0, "x1": x1, "y0": y0, "y1": y1},
                "width": mosaic.width,
                "height": mosaic.height,
                "origin_lat": ORIGIN_LAT,
                "origin_lon": ORIGIN_LON,
                "x_min": round(x_min, 3),
                "x_max": round(x_max, 3),
                "y_min": round(y_min, 3),
                "y_max": round(y_max, 3),
                "m_per_px_x": round((x_max - x_min) / mosaic.width, 4),
                "m_per_px_y": round((y_max - y_min) / mosaic.height, 4),
                "spring_grade": bool(args.spring_grade),
            }
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
            print(
                f"[sat] Saved {out_path} ({mosaic.width}x{mosaic.height}, "
                f"{os.path.getsize(out_path)/1024/1024:.2f} MB) and {meta_path}"
            )
            print(
                f"[sat] Local bounds: X=[{meta['x_min']}, {meta['x_max']}] "
                f"Y=[{meta['y_min']}, {meta['y_max']}] "
                f"(~{meta['m_per_px_x']:.3f} m/px)"
            )
            return
        except Exception as exc:
            last_exc = exc
            print(f"[sat] WARNING: Z{z} failed ({exc})")
    raise SystemExit(f"Satellite fetch failed: {last_exc}")


if __name__ == "__main__":
    main()
