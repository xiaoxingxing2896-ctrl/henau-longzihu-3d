#!/usr/bin/env python3
"""
Generate seamless 2K/1K PBR textures, RGBA botanical cutout leaf-card atlases,
and custom architectural signage/retail textures for HENAU Longzihu v5 A100 Cinema Edition.

Pure Pillow implementation (zero numpy dependency) so it runs identically on
headless Linux VMs and Google Colab A100 runtimes in < 3 seconds.

Usage:
  python3 generate_pbr_textures.py --out_dir /tmp/henau_pbr --size 2048
"""
import argparse
import glob
import math
import os
import random

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont


def make_tileable_noise(size, sigma, seed=0):
    """Return a seamless L-mode noise image using wrapped Gaussian blur."""
    rng = random.Random(seed)
    # Build small grid then upsample smoothly for multi-octave variation
    small = max(8, size // max(2, int(sigma)))
    buf = bytearray(small * small)
    for i in range(len(buf)):
        buf[i] = rng.randint(0, 255)
    im = Image.frombytes("L", (small, small), bytes(buf))
    # Tile 3x3 before resizing to guarantee periodic continuity
    tiled = Image.new("L", (small * 3, small * 3))
    for ox in (0, small, small * 2):
        for oy in (0, small, small * 2):
            tiled.paste(im, (ox, oy))
    resized = tiled.resize((size * 3, size * 3), Image.Resampling.BICUBIC)
    crop = resized.crop((size, size, size * 2, size * 2))
    return crop


def make_fbm(size, octaves=((16, 0.50), (8, 0.30), (3, 0.20)), seed=1):
    """Combine multiple seamless noise octaves into an L-mode fBm map."""
    acc = Image.new("L", (size, size), 128)
    total_w = sum(w for _, w in octaves)
    first = True
    for i, (scale, w) in enumerate(octaves):
        n = make_tileable_noise(size, scale, seed=seed + i * 37)
        alpha = (w / total_w) if not first else 1.0
        if first:
            acc = n
            first = False
        else:
            acc = Image.blend(acc, n, min(1.0, alpha * 1.4))
    return acc


def apply_tint(gray, dark_rgb, light_rgb):
    """Map an L-mode image linearly between two RGB tuples."""
    lut = []
    for c in range(3):
        lut.extend(int(dark_rgb[c] + (light_rgb[c] - dark_rgb[c]) * (i / 255.0)) for i in range(256))
    return gray.convert("RGB").point(lut)


def gen_ashlar_limestone(out_dir, size):
    """Pale warm ivory-grey dry-hung ashlar limestone courses (photo-1,2,3,6)."""
    fbm = make_fbm(size, ((20, 0.45), (8, 0.30), (2.5, 0.25)), seed=101)
    albedo = apply_tint(fbm, (180, 173, 158), (218, 212, 198))
    rough = apply_tint(fbm, (128, 128, 128), (178, 178, 178)).convert("L")
    bump = Image.new("L", (size, size), 196)
    d_alb = ImageDraw.Draw(albedo)
    d_rgh = ImageDraw.Draw(rough)
    d_bmp = ImageDraw.Draw(bump)

    rng = random.Random(102)
    rows = 12
    row_h = size // rows
    cols = 6
    col_w = size // cols
    joint_w = max(2, size // 340)

    # Subtle per-block tone & roughness variation
    for r in range(rows):
        y0 = r * row_h
        y1 = size if r == rows - 1 else (r + 1) * row_h
        x_off = (col_w // 2) if (r % 2 == 1) else 0
        for c in range(-1, cols + 1):
            x0 = c * col_w + x_off
            x1 = x0 + col_w
            dv = rng.randint(-12, 12)
            # Subtle tint overlay rectangle
            shade = (max(0, min(255, 200 + dv)), max(0, min(255, 194 + dv)), max(0, min(255, 179 + dv)))
            blk = Image.new("RGB", (max(1, min(size, x1) - max(0, x0)), y1 - y0), shade)
            if x1 > 0 and x0 < size:
                cx0, cx1 = max(0, x0), min(size, x1)
                region = albedo.crop((cx0, y0, cx1, y1))
                albedo.paste(Image.blend(region, blk, 0.28), (cx0, y0))
                rv = max(90, min(210, 152 + rng.randint(-18, 18)))
                d_rgh.rectangle([cx0, y0, cx1, y1], fill=rv)
                if cx1 - joint_w > cx0 + joint_w and y1 - joint_w > y0 + joint_w:
                    d_bmp.rectangle([cx0 + joint_w, y0 + joint_w, cx1 - joint_w, y1 - joint_w], fill=max(165, min(225, 196 + rng.randint(-10, 10))))

    # Running-bond recessed mortar joints
    for r in range(rows):
        yy = r * row_h
        d_alb.rectangle([0, yy, size, yy + joint_w], fill=(122, 117, 107))
        d_rgh.rectangle([0, yy, size, yy + joint_w], fill=222)
        d_bmp.rectangle([0, yy, size, yy + joint_w], fill=68)
        x_off = (col_w // 2) if (r % 2 == 1) else 0
        for c in range(cols + 1):
            xx = (c * col_w + x_off) % size
            y_next = size if r == rows - 1 else (r + 1) * row_h
            d_alb.rectangle([xx, yy, xx + joint_w, y_next], fill=(126, 121, 110))
            d_rgh.rectangle([xx, yy, xx + joint_w, y_next], fill=218)
            d_bmp.rectangle([xx, yy, xx + joint_w, y_next], fill=72)

    # Fine mineral grain blend onto bump
    grain = make_tileable_noise(size, 2.0, seed=103)
    bump = Image.blend(bump, grain, 0.14).filter(ImageFilter.GaussianBlur(0.5))
    albedo.save(os.path.join(out_dir, "ashlar_limestone_albedo.png"))
    rough.save(os.path.join(out_dir, "ashlar_limestone_rough.png"))
    bump.save(os.path.join(out_dir, "ashlar_limestone_bump.png"))


def gen_slate_tiles(out_dir, size):
    """Dark charcoal French interlocking slate roof tiles (photo-1,2,3)."""
    fbm = make_fbm(size, ((12, 0.5), (4, 0.3), (2, 0.2)), seed=201)
    albedo = apply_tint(fbm, (22, 26, 33), (44, 50, 60))
    rough = apply_tint(fbm, (78, 78, 78), (132, 132, 132)).convert("L")
    bump = Image.new("L", (size, size), 150)
    d_alb = ImageDraw.Draw(albedo)
    d_rgh = ImageDraw.Draw(rough)
    d_bmp = ImageDraw.Draw(bump)

    rng = random.Random(202)
    rows = 24
    cols = 18
    rh = size / rows
    cw = size / cols
    for r in range(rows):
        y0 = int(r * rh)
        y1 = int((r + 1) * rh)
        xo = (cw * 0.5) if (r % 2 == 1) else 0.0
        for c in range(-1, cols + 1):
            x0 = int(c * cw + xo)
            x1 = int((c + 1) * cw + xo)
            dv = rng.randint(-6, 8)
            col = (max(14, 30 + dv), max(17, 34 + dv), max(22, 42 + dv))
            d_alb.rectangle([x0 + 1, y0 + 1, x1 - 1, y1 - 2], fill=col)
            # Lower overlapping shadow edge
            d_alb.line([(x0, y1 - 1), (x1, y1 - 1)], fill=(10, 12, 16), width=max(1, size // 512))
            d_alb.line([(x0, y0), (x0, y1)], fill=(15, 18, 23), width=max(1, size // 768))
            bv = max(110, min(230, 180 + rng.randint(-20, 20)))
            d_bmp.rectangle([x0 + 1, y0 + 1, x1 - 1, y1 - 2], fill=bv)
            d_bmp.line([(x0, y1 - 1), (x1, y1 - 1)], fill=48, width=max(2, size // 384))
            d_rgh.rectangle([x0 + 1, y0 + 1, x1 - 1, y1 - 2], fill=max(55, min(160, 102 + rng.randint(-24, 24))))

    bump = bump.filter(ImageFilter.GaussianBlur(0.6))
    albedo.save(os.path.join(out_dir, "slate_tiles_albedo.png"))
    rough.save(os.path.join(out_dir, "slate_tiles_rough.png"))
    bump.save(os.path.join(out_dir, "slate_tiles_bump.png"))


def gen_quay_weathered(out_dir, size):
    """Vertical weathered granite shoreline wall with dark rainwater & algae drip streaks toward V=0 (bottom)."""
    fbm = make_fbm(size, ((18, 0.45), (6, 0.35), (2, 0.20)), seed=301)
    albedo = apply_tint(fbm, (132, 128, 118), (182, 178, 166))
    rough = apply_tint(fbm, (130, 130, 130), (205, 205, 205)).convert("L")
    bump = fbm.copy()
    d_alb = ImageDraw.Draw(albedo)
    d_rgh = ImageDraw.Draw(rough)
    d_bmp = ImageDraw.Draw(bump)

    # Stone vertical panel joints
    for x in range(0, size, max(32, size // 8)):
        d_alb.line([(x, 0), (x, size)], fill=(86, 82, 74), width=max(2, size // 340))
        d_bmp.line([(x, 0), (x, size)], fill=62, width=max(2, size // 340))
    for y in (size // 4, size // 2, (size * 3) // 4):
        d_alb.line([(0, y), (size, y)], fill=(92, 88, 79), width=max(2, size // 380))

    # Build vertical drip & waterline algae darkening overlay (V=0 bottom = y=size-1)
    rng = random.Random(302)
    streak = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ds = ImageDraw.Draw(streak)
    for _ in range(size // 4):
        sx = rng.randint(0, size - 1)
        w = rng.randint(max(2, size // 256), max(6, size // 64))
        y_start = rng.randint(0, int(size * 0.45))
        y_end = rng.randint(int(size * 0.55), size)
        alpha = rng.randint(35, 115)
        col = (44, 48, 34, alpha) if rng.random() < 0.65 else (38, 36, 30, alpha)
        ds.rectangle([sx, y_start, sx + w, y_end], fill=col)
    streak = streak.filter(ImageFilter.GaussianBlur(max(2, size // 256)))
    albedo = Image.alpha_composite(albedo.convert("RGBA"), streak).convert("RGB")

    # Strong dark wet algae band at bottom (waterline)
    grad = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    dg = ImageDraw.Draw(grad)
    band_top = int(size * 0.58)
    for y in range(band_top, size):
        t = (y - band_top) / max(1, (size - band_top))
        a = int(min(210, (t ** 1.6) * 205))
        r = int(42 - t * 14)
        g = int(46 - t * 10)
        b = int(32 - t * 12)
        dg.line([(0, y), (size, y)], fill=(r, g, b, a))
        rv = int(190 - t * 135)
        d_rgh.line([(0, y), (size, y)], fill=rv)
    albedo = Image.alpha_composite(albedo.convert("RGBA"), grad).convert("RGB")

    albedo.save(os.path.join(out_dir, "quay_weathered_albedo.png"))
    rough.save(os.path.join(out_dir, "quay_weathered_rough.png"))
    bump.save(os.path.join(out_dir, "quay_weathered_bump.png"))


def gen_granite_slabs(out_dir, size):
    """Flamed grey granite slabs (photo-2,4,6) with distinct tile-to-tile roughness for wet reflections."""
    fbm = make_fbm(size, ((14, 0.45), (5, 0.35), (2, 0.20)), seed=401)
    albedo = apply_tint(fbm, (98, 102, 108), (140, 144, 150))
    rough = Image.new("L", (size, size), 112)
    bump = Image.new("L", (size, size), 192)
    d_alb = ImageDraw.Draw(albedo)
    d_rgh = ImageDraw.Draw(rough)
    d_bmp = ImageDraw.Draw(bump)

    rng = random.Random(402)
    tiles = 8
    tw = size // tiles
    jw = max(2, size // 280)
    for ty in range(tiles):
        for tx in range(tiles):
            x0, y0 = tx * tw, ty * tw
            x1 = size if tx == tiles - 1 else (tx + 1) * tw
            y1 = size if ty == tiles - 1 else (ty + 1) * tw
            dv = rng.randint(-14, 14)
            tint = Image.new("RGB", (x1 - x0, y1 - y0), (118 + dv, 121 + dv, 126 + dv))
            albedo.paste(Image.blend(albedo.crop((x0, y0, x1, y1)), tint, 0.42), (x0, y0))
            # Key visual cue from photo-2/6: per-slab specular roughness differences!
            tile_r = rng.randint(52, 148)
            d_rgh.rectangle([x0 + jw, y0 + jw, x1 - jw, y1 - jw], fill=tile_r)
            d_bmp.rectangle([x0 + jw, y0 + jw, x1 - jw, y1 - jw], fill=max(168, min(225, 195 + rng.randint(-12, 12))))

    for i in range(tiles):
        pos = i * tw
        d_alb.rectangle([0, pos, size, pos + jw], fill=(54, 57, 62))
        d_alb.rectangle([pos, 0, pos + jw, size], fill=(54, 57, 62))
        d_rgh.rectangle([0, pos, size, pos + jw], fill=215)
        d_rgh.rectangle([pos, 0, pos + jw, size], fill=215)
        d_bmp.rectangle([0, pos, size, pos + jw], fill=48)
        d_bmp.rectangle([pos, 0, pos + jw, size], fill=48)

    grain = make_tileable_noise(size, 1.8, seed=403)
    bump = Image.blend(bump, grain, 0.22).filter(ImageFilter.GaussianBlur(0.4))
    rough = Image.blend(rough, grain, 0.14)
    albedo.save(os.path.join(out_dir, "granite_slabs_albedo.png"))
    rough.save(os.path.join(out_dir, "granite_slabs_rough.png"))
    bump.save(os.path.join(out_dir, "granite_slabs_bump.png"))


def gen_asphalt(out_dir, size):
    """Aggregate campus road asphalt with fine mineral flecks & subtle wear."""
    fbm = make_fbm(size, ((18, 0.45), (5, 0.30), (1.8, 0.25)), seed=501)
    fleck = make_tileable_noise(size, 1.5, seed=502)
    base = Image.blend(fbm, fleck, 0.38)
    albedo = apply_tint(base, (34, 37, 42), (66, 70, 77))
    rough = apply_tint(fbm, (168, 168, 168), (228, 228, 228)).convert("L")
    bump = base.copy()
    albedo.save(os.path.join(out_dir, "asphalt_albedo.png"))
    rough.save(os.path.join(out_dir, "asphalt_rough.png"))
    bump.save(os.path.join(out_dir, "asphalt_bump.png"))


def gen_dorm_sandstone(out_dir, size):
    """Warm pale cream-sandstone cladding matching real East Dorms in photo-7.jpg."""
    fbm = make_fbm(size, ((16, 0.50), (6, 0.30), (2.2, 0.20)), seed=601)
    albedo = apply_tint(fbm, (182, 168, 142), (218, 206, 180))
    rough = apply_tint(fbm, (145, 145, 145), (195, 195, 195)).convert("L")
    bump = Image.new("L", (size, size), 192)
    d_alb = ImageDraw.Draw(albedo)
    d_bmp = ImageDraw.Draw(bump)
    rows, cols = 16, 8
    rh, cw = size // rows, size // cols
    jw = max(1, size // 512)
    for r in range(rows):
        y = r * rh
        d_alb.line([(0, y), (size, y)], fill=(154, 140, 118), width=jw)
        d_bmp.line([(0, y), (size, y)], fill=104, width=jw)
        xo = (cw // 2) if (r % 2 == 1) else 0
        for c in range(cols):
            x = (c * cw + xo) % size
            d_alb.line([(x, y), (x, y + rh)], fill=(160, 146, 124), width=jw)
            d_bmp.line([(x, y), (x, y + rh)], fill=110, width=jw)
    bump = Image.blend(bump, make_tileable_noise(size, 2.0, seed=602), 0.14)
    albedo.save(os.path.join(out_dir, "dorm_sandstone_albedo.png"))
    rough.save(os.path.join(out_dir, "dorm_sandstone_rough.png"))
    bump.save(os.path.join(out_dir, "dorm_sandstone_bump.png"))


def _draw_leaf_shape(draw, cx, cy, ang, length, width, fill_rgb, vein_rgb, lobes=1):
    """Draw a botanical leaf polygon (serrated plane/maple, elongated willow, or needle cluster)."""
    ca, sa = math.cos(ang), math.sin(ang)
    nx, ny = -sa, ca
    pts = []
    steps = 10
    for i in range(steps + 1):
        t = i / steps
        profile = math.sin(t * math.pi)
        if lobes > 1:
            profile *= 0.72 + 0.34 * abs(math.sin(t * math.pi * lobes))
        w = width * 0.5 * profile
        pts.append((cx + ca * length * t + nx * w, cy + sa * length * t + ny * w))
    for i in range(steps, -1, -1):
        t = i / steps
        profile = math.sin(t * math.pi)
        if lobes > 1:
            profile *= 0.72 + 0.34 * abs(math.sin(t * math.pi * lobes))
        w = width * 0.5 * profile
        pts.append((cx + ca * length * t - nx * w, cy + sa * length * t - ny * w))
    draw.polygon(pts, fill=(*fill_rgb, 255))
    draw.line([(cx, cy), (cx + ca * length * 0.88, cy + sa * length * 0.88)], fill=(*vein_rgb, 255), width=2)


def gen_leaf_atlas(path, species, seed):
    """512x512 crisp RGBA botanical twig/leaf cutout card."""
    S = 512
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    rng = random.Random(seed)

    # Central woody twig & side shoots
    twig_col = (58, 44, 28, 255)
    if species == "pine":
        # Radiating dense dark pine needle bursts around central twigs
        branches = [
            ((256, 480), (256, 95), 9),
            ((256, 360), (112, 210), 6),
            ((256, 350), (402, 200), 6),
            ((256, 235), (138, 128), 5),
            ((256, 225), (376, 122), 5),
        ]
        for p0, p1, w in branches:
            d.line([p0, p1], fill=twig_col, width=w)
            for k in range(36):
                t = rng.uniform(0.10, 1.0)
                bx = p0[0] + (p1[0] - p0[0]) * t
                by = p0[1] + (p1[1] - p0[1]) * t
                ang = rng.uniform(0, 2 * math.pi)
                ln = rng.uniform(36, 78)
                g = rng.randint(58, 108)
                col = (rng.randint(24, 48), g, rng.randint(22, 42), 255)
                d.line([(bx, by), (bx + math.cos(ang) * ln, by + math.sin(ang) * ln)], fill=col, width=rng.randint(4, 7))
    elif species == "willow":
        # Graceful drooping willow stems with slender lance leaves
        for sx in (130, 195, 256, 318, 385):
            top = (sx + rng.randint(-12, 12), rng.randint(26, 70))
            pts = [top]
            cx, cy = top
            for step in range(1, 9):
                cx += rng.uniform(-10, 10)
                cy += 52
                pts.append((cx, cy))
            d.line(pts, fill=(76, 86, 46, 255), width=4)
            for i in range(len(pts) - 1):
                for u in (0.15, 0.45, 0.78):
                    bx = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * u
                    by = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * u
                    for sgn in (-1, 1):
                        ang = math.pi * 0.5 + sgn * rng.uniform(0.32, 0.72)
                        base_g = rng.randint(102, 152)
                        col = (rng.randint(52, 86), base_g, rng.randint(30, 52))
                        _draw_leaf_shape(d, bx, by, ang, rng.uniform(50, 74), rng.uniform(14, 20), col, (48, 86, 26), lobes=1)
    else:
        # Broadleaf London plane / olive / autumn ornamental shrub
        stems = [
            ((256, 490), (256, 125), 9),
            ((256, 380), (118, 255), 6),
            ((256, 368), (392, 245), 6),
            ((256, 260), (146, 130), 5),
            ((256, 248), (368, 122), 5),
        ]
        for p0, p1, w in stems:
            d.line([p0, p1], fill=twig_col, width=w)
        if species == "autumn":
            palette = [(186, 92, 34), (168, 68, 28), (206, 128, 38), (148, 56, 30)]
        else:
            palette = [(52, 102, 34), (66, 118, 40), (78, 132, 46), (44, 88, 30), (92, 138, 48)]
        # Populate dense overlapping lobed leaves around twig tips & midpoints
        for _ in range(44):
            s = rng.choice(stems)
            t = rng.uniform(0.28, 1.05)
            bx = s[0][0] + (s[1][0] - s[0][0]) * t + rng.uniform(-34, 34)
            by = s[0][1] + (s[1][1] - s[0][1]) * t + rng.uniform(-34, 34)
            if math.hypot(bx - 256, by - 256) > 205:
                continue
            ang = math.atan2(by - 400, bx - 256) + rng.uniform(-0.85, 0.85)
            col = rng.choice(palette)
            vein = (max(0, col[0] - 24), max(0, col[1] - 24), max(0, col[2] - 18))
            _draw_leaf_shape(d, bx, by, ang, rng.uniform(62, 98), rng.uniform(44, 72), col, vein, lobes=3)

    # Harden alpha edges cleanly (threshold cutout for zero murky halo in Cycles/glTF)
    r, g, b, a = im.split()
    a_bin = a.point(lambda v: 255 if v >= 120 else 0)
    # Dilate RGB slightly outward before masking so bilinear filtering never bleeds black
    rgb_pad = Image.merge("RGB", (r, g, b)).filter(ImageFilter.MaxFilter(3))
    r2, g2, b2 = rgb_pad.split()
    # Keep crisp original interior pixels
    out = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    orig_rgb = Image.merge("RGB", (r, g, b))
    out.paste(rgb_pad, (0, 0))
    out.paste(orig_rgb, (0, 0), a_bin)
    out.putalpha(a_bin)
    out.save(path)


def _find_cjk_font(size):
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ] + glob.glob("/usr/share/fonts/**/*CJK*.ttc", recursive=True) + glob.glob("/usr/share/fonts/**/*Noto*SC*.otf", recursive=True)
    for fp in candidates:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                continue
    return None


def _draw_vector_glyph(draw, ch, cx, cy, s, col, lw):
    """Crisp geometric stroke glyphs for 南 苑 餐 厅 fallback (zero tofu boxes ever!)."""
    hs = s * 0.44
    def line(x0, y0, x1, y1):
        draw.line([(cx + x0 * hs, cy + y0 * hs), (cx + x1 * hs, cy + y1 * hs)], fill=col, width=lw)
    def rect(x0, y0, x1, y1):
        draw.rectangle([cx + x0 * hs, cy + y0 * hs, cx + x1 * hs, cy + y1 * hs], outline=col, width=lw)

    if ch == "南":
        line(-0.85, -0.70, 0.85, -0.70)
        line(0.0, -0.95, 0.0, -0.35)
        line(-0.78, -0.35, -0.78, 0.92)
        line(-0.78, -0.35, 0.78, -0.35)
        line(0.78, -0.35, 0.78, 0.92)
        line(0.78, 0.92, 0.50, 0.84)
        line(-0.32, -0.26, -0.14, 0.04)
        line(0.32, -0.26, 0.14, 0.04)
        line(-0.56, 0.08, 0.56, 0.08)
        line(-0.52, 0.44, 0.52, 0.44)
        line(0.0, 0.08, 0.0, 0.92)
    elif ch == "苑":
        line(-0.86, -0.68, 0.86, -0.68)
        line(-0.38, -0.94, -0.38, -0.46)
        line(0.38, -0.94, 0.38, -0.46)
        # Left 夕
        line(-0.46, -0.36, -0.82, 0.22)
        line(-0.56, -0.12, -0.06, -0.12)
        line(-0.06, -0.12, -0.74, 0.88)
        line(-0.52, 0.18, -0.24, 0.44)
        # Right 卩
        line(0.14, -0.20, 0.78, -0.20)
        line(0.78, -0.20, 0.66, 0.42)
        line(0.66, 0.42, 0.40, 0.38)
        line(0.14, -0.20, 0.14, 0.78)
        line(0.14, 0.78, 0.86, 0.78)
        line(0.86, 0.78, 0.86, 0.54)
    elif ch == "餐":
        line(-0.42, -0.94, -0.42, -0.48)
        line(-0.42, -0.74, -0.08, -0.74)
        line(-0.74, -0.70, -0.84, -0.32)
        line(-0.74, -0.52, -0.18, -0.52)
        line(-0.18, -0.52, -0.76, -0.10)
        line(0.10, -0.82, 0.74, -0.82)
        line(0.74, -0.82, 0.14, -0.26)
        line(0.14, -0.62, 0.78, -0.14)
        # 人
        line(0.0, -0.28, -0.88, 0.18)
        line(0.0, -0.28, 0.88, 0.18)
        # 良
        line(0.0, -0.08, 0.0, 0.10)
        rect(-0.52, 0.10, 0.52, 0.52)
        line(-0.52, 0.31, 0.52, 0.31)
        line(-0.52, 0.52, -0.52, 0.90)
        line(-0.52, 0.90, 0.02, 0.72)
        line(0.10, 0.56, 0.68, 0.92)
        line(0.62, 0.50, 0.28, 0.72)
    elif ch == "厅":
        line(-0.82, -0.78, 0.84, -0.78)
        line(-0.68, -0.78, -0.82, 0.90)
        line(-0.40, -0.20, 0.78, -0.20)
        line(0.18, -0.20, 0.18, 0.88)
        line(0.18, 0.88, -0.12, 0.78)


def gen_nanyuan_sign(out_dir):
    """Dark metallic louvered vertical pylon sign with golden illuminated '南苑餐厅' (photo-4.jpg)."""
    W, H = 512, 1024
    alb = Image.new("RGB", (W, H), (36, 35, 34))
    em = Image.new("RGB", (W, H), (0, 0, 0))
    da = ImageDraw.Draw(alb)
    de = ImageDraw.Draw(em)

    # Dark horizontal metallic louver slats
    for y in range(0, H, 18):
        da.rectangle([0, y, W, y + 6], fill=(18, 18, 18))
        da.rectangle([0, y + 6, W, y + 10], fill=(58, 55, 52))
    da.rectangle([0, 0, 18, H], fill=(22, 22, 22))
    da.rectangle([W - 18, 0, W, H], fill=(22, 22, 22))

    chars = ["南", "苑", "餐", "厅"]
    font = _find_cjk_font(168)
    gold = (242, 200, 112)
    gold_em = (255, 208, 110)
    for i, ch in enumerate(chars):
        cy = 148 + i * 224
        if font is not None:
            bbox = font.getbbox(ch)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = (W - tw) // 2 - bbox[0]
            ty = cy - th // 2 - bbox[1]
            da.text((tx, ty), ch, font=font, fill=gold)
            de.text((tx, ty), ch, font=font, fill=gold_em)
        else:
            _draw_vector_glyph(da, ch, W // 2, cy, 180, gold, 18)
            _draw_vector_glyph(de, ch, W // 2, cy, 180, gold_em, 18)

    alb.save(os.path.join(out_dir, "canteen_nanyuan_sign.png"))
    em.save(os.path.join(out_dir, "canteen_nanyuan_sign_em.png"))


def gen_retail_strip(out_dir):
    """Illuminated 1F campus retail shopfront fascia inspired by photo-4.jpg."""
    W, H = 1024, 256
    alb = Image.new("RGB", (W, H), (42, 42, 46))
    em = Image.new("RGB", (W, H), (0, 0, 0))
    da = ImageDraw.Draw(alb)
    de = ImageDraw.Draw(em)

    # 3 bright retail bays (warm interior glass + vibrant red/white/green fascia boards)
    bays = [
        (8, 336, (196, 36, 38), (255, 212, 160), "PIZZA"),
        (348, 676, (226, 224, 220), (255, 204, 146), "KFC"),
        (688, 1016, (32, 98, 56), (255, 224, 172), "COFFEE"),
    ]
    for x0, x1, fascia_col, win_col, label in bays:
        # Upper fascia signage board
        da.rectangle([x0, 14, x1, 96], fill=fascia_col)
        de.rectangle([x0 + 6, 20, x1 - 6, 90], fill=tuple(int(c * 0.72) for c in fascia_col))
        # Red accent stripes on middle bay (matching KFC facade in photo-4.jpg)
        if label == "KFC":
            for sx in range(x0 + 18, x1 - 24, 62):
                da.rectangle([sx, 14, sx + 22, 96], fill=(198, 30, 34))
                de.rectangle([sx, 20, sx + 22, 90], fill=(165, 28, 32))
            da.rectangle([x0 + 124, 24, x0 + 204, 88], fill=(192, 26, 30), outline=(250, 250, 250), width=4)
            de.rectangle([x0 + 128, 28, x0 + 200, 84], fill=(220, 42, 46))
        elif label == "PIZZA":
            da.ellipse([x0 + 96, 28, x0 + 236, 84], fill=(242, 240, 236))
            de.ellipse([x0 + 104, 34, x0 + 228, 78], fill=(255, 210, 198))
        else:
            da.rectangle([x0 + 42, 34, x0 + 286, 76], fill=(238, 244, 238))
            de.rectangle([x0 + 48, 38, x0 + 280, 72], fill=(210, 238, 214))

        # Glowing warm interior storefront windows + dark mullions
        da.rectangle([x0 + 8, 108, x1 - 8, 242], fill=win_col)
        de.rectangle([x0 + 10, 110, x1 - 10, 240], fill=tuple(int(c * 0.65) for c in win_col))
        for mx in range(x0 + 8, x1, 64):
            da.rectangle([mx, 104, mx + 8, 246], fill=(32, 32, 36))
            de.rectangle([mx, 104, mx + 8, 246], fill=(0, 0, 0))
        da.rectangle([x0 + 8, 196, x1 - 8, 206], fill=(32, 32, 36))
        de.rectangle([x0 + 8, 196, x1 - 8, 206], fill=(0, 0, 0))

    alb.save(os.path.join(out_dir, "canteen_retail_strip.png"))
    em.save(os.path.join(out_dir, "canteen_retail_strip_em.png"))


def make_contact_sheet(out_dir, sheet_path):
    """Build 2x2 visual QA contact sheet of key generated PBR/atlas/sign textures."""
    cell = 512
    sheet = Image.new("RGB", (cell * 2, cell * 2), (24, 28, 34))
    items = [
        ("ashlar_limestone_albedo.png", (0, 0), False),
        ("granite_slabs_albedo.png", (cell, 0), False),
        ("leaf_plane.png", (0, cell), True),
        ("canteen_nanyuan_sign.png", (cell, cell), False),
    ]
    for fn, (ox, oy), is_rgba in items:
        p = os.path.join(out_dir, fn)
        im = Image.open(p)
        if is_rgba:
            bg = Image.new("RGB", (cell, cell), (52, 68, 92))
            bg.paste(im.resize((cell, cell), Image.Resampling.LANCZOS), (0, 0), im.resize((cell, cell), Image.Resampling.LANCZOS).split()[3])
            sheet.paste(bg, (ox, oy))
        else:
            if fn == "canteen_nanyuan_sign.png":
                im_fit = im.resize((cell // 2, cell), Image.Resampling.LANCZOS)
                sheet.paste(im_fit, (ox + cell // 4, oy))
            else:
                sheet.paste(im.resize((cell, cell), Image.Resampling.LANCZOS), (ox, oy))
    sheet.save(sheet_path, quality=92)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="/tmp/henau_pbr")
    p.add_argument("--size", type=int, default=2048)
    p.add_argument("--contact_sheet", default="")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    size = max(512, args.size)

    gen_ashlar_limestone(args.out_dir, size)
    gen_slate_tiles(args.out_dir, size)
    gen_quay_weathered(args.out_dir, size)
    gen_granite_slabs(args.out_dir, size)
    gen_asphalt(args.out_dir, size)
    gen_dorm_sandstone(args.out_dir, size)
    gen_leaf_atlas(os.path.join(args.out_dir, "leaf_plane.png"), "plane", 701)
    gen_leaf_atlas(os.path.join(args.out_dir, "leaf_willow.png"), "willow", 702)
    gen_leaf_atlas(os.path.join(args.out_dir, "leaf_pine.png"), "pine", 703)
    gen_leaf_atlas(os.path.join(args.out_dir, "leaf_autumn.png"), "autumn", 704)
    gen_nanyuan_sign(args.out_dir)
    gen_retail_strip(args.out_dir)
    if args.contact_sheet:
        make_contact_sheet(args.out_dir, args.contact_sheet)
    print(f"[PBR] Generated all v5 textures (size={size}) in {args.out_dir}")


if __name__ == "__main__":
    main()
