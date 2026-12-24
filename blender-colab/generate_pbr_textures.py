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


def _tileable_blur(img, radius):
    """Apply Gaussian blur with periodic edge wrapping so tiles remain seamless."""
    if radius <= 0:
        return img
    w, h = img.size
    pad = min(max(2, int(math.ceil(radius * 3))), w, h)
    canvas = Image.new(img.mode, (w + pad * 2, h + pad * 2))
    canvas.paste(img, (pad, pad))
    canvas.paste(img.crop((w - pad, 0, w, h)), (0, pad))
    canvas.paste(img.crop((0, 0, pad, h)), (pad + w, pad))
    canvas.paste(img.crop((0, h - pad, w, h)), (pad, 0))
    canvas.paste(img.crop((0, 0, w, pad)), (pad, pad + h))
    canvas.paste(img.crop((w - pad, h - pad, w, h)), (0, 0))
    canvas.paste(img.crop((0, h - pad, pad, h)), (pad + w, 0))
    canvas.paste(img.crop((w - pad, 0, w, pad)), (0, pad + h))
    canvas.paste(img.crop((0, 0, pad, pad)), (pad + w, pad + h))
    return canvas.filter(ImageFilter.GaussianBlur(radius)).crop((pad, pad, pad + w, pad + h))


def _remap_l(img, lo, hi):
    """Linearly remap an L-mode image from [0, 255] into [lo, hi]."""
    span = hi - lo
    return img.point([int(round(lo + span * (i / 255.0))) for i in range(256)])


def _clamp_l(img, lo, hi):
    """Clamp an L-mode image into [lo, hi] without compressing existing contrast."""
    return img.point([max(lo, min(hi, i)) for i in range(256)])


def _wrap_offsets(x_min, y_min, x_max, y_max, size):
    """Return minimal toroidal (ox, oy) offsets needed to wrap a shape across tile edges."""
    xs = [0]
    if x_min < 0:
        xs.append(size)
    if x_max >= size:
        xs.append(-size)
    ys = [0]
    if y_min < 0:
        ys.append(size)
    if y_max >= size:
        ys.append(-size)
    return [(ox, oy) for ox in xs for oy in ys]


def gen_turf_grass(out_dir, size):
    """Seamless manicured campus emerald/olive turf with subtle mowing bands and directional micro-blades."""
    macro = make_fbm(size, ((28, 0.52), (12, 0.30), (4, 0.18)), seed=801)
    fine = make_fbm(size, ((6, 0.42), (2.5, 0.34), (1.4, 0.24)), seed=802)
    thatch = make_tileable_noise(size, 1.6, seed=803)

    # Multi-hue base lawn blend: rich deep emerald shadowed turf to warm olive-emerald sunlit patches
    base_macro = apply_tint(macro, (36, 68, 25), (72, 118, 39))
    base_fine = apply_tint(fine, (28, 56, 20), (88, 138, 46))
    albedo = Image.blend(base_macro, base_fine, 0.48)

    # Subtle organic mowing bands (2 full cycles = 4 stripes per tile, strictly periodic)
    mow_vals = [0] * size
    mow_dir = [0.0] * size
    for x in range(size):
        wave = math.cos(2.0 * math.pi * 2.0 * x / size)
        mow_dir[x] = wave
        mow_vals[x] = int(round(128 + 127 * wave))
    mow_row = Image.new("L", (size, 1))
    mow_row.putdata(mow_vals)
    mow_mask = mow_row.resize((size, size), Image.Resampling.NEAREST)
    # Soften stripe contrast organically using macro fBm so it reads natural from aerial and close-up
    mow_warm = apply_tint(macro, (62, 108, 34), (96, 148, 52))
    mow_cool = apply_tint(macro, (30, 68, 27), (58, 108, 40))
    mow_layer = Image.composite(mow_warm, mow_cool, mow_mask)
    albedo = Image.blend(albedo, mow_layer, 0.22)

    # Deep dark thatch crevices in bump and roughness before laying individual blades
    rough = _remap_l(Image.blend(macro, thatch, 0.45), 206, 235)
    bump = _remap_l(Image.blend(fine, thatch, 0.55), 32, 118)

    d_alb = ImageDraw.Draw(albedo)
    d_rgh = ImageDraw.Draw(rough)
    d_bmp = ImageDraw.Draw(bump)
    macro_px = macro.load()

    rng = random.Random(804)
    scale = size / 1024.0
    blade_count = int(26000 * (scale ** 1.65))
    # 3 layered passes: deep shaded under-blades, rich mid emerald blades, crisp sunlit tip blades
    passes = [
        (int(blade_count * 0.42), 0.72, 1.05, ((24, 52, 18), (48, 86, 28)), (214, 235), (64, 138)),
        (int(blade_count * 0.38), 0.85, 1.25, ((44, 88, 28), (78, 128, 40)), (198, 222), (126, 198)),
        (int(blade_count * 0.20), 0.80, 1.30, ((72, 124, 38), (118, 162, 56)), (184, 208), (182, 246)),
    ]
    base_len_lo = max(4.0, 5.5 * scale)
    base_len_hi = max(8.0, 14.0 * scale)
    w_thin = max(1, int(round(1.0 * scale)))
    w_thick = max(1, int(round(1.8 * scale)))

    for count, len_lo_m, len_hi_m, (col_lo, col_hi), (r_lo, r_hi), (b_lo, b_hi) in passes:
        for _ in range(count):
            x0 = rng.uniform(0.0, size)
            y0 = rng.uniform(0.0, size)
            ix = int(x0) % size
            iy = int(y0) % size
            # Subtle directional mow lean + wind swirl noise
            lean = mow_dir[ix] * 0.55 + rng.uniform(-0.85, 0.85)
            ang = -math.pi * 0.5 + lean * 0.82
            length = rng.uniform(base_len_lo * len_lo_m, base_len_hi * len_hi_m)
            x1 = x0 + math.cos(ang) * length
            y1 = y0 + math.sin(ang) * length
            xm = (x0 + x1) * 0.5 + rng.uniform(-1.5, 1.5) * scale
            ym = (y0 + y1) * 0.5
            # Couple blade tone gently to macro patch brightness
            mv = macro_px[ix, iy] / 255.0
            t = max(0.0, min(1.0, 0.55 * rng.random() + 0.45 * mv))
            if rng.random() < 0.024:
                # Sparse dry olive/straw thatch micro-blade for photorealism
                col = (rng.randint(108, 134), rng.randint(114, 136), rng.randint(52, 68))
                rv = rng.randint(218, 235)
                bv = rng.randint(110, 175)
            else:
                col = (
                    int(col_lo[0] + (col_hi[0] - col_lo[0]) * t),
                    int(col_lo[1] + (col_hi[1] - col_lo[1]) * t),
                    int(col_lo[2] + (col_hi[2] - col_lo[2]) * t),
                )
                rv = int(r_hi - (r_hi - r_lo) * t)
                bv = int(b_lo + (b_hi - b_lo) * t)
            bw = w_thick if rng.random() < 0.32 else w_thin
            pad = 0.0 if bw == 1 else (bw - 1) * 0.5
            x_min, x_max = min(x0, xm, x1) - pad, max(x0, xm, x1) + pad
            y_min, y_max = min(y0, ym, y1) - pad, max(y0, ym, y1) + pad
            for ox, oy in _wrap_offsets(x_min, y_min, x_max, y_max, size):
                pts = [(x0 + ox, y0 + oy), (xm + ox, ym + oy), (x1 + ox, y1 + oy)]
                d_alb.line(pts, fill=col, width=bw)
                d_rgh.line(pts, fill=rv, width=bw)
                d_bmp.line(pts, fill=bv, width=bw)

    # Subtle micro-relief polish while keeping crisp blades & full roughness range (0.72..0.92 -> 184..235)
    bump = _tileable_blur(bump, 0.38)
    rough = _clamp_l(_tileable_blur(rough, 0.30), 184, 235)
    albedo.save(os.path.join(out_dir, "turf_grass_albedo.png"))
    rough.save(os.path.join(out_dir, "turf_grass_rough.png"))
    bump.save(os.path.join(out_dir, "turf_grass_bump.png"))


def gen_paver_brick(out_dir, size):
    """Seamless warm pale-ochre/sandstone running-bond permeable campus walkway pavers (16x8, 2:1)."""
    stone_fbm = make_fbm(size, ((18, 0.44), (7, 0.32), (2.2, 0.24)), seed=821)
    pore_noise = make_tileable_noise(size, 1.4, seed=822)
    speckle = make_tileable_noise(size, 1.0, seed=823)
    mortar_fbm = make_fbm(size, ((10, 0.50), (3.5, 0.30), (1.5, 0.20)), seed=824)

    # Recessed sandy-taupe mortar joint bed (filled edge-to-edge so joints wrap identically)
    albedo = apply_tint(mortar_fbm, (84, 76, 65), (124, 114, 98))
    rough = _remap_l(mortar_fbm, 210, 224)  # 0.82..0.88 dry gritty sand joint
    bump = _remap_l(Image.blend(mortar_fbm, speckle, 0.35), 28, 72)

    # Subtle mossy-dust hint in rare mortar patches
    moss_mask = make_fbm(size, ((16, 0.65), (5, 0.35)), seed=825).point(
        lambda v: 0 if v < 152 else min(255, int((v - 152) * 2.2))
    )
    moss_tint = apply_tint(mortar_fbm, (68, 74, 48), (94, 98, 64))
    albedo = Image.composite(Image.blend(albedo, moss_tint, 0.42), albedo, moss_mask)

    # Prepare full-tile permeable sandstone mineral texture to crop per brick (preserves seamless grain)
    brick_grain = Image.blend(stone_fbm, pore_noise, 0.34)
    brick_tex_base = apply_tint(brick_grain, (166, 146, 118), (212, 192, 160))
    # Darken fine sand pores slightly (characteristic of Chinese campus permeable pavers)
    pore_pits = speckle.point(lambda v: 255 if v < 36 else 0)
    pore_dark = apply_tint(brick_grain, (112, 96, 76), (146, 128, 102))
    brick_tex_base = Image.composite(pore_dark, brick_tex_base, pore_pits)

    bump_tex_grain = _remap_l(Image.blend(stone_fbm, pore_noise, 0.48), 182, 232)
    bump_pit_img = Image.new("L", (size, size), 118)
    bump_tex_grain = Image.composite(bump_pit_img, bump_tex_grain, pore_pits)
    rough_tex_grain = _remap_l(Image.blend(stone_fbm, pore_noise, 0.38), 148, 214)

    rows, cols = 16, 8
    row_y = [int(round(r * size / rows)) for r in range(rows + 1)]
    col_x = [int(round(c * size / cols)) for c in range(cols + 1)]
    joint_w = max(2, int(round(size / 256.0)))
    half_jw = max(1, joint_w // 2)
    bevel_w = max(2, int(round(size / 170.0)))

    rng = random.Random(826)
    # Classic warm pale-ochre / sandstone / buff mineral palette variation per brick
    palettes = [
        (198, 178, 146),  # pale warm sandstone
        (190, 164, 128),  # warm ochre buff
        (206, 188, 158),  # light cream limestone-ochre
        (182, 158, 128),  # dusty honey tan
        (192, 162, 132),  # soft muted terracotta-sand
        (178, 162, 136),  # cool khaki sandstone
    ]

    for r in range(rows):
        y0 = row_y[r]
        y1 = row_y[r + 1]
        by0 = y0 + half_jw
        by1 = y1 - (joint_w - half_jw)
        bh = by1 - by0
        if bh <= 4:
            continue
        x_off = (size // (cols * 2)) if (r % 2 == 1) else 0

        for c in range(cols):
            x0 = col_x[c] + x_off
            x1 = col_x[c + 1] + x_off
            bx0 = x0 + half_jw
            bx1 = x1 - (joint_w - half_jw)
            bw = bx1 - bx0
            if bw <= 4:
                continue

            # Deterministic per-brick color, height, roughness, and bevel computed ONCE
            # so wrapped halves at x=0 / x=size match identically!
            base_col = rng.choice(palettes)
            dv = rng.randint(-12, 12)
            dr = rng.randint(-5, 7)
            db = rng.randint(-7, 5)
            tint_col = (
                max(118, min(232, base_col[0] + dv + dr)),
                max(108, min(222, base_col[1] + dv)),
                max(88, min(204, base_col[2] + dv + db)),
            )
            height_off = rng.randint(-16, 14)
            rough_off = rng.randint(-18, 22)

            # Sample mineral grain patch safely wrapped into [0, size)
            sx0 = bx0 % size
            sy0 = by0 % size
            patch_alb = Image.new("RGB", (bw, bh))
            patch_rgh = Image.new("L", (bw, bh))
            patch_bmp = Image.new("L", (bw, bh))
            w_first = min(bw, size - sx0)
            patch_alb.paste(brick_tex_base.crop((sx0, sy0, sx0 + w_first, sy0 + bh)), (0, 0))
            patch_rgh.paste(rough_tex_grain.crop((sx0, sy0, sx0 + w_first, sy0 + bh)), (0, 0))
            patch_bmp.paste(bump_tex_grain.crop((sx0, sy0, sx0 + w_first, sy0 + bh)), (0, 0))
            if w_first < bw:
                w_rem = bw - w_first
                patch_alb.paste(brick_tex_base.crop((0, sy0, w_rem, sy0 + bh)), (w_first, 0))
                patch_rgh.paste(rough_tex_grain.crop((0, sy0, w_rem, sy0 + bh)), (w_first, 0))
                patch_bmp.paste(bump_tex_grain.crop((0, sy0, w_rem, sy0 + bh)), (w_first, 0))

            # Blend per-brick warm mineral tone
            tint_img = Image.new("RGB", (bw, bh), tint_col)
            patch_alb = Image.blend(patch_alb, tint_img, 0.56)

            # Apply per-brick height & roughness shift cleanly
            patch_bmp = patch_bmp.point([max(120, min(244, i + height_off)) for i in range(256)])
            patch_rgh = patch_rgh.point([max(148, min(216, i + rough_off)) for i in range(256)])

            # Chamfered paver bevel profile (outer recessed chamfer -> crisp sandstone shoulder)
            bevel_mask = Image.new("L", (bw, bh), 255)
            d_bm = ImageDraw.Draw(bevel_mask)
            d_pa = ImageDraw.Draw(patch_alb)
            d_pr = ImageDraw.Draw(patch_rgh)
            d_pb = ImageDraw.Draw(patch_bmp)
            rad = max(2, min(6, bevel_w))
            d_bm.rectangle([0, 0, bw - 1, bh - 1], fill=0)
            d_bm.rounded_rectangle([0, 0, bw - 1, bh - 1], radius=rad, fill=255)
            for step in range(bevel_w):
                f = (step + 1) / float(bevel_w + 1)
                inset = step
                if bw - 2 * inset <= 2 or bh - 2 * inset <= 2:
                    break
                # Subtle edge darkening on albedo chamfer so joints read crisp
                edge_col = (
                    int(tint_col[0] * (0.81 + 0.14 * f)),
                    int(tint_col[1] * (0.80 + 0.14 * f)),
                    int(tint_col[2] * (0.78 + 0.14 * f)),
                )
                d_pa.rounded_rectangle(
                    [inset, inset, bw - 1 - inset, bh - 1 - inset],
                    radius=max(1, rad - step // 2),
                    outline=edge_col,
                    width=1,
                )
                d_pb.rounded_rectangle(
                    [inset, inset, bw - 1 - inset, bh - 1 - inset],
                    radius=max(1, rad - step // 2),
                    outline=int(88 + 102 * f + height_off * 0.4),
                    width=1,
                )
                d_pr.rounded_rectangle(
                    [inset, inset, bw - 1 - inset, bh - 1 - inset],
                    radius=max(1, rad - step // 2),
                    outline=int(218 - 32 * f),
                    width=1,
                )

            # Paste with exact horizontal & vertical wrapping
            for ox, oy in _wrap_offsets(bx0, by0, bx1 - 1, by1 - 1, size):
                px = bx0 + ox
                py = by0 + oy
                if px + bw <= 0 or px >= size or py + bh <= 0 or py >= size:
                    continue
                cx0 = max(0, px)
                cy0 = max(0, py)
                cx1 = min(size, px + bw)
                cy1 = min(size, py + bh)
                src = (cx0 - px, cy0 - py, cx1 - px, cy1 - py)
                bm_crop = bevel_mask.crop(src)
                albedo.paste(patch_alb.crop(src), (cx0, cy0), bm_crop)
                rough.paste(patch_rgh.crop(src), (cx0, cy0), bm_crop)
                bump.paste(patch_bmp.crop(src), (cx0, cy0), bm_crop)

    # Fine seamless mineral grain polish + exact stone roughness clamp (0.58..0.88 -> 148..224)
    bump = _tileable_blur(Image.blend(bump, pore_noise, 0.08), 0.42)
    rough = _clamp_l(rough, 148, 224)
    albedo.save(os.path.join(out_dir, "paver_brick_albedo.png"))
    rough.save(os.path.join(out_dir, "paver_brick_rough.png"))
    bump.save(os.path.join(out_dir, "paver_brick_bump.png"))


def _fallen_leaf_poly(cx, cy, ang, length, width):
    """Build pointed elliptical fallen-leaf polygon and midrib endpoint."""
    ca, sa = math.cos(ang), math.sin(ang)
    nx, ny = -sa, ca
    pts = []
    steps = 6
    for i in range(steps + 1):
        t = i / steps
        w = width * 0.5 * math.sin(t * math.pi) ** 0.85
        pts.append((cx + ca * length * (t - 0.5) + nx * w, cy + sa * length * (t - 0.5) + ny * w))
    for i in range(steps, -1, -1):
        t = i / steps
        w = width * 0.5 * math.sin(t * math.pi) ** 0.85
        pts.append((cx + ca * length * (t - 0.5) - nx * w, cy + sa * length * (t - 0.5) - ny * w))
    p0 = (cx - ca * length * 0.46, cy - sa * length * 0.46)
    p1 = (cx + ca * length * 0.44, cy + sa * length * 0.44)
    return pts, p0, p1


def gen_forest_mulch(out_dir, size):
    """Seamless rich organic woodland loam/mulch, dappled moss clusters, bark chips, and fallen leaf litter."""
    macro = make_fbm(size, ((26, 0.50), (10, 0.30), (3.5, 0.20)), seed=841)
    crumb = make_fbm(size, ((6, 0.44), (2.4, 0.34), (1.2, 0.22)), seed=842)
    micro = make_tileable_noise(size, 1.3, seed=843)

    # Damp dark humus to warm earthy brown woodland loam
    soil_a = apply_tint(macro, (34, 24, 17), (76, 54, 36))
    soil_b = apply_tint(crumb, (26, 18, 12), (88, 62, 41))
    albedo = Image.blend(soil_a, soil_b, 0.46)
    bump = _remap_l(Image.blend(crumb, micro, 0.42), 28, 138)
    rough = _remap_l(Image.blend(macro, micro, 0.38), 214, 245)

    # Dappled irregular forest moss clusters (~30% organic coverage)
    moss_raw = make_fbm(size, ((24, 0.58), (9, 0.27), (3.0, 0.15)), seed=844)
    moss_mask = moss_raw.point(
        lambda v: 0 if v < 138 else min(230, int(((v - 138) / 72.0) ** 1.3 * 225))
    )
    moss_alb = apply_tint(Image.blend(crumb, micro, 0.55), (36, 58, 22), (78, 108, 42))
    moss_bmp = _remap_l(Image.blend(crumb, micro, 0.65), 118, 206)
    moss_rgh = _remap_l(micro, 228, 245)
    albedo = Image.composite(moss_alb, albedo, moss_mask)
    bump = Image.composite(moss_bmp, bump, moss_mask)
    rough = Image.composite(moss_rgh, rough, moss_mask)

    d_alb = ImageDraw.Draw(albedo)
    d_bmp = ImageDraw.Draw(bump)
    d_rgh = ImageDraw.Draw(rough)

    rng = random.Random(845)
    scale = size / 1024.0

    # Scattered organic soil clods & bark chips
    chip_count = int(650 * (scale ** 1.5))
    for _ in range(chip_count):
        cx = rng.uniform(0.0, size)
        cy = rng.uniform(0.0, size)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        ln = rng.uniform(6.0, 19.0) * scale
        wd = rng.uniform(2.5, 7.5) * scale
        pts, _, _ = _fallen_leaf_poly(cx, cy, ang, ln, wd)
        col = rng.choice([(46, 32, 22), (62, 42, 28), (78, 52, 34), (38, 28, 19)])
        bv = rng.randint(105, 168)
        rv = rng.randint(218, 244)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        for ox, oy in _wrap_offsets(min(xs), min(ys), max(xs), max(ys), size):
            wpts = [(px + ox, py + oy) for px, py in pts]
            d_alb.polygon(wpts, fill=col)
            d_bmp.polygon(wpts, fill=bv)
            d_rgh.polygon(wpts, fill=rv)

    # Slender fallen twigs
    twig_count = int(110 * (scale ** 1.35))
    tw_lo = max(1, int(round(1.4 * scale)))
    tw_hi = max(2, int(round(3.0 * scale)))
    for _ in range(twig_count):
        x0 = rng.uniform(0.0, size)
        y0 = rng.uniform(0.0, size)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        ln = rng.uniform(22.0, 62.0) * scale
        xm = x0 + math.cos(ang + rng.uniform(-0.18, 0.18)) * ln * 0.5
        ym = y0 + math.sin(ang + rng.uniform(-0.18, 0.18)) * ln * 0.5
        x1 = x0 + math.cos(ang) * ln
        y1 = y0 + math.sin(ang) * ln
        tw = rng.randint(tw_lo, tw_hi)
        col = rng.choice([(58, 42, 28), (72, 54, 36), (48, 36, 25)])
        bv = rng.randint(145, 205)
        rv = rng.randint(220, 242)
        for ox, oy in _wrap_offsets(min(x0, xm, x1) - tw, min(y0, ym, y1) - tw, max(x0, xm, x1) + tw, max(y0, ym, y1) + tw, size):
            pts = [(x0 + ox, y0 + oy), (xm + ox, ym + oy), (x1 + ox, y1 + oy)]
            d_alb.line(pts, fill=col, width=tw)
            d_bmp.line(pts, fill=bv, width=tw)
            d_rgh.line(pts, fill=rv, width=tw)

    # Subtle fallen brown, russet, tan & olive leaf-litter micro-relief
    litter_cluster = make_fbm(size, ((22, 0.60), (8, 0.40)), seed=846)
    cluster_px = litter_cluster.load()
    leaf_palette = [
        (88, 56, 30),   # chestnut brown
        (108, 70, 38),  # warm dry oak brown
        (124, 84, 46),  # dry russet tan
        (68, 78, 36),   # fallen olive leaf
        (86, 86, 44),   # faded yellow-olive
        (56, 40, 25),   # damp decomposed brown
        (128, 94, 48),  # muted ochre accent
        (64, 54, 29),   # dark forest olive
        (76, 54, 34),   # weathered leaf humus
    ]
    d_alb_rgba = ImageDraw.Draw(albedo, "RGBA")
    leaf_count = int(1250 * (scale ** 1.5))
    sh_off = max(1.0, 2.0 * scale)
    vein_w = max(1, int(round(1.0 * scale)))
    placed = 0
    attempts = 0
    while placed < leaf_count and attempts < leaf_count * 3:
        attempts += 1
        cx = rng.uniform(0.0, size)
        cy = rng.uniform(0.0, size)
        # Bias leaf placement gently into natural organic drifts & hollows
        cval = cluster_px[int(cx) % size, int(cy) % size] / 255.0
        if rng.random() > 0.35 + 0.65 * cval:
            continue
        ang = rng.uniform(0.0, 2.0 * math.pi)
        ln = rng.uniform(7.5, 27.0) * scale
        wd = ln * rng.uniform(0.38, 0.68)
        pts, p0, p1 = _fallen_leaf_poly(cx, cy, ang, ln, wd)
        col = rng.choice(leaf_palette)
        dv = rng.randint(-12, 12)
        fill = (
            max(24, min(196, col[0] + dv)),
            max(20, min(176, col[1] + dv)),
            max(14, min(136, col[2] + dv)),
        )
        vein = (max(14, fill[0] - 22), max(12, fill[1] - 20), max(10, fill[2] - 16))
        # Later/top leaves sit higher in bump and slightly drier/less rough than damp loam
        layer_t = placed / max(1, leaf_count - 1)
        bv = int(128 + 94 * layer_t + rng.randint(-14, 14))
        bv = max(102, min(238, bv))
        rv = int(230 - 26 * layer_t + rng.randint(-8, 10))
        rv = max(204, min(245, rv))
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        sh_pts = [(px + sh_off, py + sh_off) for px, py in pts]
        for ox, oy in _wrap_offsets(min(xs) - sh_off, min(ys) - sh_off, max(xs) + sh_off, max(ys) + sh_off, size):
            # Soft translucent AO contact shadow underneath leaf so it nestles into mulch/moss
            d_alb_rgba.polygon([(px + ox, py + oy) for px, py in sh_pts], fill=(16, 11, 7, 105))
            wpts = [(px + ox, py + oy) for px, py in pts]
            d_alb.polygon(wpts, fill=fill)
            d_alb.line([(p0[0] + ox, p0[1] + oy), (p1[0] + ox, p1[1] + oy)], fill=vein, width=vein_w)
            d_bmp.polygon(wpts, fill=bv)
            d_bmp.line([(p0[0] + ox, p0[1] + oy), (p1[0] + ox, p1[1] + oy)], fill=min(248, bv + 14), width=vein_w)
            d_rgh.polygon(wpts, fill=rv)
        placed += 1

    # Organic micro-noise blend & seamless smoothing, full roughness range 0.80..0.96 -> 204..245
    bump = _tileable_blur(Image.blend(bump, micro, 0.14), 0.50)
    rough = _clamp_l(_tileable_blur(rough, 0.35), 204, 245)
    albedo.save(os.path.join(out_dir, "forest_mulch_albedo.png"))
    rough.save(os.path.join(out_dir, "forest_mulch_rough.png"))
    bump.save(os.path.join(out_dir, "forest_mulch_bump.png"))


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
    gen_turf_grass(args.out_dir, size)
    gen_paver_brick(args.out_dir, size)
    gen_forest_mulch(args.out_dir, size)
    gen_leaf_atlas(os.path.join(args.out_dir, "leaf_plane.png"), "plane", 701)
    gen_leaf_atlas(os.path.join(args.out_dir, "leaf_willow.png"), "willow", 702)
    gen_leaf_atlas(os.path.join(args.out_dir, "leaf_pine.png"), "pine", 703)
    gen_leaf_atlas(os.path.join(args.out_dir, "leaf_autumn.png"), "autumn", 704)
    gen_nanyuan_sign(args.out_dir)
    gen_retail_strip(args.out_dir)
    if args.contact_sheet:
        make_contact_sheet(args.out_dir, args.contact_sheet)
    print(f"[PBR] Generated all v6 textures (size={size}) in {args.out_dir}")


if __name__ == "__main__":
    main()
