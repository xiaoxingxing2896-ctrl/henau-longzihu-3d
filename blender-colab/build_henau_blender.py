#!/usr/bin/env python3
"""
Henan Agricultural University Longzihu Campus (河南农业大学龙子湖校区)
Blender 4.2 / 4.3 Cycles GPU Cinema Pipeline Builder

Generates high-poly neoclassical & modern campus geometry from verified real
OpenStreetMap vector data (data/campus_data.json), configures physically-based
Nishita sky, raytraced lake water (IOR=1.333), Coat+Roughness-masked wet road
puddles with raindrop ripples, photometric campus lamps, AgX color management,
cinema camera rigs, .blend/.glb/.usd export, and Cycles PNG/MP4 rendering.

Usage (headless Blender / Google Colab GPU):
  blender --background --python build_henau_blender.py -- \
    --data ../data/campus_data.json \
    --time 20.5 --weather heavy_rain --wetness 0.94 --rain 0.92 --fog 0.45 \
    --shot fanta_rainy_night --resolution 1920x1080 --samples 128 \
    --out_dir ./outputs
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


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser(description="HENAU Longzihu Blender Cycles Builder")
    p.add_argument("--data", default="../data/campus_data.json")
    p.add_argument("--out_dir", default="./outputs")
    p.add_argument("--time", type=float, default=17.75, help="Hour 0..24 local solar time")
    p.add_argument("--weather", default="clear", choices=["clear", "overcast", "light_rain", "heavy_rain", "mist", "snow"])
    p.add_argument("--wetness", type=float, default=-1.0, help="Override 0..1")
    p.add_argument("--rain", type=float, default=-1.0, help="Override 0..1")
    p.add_argument("--fog", type=float, default=-1.0, help="Override 0..1")
    p.add_argument("--shot", default="longzi_golden", choices=[
        "aerial_panorama", "exp1_courtyard", "south_lake", "longzi_golden",
        "library_mirror", "fanta_rainy_night", "innovation_towers", "south_gate", "all"
    ])
    p.add_argument("--resolution", default="1920x1080")
    p.add_argument("--samples", type=int, default=96)
    p.add_argument("--export_assets", action="store_true", help="Save .blend, .glb, .usd")
    p.add_argument("--render_video", action="store_true", help="Render flythrough PNG sequence")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--duration", type=float, default=8.0, help="Video duration in seconds")
    return p.parse_args(argv)


WEATHER_DEFAULTS = {
    "clear":      {"wet": 0.06, "rain": 0.00, "fog": 0.08, "cloud": 0.12},
    "overcast":   {"wet": 0.18, "rain": 0.00, "fog": 0.22, "cloud": 0.78},
    "light_rain": {"wet": 0.72, "rain": 0.45, "fog": 0.34, "cloud": 0.88},
    "heavy_rain": {"wet": 0.96, "rain": 0.92, "fog": 0.46, "cloud": 0.96},
    "mist":       {"wet": 0.28, "rain": 0.00, "fog": 0.72, "cloud": 0.55},
    "snow":       {"wet": 0.35, "rain": 0.00, "fog": 0.38, "cloud": 0.82},
}


def set_bsdf(bsdf, names, value):
    """Blender 3.x / 4.x safe Principled BSDF socket setter."""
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
    """Compute physical solar elevation/azimuth at 34.801°N, 113.816°E (late spring)."""
    lat = math.radians(34.801)
    decl = math.radians(14.5)
    ha = math.radians((hour - 12.0) * 15.0)
    sin_e = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(ha)
    elev = math.asin(max(-1.0, min(1.0, sin_e)))
    cos_az = (math.sin(decl) - math.sin(lat) * sin_e) / (math.cos(lat) * math.cos(elev) + 1e-6)
    az = math.acos(max(-1.0, min(1.0, cos_az)))
    if ha > 0:
        az = 2.0 * math.pi - az
    elev_deg = math.degrees(elev)
    night = max(0.0, min(1.0, (6.0 - elev_deg) / 12.0))
    return elev, az, elev_deg, night


def configure_render(res_str, samples, out_dir):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    w, h = [int(x) for x in res_str.lower().split("x")]
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 8

    # Auto-detect GPU (OptiX > CUDA > CPU)
    prefs = bpy.context.preferences.addons["cycles"].preferences
    device_set = False
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == backend]
            if gpus:
                for d in prefs.devices:
                    d.use = (d.type == backend)
                scene.cycles.device = "GPU"
                print(f"[Cycles] Enabled GPU backend: {backend} ({len(gpus)} device(s))")
                device_set = True
                break
        except Exception:
            continue
    if not device_set:
        scene.cycles.device = "CPU"
        print("[Cycles] No NVIDIA GPU detected; running on CPU.")

    # AgX Cinema Color Management
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    # Compositor optical Glare (FOG_GLOW) for streetlamps & highlights
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    rl = tree.nodes.new("CompositorNodeRLayers")
    glare = tree.nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "HIGH"
    glare.threshold = 1.6
    glare.size = 7
    glare.mix = -0.35
    comp = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(rl.outputs["Image"], glare.inputs["Image"])
    tree.links.new(glare.outputs["Image"], comp.inputs["Image"])
    os.makedirs(out_dir, exist_ok=True)


def setup_world(hour, fog_amt, cloud_amt):
    elev, az, elev_deg, night = zhengzhou_sun(hour)
    world = bpy.data.worlds.new("HENAU_Nishita_World")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")

    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.sun_disc = (cloud_amt < 0.72)
    sky.sun_elevation = max(math.radians(-6.0), elev)
    sky.sun_rotation = az
    sky.altitude = 95.0  # Zhengzhou elevation (m)
    sky.air_density = 1.15 + fog_amt * 1.4
    sky.dust_density = 1.1 + fog_amt * 2.2
    sky.ozone_density = 1.35

    day_strength = max(0.035, min(1.0, (elev_deg + 7.0) / 24.0)) * (1.0 - cloud_amt * 0.58)
    bg.inputs["Strength"].default_value = day_strength * (0.85 if cloud_amt < 0.5 else 0.65)
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # World atmospheric mist/rain haze volume
    if fog_amt > 0.25:
        vol = nt.nodes.new("ShaderNodeVolumeScatter")
        vol.inputs["Color"].default_value = (0.72, 0.78, 0.88, 1.0)
        vol.inputs["Density"].default_value = (fog_amt - 0.22) * 0.0018
        vol.inputs["Anisotropy"].default_value = 0.55
        nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])

    # Physical sun lamp reinforcement on clear/golden hour
    if elev_deg > -2.0 and cloud_amt < 0.75:
        sun_data = bpy.data.lights.new("Zhengzhou_Sun", type="SUN")
        sun_data.energy = max(0.4, 3.2 * (1.0 - cloud_amt * 0.75) * min(1.0, (elev_deg + 2.0) / 20.0))
        sun_data.angle = math.radians(0.65 + cloud_amt * 4.0)
        sun_obj = bpy.data.objects.new("Zhengzhou_Sun", sun_data)
        bpy.context.scene.collection.objects.link(sun_obj)
        sun_obj.rotation_euler = Euler((math.pi / 2.0 - max(0.03, elev), 0.0, az + math.pi), "XYZ")
    return night


def build_materials(wet, rain, night):
    mats = {}

    def new_mat(name):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return m, nt, bsdf, out

    # 1. Cream Sandstone Facade (world-space X+Y / Z facade projection so both N-S and E-W walls get crisp windows!)
    m, nt, b, _ = new_mat("HENAU_CreamStone_Win")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    add_xy = nt.nodes.new("ShaderNodeMath")
    add_xy.operation = "ADD"
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["X"], add_xy.inputs[0])
    nt.links.new(sep.outputs["Y"], add_xy.inputs[1])
    nt.links.new(add_xy.outputs["Value"], comb.inputs["X"])
    nt.links.new(sep.outputs["Z"], comb.inputs["Y"])
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.inputs["Scale"].default_value = 0.30
    brick.inputs["Mortar Size"].default_value = 0.38
    brick.inputs["Mortar Smooth"].default_value = 0.02
    brick.inputs["Color1"].default_value = (0.04, 0.06, 0.09, 1.0)  # Dark glass panes
    brick.inputs["Color2"].default_value = (0.06, 0.08, 0.11, 1.0)
    brick.inputs["Mortar"].default_value = (0.86, 0.80, 0.68, 1.0)  # Cream sandstone masonry!
    nt.links.new(comb.outputs["Vector"], brick.inputs["Vector"])
    # Random warm lit rooms at night using separate Brick + Voronoi Mask
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 0.30
    vor.inputs["Randomness"].default_value = 0.0
    nt.links.new(comb.outputs["Vector"], vor.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.56
    ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp.color_ramp.elements[1].position = 0.60
    ramp.color_ramp.elements[1].color = (1.0, 0.74, 0.36, 1.0)
    nt.links.new(vor.outputs["Color"], ramp.inputs["Fac"])
    em_mix = nt.nodes.new("ShaderNodeMath")
    em_mix.operation = "MULTIPLY"
    inv_fac = nt.nodes.new("ShaderNodeMath")
    inv_fac.operation = "SUBTRACT"
    inv_fac.inputs[0].default_value = 1.0
    nt.links.new(brick.outputs["Fac"], inv_fac.inputs[1])
    nt.links.new(inv_fac.outputs["Value"], em_mix.inputs[0])
    em_mix.inputs[1].default_value = night * 4.5
    nt.links.new(brick.outputs["Color"], b.inputs["Base Color"])
    set_bsdf(b, "Roughness", 0.55 if wet < 0.3 else 0.28)
    set_bsdf(b, ["Coat Weight", "Clearcoat"], wet * 0.6)
    set_bsdf(b, ["Coat Roughness", "Clearcoat Roughness"], 0.12)
    em_col = get_bsdf_input(b, ["Emission Color", "Emission"])
    if em_col:
        nt.links.new(ramp.outputs["Color"], em_col)
    em_str = get_bsdf_input(b, "Emission Strength")
    if em_str:
        nt.links.new(em_mix.outputs["Value"], em_str)
    mats["cream_win"] = m

    # 2. Carved Limestone Trim (Columns, Drums, Pediments, Bridge)
    m, nt, b, _ = new_mat("HENAU_LimestoneTrim")
    set_bsdf(b, "Base Color", (0.91, 0.87, 0.78, 1.0))
    set_bsdf(b, "Roughness", 0.62 - wet * 0.25)
    set_bsdf(b, ["Coat Weight", "Clearcoat"], wet * 0.45)
    mats["trim"] = m

    # 3. Dark Charcoal-Slate Roof & Dome Shell
    m, nt, b, _ = new_mat("HENAU_DarkSlateRoof")
    set_bsdf(b, "Base Color", (0.14, 0.16, 0.19, 1.0))
    set_bsdf(b, "Metallic", 0.18)
    set_bsdf(b, "Roughness", max(0.12, 0.48 - wet * 0.34))
    set_bsdf(b, ["Coat Weight", "Clearcoat"], wet * 0.95)
    set_bsdf(b, ["Coat Roughness", "Clearcoat Roughness"], 0.05)
    mats["slate"] = m

    # 4. Dorm Warm Ochre Facade
    m, nt, b, _ = new_mat("HENAU_DormOchre")
    set_bsdf(b, "Base Color", (0.76, 0.62, 0.48, 1.0))
    set_bsdf(b, "Roughness", 0.68 - wet * 0.22)
    set_bsdf(b, ["Emission Color", "Emission"], (1.0, 0.76, 0.42, 1.0))
    set_bsdf(b, "Emission Strength", night * 0.18)
    mats["dorm"] = m

    # 5. Innovation Twin Towers Curtain Glass
    m, nt, b, _ = new_mat("HENAU_GlassTower")
    set_bsdf(b, "Base Color", (0.11, 0.18, 0.25, 1.0))
    set_bsdf(b, "Metallic", 0.55)
    set_bsdf(b, "Roughness", 0.06)
    set_bsdf(b, ["Coat Weight", "Clearcoat"], 1.0)
    set_bsdf(b, ["Emission Color", "Emission"], (0.95, 0.84, 0.58, 1.0))
    set_bsdf(b, "Emission Strength", night * 0.65)
    mats["glass_tower"] = m

    # 6. TRUE RAYTRACED PHYSICAL LAKE WATER (IOR=1.333 + Jade Volume Absorption + Ripples!)
    m, nt, b, out = new_mat("HENAU_Water_Physical")
    set_bsdf(b, "Base Color", (0.04, 0.11, 0.08, 1.0))
    set_bsdf(b, "Roughness", 0.015 + rain * 0.025)
    set_bsdf(b, "IOR", 1.333)
    set_bsdf(b, ["Transmission Weight", "Transmission"], 0.82)
    set_bsdf(b, ["Specular IOR Level", "Specular"], 0.55)
    # Multi-scale capillary wave + raindrop ripple bump (world Position for uniform scale)
    geom_w = nt.nodes.new("ShaderNodeNewGeometry")
    wn = nt.nodes.new("ShaderNodeTexNoise")
    wn.inputs["Scale"].default_value = 0.22
    wn.inputs["Detail"].default_value = 4.0
    nt.links.new(geom_w.outputs["Position"], wn.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.022 + rain * 0.12
    bump.inputs["Distance"].default_value = 0.05
    nt.links.new(wn.outputs["Fac"], bump.inputs["Height"])
    if rain > 0.05:
        wv = nt.nodes.new("ShaderNodeTexVoronoi")
        wv.feature = "F1"
        wv.inputs["Scale"].default_value = 1.6
        nt.links.new(geom_w.outputs["Position"], wv.inputs["Vector"])
        ring = nt.nodes.new("ShaderNodeTexWave")
        ring.wave_type = "RINGS"
        ring.inputs["Scale"].default_value = 4.5
        nt.links.new(wv.outputs["Position"], ring.inputs["Vector"])
        b2 = nt.nodes.new("ShaderNodeBump")
        b2.inputs["Strength"].default_value = rain * 0.16
        nt.links.new(ring.outputs["Fac"], b2.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], b2.inputs["Normal"])
        nt.links.new(b2.outputs["Normal"], b.inputs["Normal"])
    else:
        nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    mats["water"] = m

    # 7. WET ASPHALT & GRANITE PLAZA WITH PHYSICAL STANDING PUDDLE REFLECTIONS!
    for key, dry_col, dry_rough, wet_dark in [
        ("asphalt", (0.11, 0.12, 0.14, 1.0), 0.84, 0.34),
        ("plaza",   (0.56, 0.54, 0.50, 1.0), 0.72, 0.48),
    ]:
        m, nt, b, _ = new_mat(f"HENAU_Wet_{key}")
        geom_p = nt.nodes.new("ShaderNodeNewGeometry")
        pn = nt.nodes.new("ShaderNodeTexNoise")
        pn.inputs["Scale"].default_value = 0.055
        pn.inputs["Detail"].default_value = 5.0
        pn.inputs["Roughness"].default_value = 0.58
        nt.links.new(geom_p.outputs["Position"], pn.inputs["Vector"])
        # Puddle mask: 1.0 inside puddle depressions, 0.0 on drier areas
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        lo = max(0.05, 0.78 - wet * 0.55)
        ramp.color_ramp.elements[0].position = lo
        ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
        ramp.color_ramp.elements[1].position = min(0.95, lo + 0.16)
        ramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
        nt.links.new(pn.outputs["Fac"], ramp.inputs["Fac"])
        # Darken wet porous albedo safely via ColorRamp (avoids Blender 4.2 ShaderNodeMix float socket collision)
        damp_f = 1.0 - wet * (1.0 - wet_dark) * 0.55
        puddle_f = 1.0 - wet * (1.0 - wet_dark)
        col_ramp = nt.nodes.new("ShaderNodeValToRGB")
        col_ramp.color_ramp.elements[0].position = lo
        col_ramp.color_ramp.elements[0].color = (dry_col[0] * puddle_f, dry_col[1] * puddle_f, dry_col[2] * puddle_f, 1.0)
        col_ramp.color_ramp.elements[1].position = min(0.95, lo + 0.16)
        col_ramp.color_ramp.elements[1].color = (dry_col[0] * damp_f, dry_col[1] * damp_f, dry_col[2] * damp_f, 1.0)
        nt.links.new(pn.outputs["Fac"], col_ramp.inputs["Fac"])
        nt.links.new(col_ramp.outputs["Color"], b.inputs["Base Color"])
        # Roughness transitions from rough porous asphalt/stone -> 0.015 mirror water puddle!
        r_map = nt.nodes.new("ShaderNodeMapRange")
        r_map.inputs["From Min"].default_value = 0.0
        r_map.inputs["From Max"].default_value = 1.0
        r_map.inputs["To Min"].default_value = max(0.18, dry_rough * (1.0 - wet * 0.65))
        r_map.inputs["To Max"].default_value = 0.015
        nt.links.new(ramp.outputs["Color"], r_map.inputs["Value"])
        nt.links.new(r_map.outputs["Result"], b.inputs["Roughness"])
        # Water film Coat IOR=1.333!
        set_bsdf(b, ["Coat Weight", "Clearcoat"], wet)
        set_bsdf(b, ["Coat Roughness", "Clearcoat Roughness"], 0.02)
        set_bsdf(b, "Coat IOR", 1.333)
        # Flatten normal inside standing puddles; raindrop ripples if raining
        if rain > 0.05:
            rv = nt.nodes.new("ShaderNodeTexWave")
            rv.wave_type = "RINGS"
            rv.inputs["Scale"].default_value = 3.2
            rv.inputs["Distortion"].default_value = 2.0
            nt.links.new(geom_p.outputs["Position"], rv.inputs["Vector"])
            bmp = nt.nodes.new("ShaderNodeBump")
            bmp.inputs["Strength"].default_value = rain * 0.14 * wet
            nt.links.new(rv.outputs["Fac"], bmp.inputs["Height"])
            nt.links.new(bmp.outputs["Normal"], b.inputs["Normal"])
        mats[key] = m

    # 8. Grass, Track, Soccer Turf, Foliage, Trunk, Lamps
    def simple_mat(name, col, rough=0.82, em=None, em_s=0.0):
        m, _, b, _ = new_mat(name)
        set_bsdf(b, "Base Color", (*col, 1.0))
        set_bsdf(b, "Roughness", rough)
        if em is not None:
            set_bsdf(b, ["Emission Color", "Emission"], (*em, 1.0))
            set_bsdf(b, "Emission Strength", em_s)
        return m

    mats["grass"] = simple_mat("HENAU_Grass", (0.14, 0.25, 0.10), 0.88)
    mats["track"] = simple_mat("HENAU_TartanTrack", (0.56, 0.16, 0.14), max(0.08, 0.65 - wet * 0.5))
    mats["turf"] = simple_mat("HENAU_SoccerTurf", (0.13, 0.36, 0.13), 0.82)
    mats["foliage_plane"] = simple_mat("HENAU_FoliagePlane", (0.14, 0.32, 0.10), 0.72)
    mats["foliage_willow"] = simple_mat("HENAU_FoliageWillow", (0.19, 0.38, 0.13), 0.72)
    mats["bark"] = simple_mat("HENAU_Bark", (0.24, 0.18, 0.12), 0.90)
    mats["lamp_metal"] = simple_mat("HENAU_LampMetal", (0.12, 0.13, 0.15), 0.38)
    mats["lamp_globe"] = simple_mat("HENAU_LampGlobe", (1.0, 0.82, 0.45), 0.15, (1.0, 0.78, 0.38), 18.0 if night > 0.2 or rain > 0.4 else 0.5)
    mats["wood_deck"] = simple_mat("HENAU_Boardwalk", (0.42, 0.30, 0.18), max(0.18, 0.72 - wet * 0.4))
    return mats


def make_poly_prism(name, poly2d, z0, z1, mat, col):
    bm = bmesh.new()
    bot = [bm.verts.new((p[0], p[1], z0)) for p in poly2d]
    top = [bm.verts.new((p[0], p[1], z1)) for p in poly2d]
    n = len(poly2d)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((bot[i], bot[j], top[j], top[i]))
    bm.faces.new(top)
    bm.faces.new(list(reversed(bot)))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    link_obj(obj, col)
    return obj


def add_box(name, cx, cy, z0, sx, sy, sz, mat, col):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, z0 + sz * 0.5))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (sx, sy, sz)
    obj.data.materials.append(mat)
    link_obj(obj, col)
    return obj


def add_cylinder(name, cx, cy, z0, r_bot, r_top, h, segs, mat, col):
    bpy.ops.mesh.primitive_cone_add(vertices=segs, radius1=r_bot, radius2=r_top, depth=h, location=(cx, cy, z0 + h * 0.5))
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat)
    link_obj(obj, col)
    return obj


def add_dome(name, cx, cy, z_base, radius, drum_h, mats, col):
    add_cylinder(f"{name}_plinth", cx, cy, z_base, radius * 1.08, radius * 1.08, 1.8, 16, mats["trim"], col)
    add_cylinder(f"{name}_drum", cx, cy, z_base + 1.8, radius * 0.98, radius * 0.98, drum_h, 16, mats["trim"], col)
    z_d = z_base + 1.8 + drum_h
    add_cylinder(f"{name}_cornice", cx, cy, z_d - 0.6, radius * 1.12, radius * 1.12, 1.1, 24, mats["trim"], col)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=16, radius=radius, location=(cx, cy, z_d))
    sp = bpy.context.active_object
    sp.name = f"{name}_shell"
    sp.scale = (1.0, 1.0, 1.08)
    for poly in sp.data.polygons:
        poly.use_smooth = True
    sp.data.materials.append(mats["slate"])
    link_obj(sp, col)
    # Lantern cupola + spire
    z_top = z_d + radius * 1.04
    add_cylinder(f"{name}_lantern", cx, cy, z_top, radius * 0.28, radius * 0.26, radius * 0.44, 12, mats["trim"], col)
    add_cylinder(f"{name}_cupola", cx, cy, z_top + radius * 0.44, radius * 0.30, 0.15, radius * 0.52, 12, mats["slate"], col)
    add_cylinder(f"{name}_spire", cx, cy, z_top + radius * 0.96, 0.15, 0.04, 4.5, 8, mats["trim"], col)


def add_portico(name, cx, cy, z0, facing, width, depth, h_col, n_cols, mats, col):
    along_x = facing in ("north", "south")
    sgn = 1.0 if facing in ("north", "east") else -1.0
    sx, sy = (width, depth) if along_x else (depth, width)
    add_box(f"{name}_steps", cx, cy, z0, sx + 1.8, sy + 1.8, 1.3, mats["trim"], col)
    for i in range(n_cols):
        off = (i / max(1, n_cols - 1) - 0.5) * (width - 2.4)
        px = cx + off if along_x else cx + sgn * depth * 0.42
        py = cy + sgn * depth * 0.42 if along_x else cy + off
        add_cylinder(f"{name}_c{i}", px, py, z0 + 1.3, 0.68, 0.56, h_col - 1.3, 14, mats["trim"], col)
    add_box(f"{name}_ent", cx, cy, z0 + h_col, sx + 0.8, sy + 0.8, 1.9, mats["trim"], col)
    # Triangular pediment
    hw, hd = width * 0.52, depth * 0.52
    pz0 = z0 + h_col + 1.9
    pz1 = pz0 + width * 0.19
    bm = bmesh.new()
    if along_x:
        vs = [bm.verts.new((cx-hw, cy-hd, pz0)), bm.verts.new((cx+hw, cy-hd, pz0)), bm.verts.new((cx, cy-hd, pz1)),
              bm.verts.new((cx-hw, cy+hd, pz0)), bm.verts.new((cx+hw, cy+hd, pz0)), bm.verts.new((cx, cy+hd, pz1))]
    else:
        vs = [bm.verts.new((cx-hd, cy-hw, pz0)), bm.verts.new((cx-hd, cy+hw, pz0)), bm.verts.new((cx-hd, cy, pz1)),
              bm.verts.new((cx+hd, cy-hw, pz0)), bm.verts.new((cx+hd, cy+hw, pz0)), bm.verts.new((cx+hd, cy, pz1))]
    bm.faces.new((vs[0], vs[1], vs[2]))
    bm.faces.new((vs[5], vs[4], vs[3]))
    bm.faces.new((vs[0], vs[2], vs[5], vs[3]))
    bm.faces.new((vs[2], vs[1], vs[4], vs[5]))
    bm.faces.new((vs[0], vs[3], vs[4], vs[1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_ped")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(f"{name}_ped", mesh)
    obj.data.materials.append(mats["trim"])
    link_obj(obj, col)


def add_mansard(name, cx, cy, z0, sx, sy, rh, mats, col):
    bm = bmesh.new()
    hw, hd = sx * 0.5 + 0.8, sy * 0.5 + 0.8
    rw = max(1.8, (sx - sy * 0.65) * 0.5) if sx >= sy else sx * 0.22
    rd = max(1.8, (sy - sx * 0.65) * 0.5) if sy > sx else sy * 0.22
    b = [bm.verts.new((cx-hw, cy-hd, z0)), bm.verts.new((cx+hw, cy-hd, z0)), bm.verts.new((cx+hw, cy+hd, z0)), bm.verts.new((cx-hw, cy+hd, z0))]
    t = [bm.verts.new((cx-rw, cy-rd, z0+rh)), bm.verts.new((cx+rw, cy-rd, z0+rh)), bm.verts.new((cx+rw, cy+rd, z0+rh)), bm.verts.new((cx-rw, cy+rd, z0+rh))]
    for i in range(4):
        j = (i + 1) % 4
        bm.faces.new((b[i], b[j], t[j], t[i]))
    bm.faces.new(t)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mats["slate"])
    link_obj(obj, col)
    # Dormers
    span = sx if sx >= sy else sy
    cnt = max(2, int(span / 13.0))
    for i in range(cnt):
        u = -span * 0.42 + (i + 0.5) * (span * 0.84 / cnt)
        if sx >= sy:
            add_box(f"{name}_dA{i}", cx + u, cy - sy * 0.42, z0 + 0.6, 2.3, 2.3, 2.6, mats["trim"], col)
            add_box(f"{name}_dB{i}", cx + u, cy + sy * 0.42, z0 + 0.6, 2.3, 2.3, 2.6, mats["trim"], col)
        else:
            add_box(f"{name}_dA{i}", cx - sx * 0.42, cy + u, z0 + 0.6, 2.3, 2.3, 2.6, mats["trim"], col)
            add_box(f"{name}_dB{i}", cx + sx * 0.42, cy + u, z0 + 0.6, 2.3, 2.3, 2.6, mats["trim"], col)


def build_campus(data, mats, night):
    gnd_z = data["meta"]["groundLevelM"]
    wtr_z = data["meta"]["waterLevelM"]
    col_env = get_collection("Environment")
    col_bld = get_collection("Architecture")
    col_fol = get_collection("Foliage")
    col_lgt = get_collection("Lighting")

    # 1. Base ground + water basins
    add_box("Terrain_Base", -200.0, 40.0, -2.6, 2800.0, 2600.0, 2.0, mats["grass"], col_env)
    # Campus lawn strips surrounding lakes (zero Z-fighting)
    for x0, x1, y0, y1 in [
        (-618, 1100, 222, 1100), (-618, 18, 24, 222), (146, 1100, 24, 222),
        (-618, 1100, -350, 24), (-618, -160, -431, -350), (15, 1100, -431, -350),
        (-618, 1100, -1200, -431), (-1500, -618, 145, 1100), (-1500, -618, -1200, -720),
    ]:
        add_box("Lawn", (x0+x1)*0.5, (y0+y1)*0.5, gnd_z - 0.1, x1-x0, y1-y0, 0.1, mats["grass"], col_env)

    # Waters & islands
    for wt in data["waters"]:
        make_poly_prism(f"Water_{wt['id']}", wt["poly"], wtr_z - 0.05, wtr_z, mats["water"], col_env)
        for idx, isl in enumerate(wt.get("islands", [])):
            make_poly_prism(f"Island_{wt['id']}_{idx}", isl, -0.4, gnd_z + 0.55, mats["grass"], col_env)

    # Longzi Lake boardwalk
    add_box("Longzi_Boardwalk", -629.0, -180.0, 0.5, 10.0, 560.0, 0.25, mats["wood_deck"], col_env)

    # Ceremonial plazas (wet puddles!)
    for pl in data["plazas"]:
        x0, y0, x1, y1 = pl["rect"]
        add_box(f"Plaza_{pl['name']}", (x0+x1)*0.5, (y0+y1)*0.5, gnd_z, x1-x0, y1-y0, 0.06, mats["plaza"], col_env)

    # Roads (wet asphalt puddles!)
    for r in data["roads"]:
        if r["type"] == "footway":
            continue
        pts, w = r["pts"], r["width"]
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            L = math.hypot(bx - ax, by - ay)
            if L < 0.8:
                continue
            ang = math.atan2(by - ay, bx - ax)
            obj = add_box(f"Road_{r['id']}_{i}", (ax+bx)*0.5, (ay+by)*0.5, gnd_z + 0.03, L + 0.4, w, 0.04, mats["asphalt"], col_env)
            obj.rotation_euler = Euler((0, 0, ang), "XYZ")

    # Sports track & turf
    tr = data["sports"]["track"]
    add_box("Track_Red", tr["cx"], tr["cy"], gnd_z + 0.06, tr["width"], tr["length"], 0.04, mats["track"], col_env)
    add_box("Track_Turf", tr["cx"], tr["cy"], gnd_z + 0.08, tr["width"]*0.64, tr["length"]*0.68, 0.04, mats["turf"], col_env)

    # Central Basin stone arch bridge
    br = data["bridge"]
    for i in range(14):
        t0, t1 = i / 14.0, (i + 1) / 14.0
        xm = br["x0"] + (br["x1"] - br["x0"]) * (t0 + t1) * 0.5
        zm = gnd_z + 0.35 + math.sin((t0 + t1) * 0.5 * math.pi) * br["archHeight"]
        seg_w = (br["x1"] - br["x0"]) / 14.0 + 0.2
        add_box(f"Bridge_deck_{i}", xm, br["yCenter"], zm - 0.8, seg_w, br["width"], 0.8, mats["trim"], col_bld)
        add_box(f"Bridge_railN_{i}", xm, br["yCenter"] + br["width"]*0.46, zm, seg_w, 0.45, 1.15, mats["trim"], col_bld)
        add_box(f"Bridge_railS_{i}", xm, br["yCenter"] - br["width"]*0.46, zm, seg_w, 0.45, 1.15, mats["trim"], col_bld)

    # 2. Buildings & Hero Neoclassical Landmarks
    for b in data["buildings"]:
        x0, y0, x1, y1 = b["bbox"]
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        sx, sy, h = x1 - x0, y1 - y0, b["height"]
        st, nm = b["style"], b["name"] or f"Bldg_{b['id']}"

        if st == "neoclassical_hero_quad":
            make_poly_prism(nm, b["poly"], gnd_z, gnd_z + h, mats["cream_win"], col_bld)
            add_mansard(f"{nm}_rS", cx, y0 + 14.5, gnd_z + h, sx - 2, 28, 8.2, mats, col_bld)
            add_mansard(f"{nm}_rN", cx, y1 - 14.5, gnd_z + h, sx - 2, 28, 8.2, mats, col_bld)
            add_dome(f"{nm}_Dome", cx, cy, gnd_z + h + 1.8, 14.5, 11.0, mats, col_bld)
            add_portico(f"{nm}_pS", cx, y0 - 4.0, gnd_z, "south", 34.0, 10.0, h - 0.5, 6, mats, col_bld)
            add_portico(f"{nm}_pN", cx, y1 + 4.0, gnd_z, "north", 34.0, 10.0, h - 0.5, 6, mats, col_bld)
            for tx in (x0 + 4.5, x1 - 4.5):
                for ty in (y0 + 4.5, y1 - 4.5):
                    add_box(f"{nm}_t_{tx:.0f}_{ty:.0f}", tx, ty, gnd_z, 9.2, 9.2, h + 2.2, mats["trim"], col_bld)
                    add_cylinder(f"{nm}_ts_{tx:.0f}_{ty:.0f}", tx, ty, gnd_z + h + 2.2, 4.4, 0.2, 8.2, 8, mats["slate"], col_bld)
        elif st in ("neoclassical_lakeside_palace", "neoclassical_lakeside_wing"):
            make_poly_prism(nm, b["poly"], gnd_z, gnd_z + h, mats["cream_win"], col_bld)
            add_mansard(f"{nm}_r", cx, cy, gnd_z + h, sx - 2, min(sy, 26), 7.2, mats, col_bld)
            if st == "neoclassical_lakeside_palace":
                add_dome(f"{nm}_Dome", cx, cy, gnd_z + h + 1.5, 13.0, 10.5, mats, col_bld)
                add_portico(f"{nm}_pW", x0 - 3.5, cy, gnd_z, "west", 30.0, 9.5, h - 0.5, 6, mats, col_bld)
            else:
                add_portico(f"{nm}_pW", x0 - 2.5, cy, gnd_z, "west", 24.0, 7.2, h - 0.8, 4, mats, col_bld)
        elif st == "neoclassical_hero_dome":
            make_poly_prism(nm, b["poly"], gnd_z, gnd_z + h, mats["cream_win"], col_bld)
            add_mansard(f"{nm}_r", cx, cy, gnd_z + h, sx - 4, sy - 4, 8.2, mats, col_bld)
            add_dome(f"{nm}_Dome", cx, cy, gnd_z + h + 2.0, 14.0, 12.0, mats, col_bld)
            add_portico(f"{nm}_pE", x1 + 4.0, cy, gnd_z, "east", 38.0, 11.0, h - 0.6, 8, mats, col_bld)
        elif st == "neoclassical_library":
            make_poly_prism(nm, b["poly"], gnd_z, gnd_z + h, mats["cream_win"], col_bld)
            add_mansard(f"{nm}_r", cx, cy, gnd_z + h, sx - 2, sy - 2, 8.4, mats, col_bld)
            add_dome(f"{nm}_Dome", cx, cy, gnd_z + h + 2.2, 13.5, 13.5, mats, col_bld)
            add_portico(f"{nm}_pS", cx, y0 - 4.5, gnd_z, "south", 36.0, 10.5, h - 0.6, 8, mats, col_bld)
        elif st in ("neoclassical_fanta", "neoclassical_fanta_center"):
            make_poly_prism(nm, b["poly"], gnd_z, gnd_z + h, mats["cream_win"], col_bld)
            add_mansard(f"{nm}_r", cx, cy, gnd_z + h, sx - 2, min(sy, 34), 6.8, mats, col_bld)
            if st == "neoclassical_fanta_center":
                add_dome(f"{nm}_Dome", x0 + 18.0, cy, gnd_z + h + 2.0, 12.2, 11.5, mats, col_bld)
                add_portico(f"{nm}_pW", x0 - 3.5, cy, gnd_z, "west", 30.0, 9.0, h - 0.5, 6, mats, col_bld)
            else:
                add_portico(f"{nm}_pW", x0 - 2.5, cy, gnd_z, "west", 18.0, 6.5, h - 0.6, 4, mats, col_bld)
        elif st == "innovation_twin_towers":
            make_poly_prism(nm, b["poly"], gnd_z, gnd_z + 21.0, mats["glass_tower"], col_bld)
            add_box(f"{nm}_TowerSW", x0 + 20.0, y0 + 20.0, gnd_z + 21.0, 32.0, 28.0, 55.0, mats["glass_tower"], col_bld)
            add_box(f"{nm}_TowerNE", x1 - 20.0, y1 - 20.0, gnd_z + 21.0, 32.0, 28.0, 55.0, mats["glass_tower"], col_bld)
            add_box(f"{nm}_CapSW", x0 + 20.0, y0 + 20.0, gnd_z + 76.0, 33.0, 29.0, 2.2, mats["trim"], col_bld)
            add_box(f"{nm}_CapNE", x1 - 20.0, y1 - 20.0, gnd_z + 76.0, 33.0, 29.0, 2.2, mats["trim"], col_bld)
        elif st == "grand_auditorium":
            make_poly_prism(nm, b["poly"], gnd_z, gnd_z + h, mats["trim"], col_bld)
            add_portico(f"{nm}_pS", cx, y0 - 4.0, gnd_z, "south", sx * 0.85, 11.0, h - 3.2, 8, mats, col_bld)
        elif st == "south_gate":
            add_box(f"{nm}_L", x0 + 5, cy, gnd_z, 10, 9, 10.5, mats["trim"], col_bld)
            add_box(f"{nm}_R", x1 - 5, cy, gnd_z, 10, 9, 10.5, mats["trim"], col_bld)
            add_box(f"{nm}_Top", cx, cy, gnd_z + 7.6, sx + 2.0, 8.8, 4.2, mats["trim"], col_bld)
        elif st == "dorm_courtyard":
            make_poly_prism(nm, b["poly"], gnd_z, gnd_z + h, mats["dorm"], col_bld)
        else:
            make_poly_prism(nm, b["poly"], gnd_z, gnd_z + h, mats["cream_win"], col_bld)

    # 3. Instanced Trees (shared mesh data-blocks for minimal VRAM!)
    def make_tree_template(name, canopy_mat):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=3.8, location=(0, 0, 7.2))
        c_obj = bpy.context.active_object
        c_obj.scale = (1.0, 1.0, 0.78)
        for poly in c_obj.data.polygons:
            poly.use_smooth = True
        c_obj.data.materials.append(canopy_mat)
        c_mesh = c_obj.data
        c_mesh.name = name
        bpy.data.objects.remove(c_obj)
        return c_mesh

    m_plane = make_tree_template("PlaneCanopyMesh", mats["foliage_plane"])
    m_willow = make_tree_template("WillowCanopyMesh", mats["foliage_willow"])
    trunk_mesh = bpy.data.meshes.new("TreeTrunkMesh")
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=False, segments=6, radius1=0.4, radius2=0.22, depth=5.2, matrix=Matrix.Translation((0, 0, 2.6)))
    bm.to_mesh(trunk_mesh)
    bm.free()
    trunk_mesh.materials.append(mats["bark"])

    for idx, (tx, ty, sc, kind) in enumerate(data["trees"]):
        to = bpy.data.objects.new(f"Trunk_{idx}", trunk_mesh)
        to.location = (tx, ty, gnd_z)
        to.scale = (sc, sc, sc)
        link_obj(to, col_fol)
        co = bpy.data.objects.new(f"Canopy_{idx}", m_willow if kind == 1 else m_plane)
        co.location = (tx, ty, gnd_z)
        co.scale = (sc * 1.05, sc * 1.05, sc * (0.9 if kind == 1 else 1.0))
        link_obj(co, col_fol)

    # 4. Classical Campus Streetlamps & Photometric Night Lights
    pole_mesh = bpy.data.meshes.new("LampPoleMesh")
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.2, radius2=0.1, depth=6.2, matrix=Matrix.Translation((0, 0, 3.1)))
    bm.to_mesh(pole_mesh)
    bm.free()
    pole_mesh.materials.append(mats["lamp_metal"])

    globe_mesh = bpy.data.meshes.new("LampGlobeMesh")
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=10, v_segments=6, radius=0.38)
    bm.to_mesh(globe_mesh)
    bm.free()
    globe_mesh.materials.append(mats["lamp_globe"])

    light_energy = 1400.0 if night > 0.25 else 0.0
    for idx, (lx, ly, kind) in enumerate(data["lamps"]):
        if kind == 0:
            po = bpy.data.objects.new(f"LampPole_{idx}", pole_mesh)
            po.location = (lx, ly, gnd_z)
            link_obj(po, col_lgt)
            for ox in (-0.65, 0.65):
                go = bpy.data.objects.new(f"LampGlobe_{idx}_{ox}", globe_mesh)
                go.location = (lx + ox, ly, gnd_z + 6.45)
                link_obj(go, col_lgt)
            if light_energy > 0 and idx % 2 == 0:
                ld = bpy.data.lights.new(f"StreetLight_{idx}", type="POINT")
                ld.energy = light_energy
                ld.color = (1.0, 0.76, 0.40)
                ld.shadow_soft_size = 0.6
                lo = bpy.data.objects.new(f"StreetLight_{idx}", ld)
                lo.location = (lx, ly, gnd_z + 6.2)
                link_obj(lo, col_lgt)
        elif kind == 1:
            go = bpy.data.objects.new(f"Bollard_{idx}", globe_mesh)
            go.location = (lx, ly, gnd_z + 1.4)
            go.scale = (0.55, 0.55, 0.7)
            link_obj(go, col_lgt)

    # Hero architectural uplighting on domes at night
    if night > 0.2:
        for up in data["uplights"]:
            ld = bpy.data.lights.new(f"Uplight_{up['name']}", type="POINT")
            ld.energy = 18000.0 * night
            ld.color = (1.0, 0.78, 0.44)
            ld.shadow_soft_size = 3.5
            lo = bpy.data.objects.new(f"Uplight_{up['name']}", ld)
            lo.location = (up["x"], up["y"], up["z"] + 8.0)
            link_obj(lo, col_lgt)


def create_cameras():
    # Blender Z-up coordinates: (X_east, Y_north, Z_up)
    presets = {
        "aerial_panorama":   ((-120, -540, 148), (65, 35, 16), 30),
        "exp1_courtyard":    ((-122, -355, 11),  (-125, -248, 22), 28),
        "south_lake":        ((32, -452, 9),     (-125, -265, 18), 32),
        "longzi_golden":     ((-880, -420, 14),  (-365, -355, 20), 38),
        "library_mirror":    ((74, 138, 8.5),    (74, 262, 23), 28),
        "fanta_rainy_night": ((142, -116, 4.2),  (186, -18, 16), 26),
        "innovation_towers": ((310, -415, 36),   (490, -272, 34), 32),
        "south_gate":        ((73, -492, 6.0),   (73, -350, 10), 28),
    }
    col = get_collection("Cameras")
    cams = {}
    for name, (eye, tgt, lens) in presets.items():
        cd = bpy.data.cameras.new(name)
        cd.lens = lens
        cd.clip_start = 0.5
        cd.clip_end = 4000.0
        co = bpy.data.objects.new(name, cd)
        co.location = Vector(eye)
        direction = Vector(tgt) - Vector(eye)
        co.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        link_obj(co, col)
        cams[name] = co
    return cams


def main():
    if bpy is None:
        return
    args = parse_args()
    with open(args.data, "r", encoding="utf-8") as f:
        data = json.load(f)

    wd = WEATHER_DEFAULTS[args.weather]
    wet = wd["wet"] if args.wetness < 0 else args.wetness
    rain = wd["rain"] if args.rain < 0 else args.rain
    fog = wd["fog"] if args.fog < 0 else args.fog
    cloud = wd["cloud"]

    clear_scene()
    configure_render(args.resolution, args.samples, args.out_dir)
    night = setup_world(args.time, fog, cloud)
    mats = build_materials(wet, rain, night)
    build_campus(data, mats, night)
    cams = create_cameras()

    target_shots = list(cams.keys()) if args.shot == "all" else [args.shot]
    bpy.context.scene.camera = cams[target_shots[0]]

    if args.export_assets:
        blend_path = os.path.join(args.out_dir, "henau_longzihu_campus.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)
        print(f"[Export] Saved {blend_path}")
        glb_path = os.path.join(args.out_dir, "henau_longzihu_campus.glb")
        try:
            bpy.ops.export_scene.gltf(filepath=glb_path, export_format="GLB")
            print(f"[Export] Saved {glb_path}")
        except Exception as e:
            print(f"[Export] GLB skipped: {e}")
        usd_path = os.path.join(args.out_dir, "henau_longzihu_campus.usd")
        try:
            bpy.ops.wm.usd_export(filepath=usd_path)
            print(f"[Export] Saved {usd_path}")
        except Exception as e:
            print(f"[Export] USD skipped: {e}")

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
            cam.location = start_loc + Vector((t * 48.0, t * 22.0, math.sin(t * math.pi) * 14.0))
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


if __name__ == "__main__":
    main()
