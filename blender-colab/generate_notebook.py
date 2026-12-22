#!/usr/bin/env python3
"""Generate clean nbformat v4 Google Colab GPU Notebook for HENAU Longzihu Cycles Cinema Pipeline."""
import json
import os

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
NB_PATH = os.path.join(OUT_DIR, "HENAU_Longzihu_Colab_Cinema_Studio.ipynb")


def md(lines):
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines]}


def code(lines):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in lines]}


cells = [
    md([
        "# 河南农业大学龙子湖校区 · Colab GPU 影视级光追渲染工作站",
        "",
        "基于真实 **OpenStreetMap** 矢量建筑与水域轮廓（繁塔楼 A–E、第一/二实验楼、图书馆、英林讲堂、创新大厦双塔、南门、南湖、中央镜湖、龙子湖）搭建的 **Blender 4.2 LTS Cycles** 真光线追踪管线。",
        "",
        "### 核心物理特性",
        "- **Nishita 真实大气天空**：精确匹配郑州坐标（34.801°N, 113.816°E），支持 00:00–24:00 任意时刻光照。",
        "- **真光追水面与道路积水反射**：湖水采用 `IOR=1.333` + 透射/波动/雨滴涟漪凹凸；沥青道路与花岗岩广场采用 fBm 积水遮罩驱动 `Roughness (0.84→0.015)` 与 `Coat IOR=1.333`，真实倒映穹顶、灯窗与路灯。",
        "- **AgX 电影色彩管理 + Glare 光学辉光**：导出 `.blend`、`.glb`、`1080p/4K` 静帧及 H.264 `.mp4` 运镜视频。",
        "",
        "> **运行前请在菜单中选择**：`代码执行程序 -> 更改运行时类型 -> T4 / L4 / A100 GPU`",
    ]),
    code([
        "#@title 1. 检查 Colab GPU 并克隆工程仓库",
        "!nvidia-smi || true",
        "import os",
        "REPO_URL = 'https://github.com/xiaoxingxing2896-ctrl/henau-longzihu-3d.git'",
        "if not os.path.exists('/content/henau-longzihu-3d'):",
        "    !git clone {REPO_URL} /content/henau-longzihu-3d",
        "else:",
        "    !git -C /content/henau-longzihu-3d pull --ff-only || true",
        "%cd /content/henau-longzihu-3d/blender-colab",
        "!ls -lh ../data/campus_data.json build_henau_blender.py",
    ]),
    code([
        "#@title 2. 一键安装 Blender 4.2.3 LTS 无头版与 ffmpeg（约 30–60 秒）",
        "import os, shutil",
        "BLENDER_BIN = '/content/blender/blender'",
        "if not os.path.exists(BLENDER_BIN):",
        "    !apt-get -qq update && apt-get -qq install -y xz-utils ffmpeg libx11-6 libxxf86vm1 libxfixes3 libxi6 libxkbcommon0 libsm6 libgl1 libegl1 > /dev/null",
        "    !wget -q --show-progress https://download.blender.org/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz -O /content/blender.tar.xz",
        "    !mkdir -p /content/blender && tar -xf /content/blender.tar.xz -C /content/blender --strip-components=1 && rm /content/blender.tar.xz",
        "if not shutil.which('ffmpeg'):",
        "    !apt-get -qq install -y ffmpeg > /dev/null",
        "!{BLENDER_BIN} --version | head -n 3",
    ]),
    code([
        "#@title 3. (可选) 从 Overpass API 实时刷新最新 OSM 地图数据",
        "REFRESH_OSM = False #@param {type:'boolean'}",
        "if REFRESH_OSM:",
        "    import urllib.request, urllib.parse, json",
        "    q = '[out:json][timeout:60];(way[\"building\"](34.787,113.800,34.804,113.826);way[\"natural\"=\"water\"](34.787,113.800,34.804,113.826);relation[\"natural\"=\"water\"](34.787,113.800,34.804,113.826);way[\"highway\"](34.787,113.800,34.804,113.826);way[\"leisure\"](34.787,113.800,34.804,113.826););out body;>;out skel qt;'",
        "    req = urllib.request.Request('https://overpass-api.de/api/interpreter', data=urllib.parse.urlencode({'data': q}).encode())",
        "    with urllib.request.urlopen(req, timeout=60) as r:",
        "        open('../data/raw/export.json', 'wb').write(r.read())",
        "    !python3 ../data/build_campus_data.py",
        "else:",
        "    print('使用仓库内置已校验实景地图数据: ../data/campus_data.json')",
    ]),
    code([
        "#@title 4. 电影拍摄参数配置 (时间 / 天气 / 积水 / 镜头 / 画质)",
        "TIME_OF_DAY = 20.5 #@param {type:'slider', min:0, max:24, step:0.25}",
        "WEATHER = 'heavy_rain' #@param ['clear', 'overcast', 'light_rain', 'heavy_rain', 'mist', 'snow']",
        "WETNESS_OVERRIDE = 0.94 #@param {type:'slider', min:-1, max:1, step:0.02}",
        "RAIN_OVERRIDE = 0.90 #@param {type:'slider', min:-1, max:1, step:0.02}",
        "FOG_OVERRIDE = 0.42 #@param {type:'slider', min:-1, max:1, step:0.02}",
        "SHOT = 'fanta_rainy_night' #@param ['aerial_panorama', 'exp1_courtyard', 'south_lake', 'longzi_golden', 'library_mirror', 'fanta_rainy_night', 'innovation_towers', 'south_gate', 'all']",
        "RESOLUTION = '1920x1080' #@param ['1280x720', '1920x1080', '2560x1440', '3840x2160']",
        "SAMPLES = 128 #@param [32, 64, 96, 128, 256]",
        "EXPORT_ASSETS = True #@param {type:'boolean'}",
        "RENDER_VIDEO = False #@param {type:'boolean'}",
        "DURATION_SEC = 6 #@param {type:'integer'}",
        "FPS = 24 #@param {type:'integer'}",
        "print(f'Ready: {SHOT} | {TIME_OF_DAY:.2f}h | {WEATHER} | {RESOLUTION} @ {SAMPLES} spp')",
    ]),
    code([
        "#@title 5. 运行 Blender Cycles GPU 建模、光追渲染与结果预览",
        "import glob, os",
        "from IPython.display import Image, Video, display",
        "out_dir = '/content/henau_renders'",
        "os.makedirs(out_dir, exist_ok=True)",
        "flags = f'--data ../data/campus_data.json --out_dir {out_dir} --time {TIME_OF_DAY} --weather {WEATHER} --wetness {WETNESS_OVERRIDE} --rain {RAIN_OVERRIDE} --fog {FOG_OVERRIDE} --shot {SHOT} --resolution {RESOLUTION} --samples {SAMPLES}'",
        "if EXPORT_ASSETS: flags += ' --export_assets'",
        "if RENDER_VIDEO: flags += f' --render_video --duration {DURATION_SEC} --fps {FPS}'",
        "!/content/blender/blender --background --python build_henau_blender.py -- {flags}",
        "if RENDER_VIDEO:",
        "    mp4 = f'{out_dir}/{SHOT}_{WEATHER}.mp4'",
        "    !ffmpeg -y -framerate {FPS} -i {out_dir}/frame_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 {mp4}",
        "    display(Video(mp4, embed=True, width=960))",
        "else:",
        "    for p in sorted(glob.glob(f'{out_dir}/*.png'))[-4:]:",
        "        print('Rendered:', p)",
        "        display(Image(p, width=960))",
    ]),
    code([
        "#@title 6. 批量渲染四大经典光影大片（日间航拍 / 龙子湖金辉 / 镜湖蓝调 / 雨夜积水）",
        "RUN_REEL = False #@param {type:'boolean'}",
        "if RUN_REEL:",
        "    reel_dir = '/content/henau_reel'",
        "    combos = [",
        "        ('aerial_panorama', 15.5, 'clear'),",
        "        ('longzi_golden', 17.75, 'clear'),",
        "        ('library_mirror', 18.75, 'clear'),",
        "        ('fanta_rainy_night', 20.5, 'heavy_rain'),",
        "    ]",
        "    for sh, tm, wt in combos:",
        "        !/content/blender/blender --background --python build_henau_blender.py -- --data ../data/campus_data.json --out_dir {reel_dir} --shot {sh} --time {tm} --weather {wt} --resolution 1920x1080 --samples 96",
        "    print('四大光影渲染完成，输出目录：', reel_dir)",
        "    !ls -lh {reel_dir}",
        "else:",
        "    print('如需一键渲染 4 张经典光影成片，请勾选 RUN_REEL 后运行。')",
    ]),
    code([
        "#@title 7. 打包下载 .blend / .glb / 渲染图或转存 Google Drive",
        "SAVE_TO_DRIVE = False #@param {type:'boolean'}",
        "if SAVE_TO_DRIVE:",
        "    from google.colab import drive",
        "    drive.mount('/content/drive')",
        "    !mkdir -p /content/drive/MyDrive/HENAU_Longzihu_3D",
        "    !cp -r /content/henau_renders/* /content/drive/MyDrive/HENAU_Longzihu_3D/",
        "    print('已同步至 Google Drive: /MyDrive/HENAU_Longzihu_3D')",
        "else:",
        "    print('可选勾选 SAVE_TO_DRIVE 自动保存至云端硬盘，或在左侧文件栏直接下载 /content/henau_renders。')",
    ]),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "colab": {"name": "HENAU_Longzihu_Colab_Cinema_Studio.ipynb", "provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"},
        "accelerator": "GPU",
    },
    "cells": cells,
}

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=2)

print(f"Wrote {NB_PATH} ({os.path.getsize(NB_PATH)} bytes, {len(cells)} cells)")
