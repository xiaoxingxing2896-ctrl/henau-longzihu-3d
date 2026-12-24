# 河南农业大学（龙子湖校区）3D 影视级全景工程 · v6 实景高程全三维版

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xiaoxingxing2896-ctrl/henau-longzihu-3d/blob/main/blender-colab/HENAU_Longzihu_Colab_Cinema_Studio.ipynb)

在线交互与光追成片画廊：<https://school.wstarx.com>（自动发现并加载 Cloudflare R2 最新的 `henau_longzihu_v6.glb` 与 8 张 Blender Cycles 实景渲染成片）。

> **说明**：`map.henau.edu.cn` 在远程云端环境中无法直连，当前 v6 汇集 **AWS Terrarium Z15 + Open-Meteo 校准高程 DEM**、**2.43×2.10 km Overpass 扩展河道/高架/建筑矢量** 与 **7 张实景/沙盘/雨天参考照片** 重建；Esri 卫星影像仅在数据构建阶段用于树木冠层分析，**不再作为贴图铺在任何 3D 地面上**。

## v6 实景高程全三维核心升级（相对 v5）

| 模块 | v6 建模与材质升级 |
| --- | --- |
| **100% 实景三维地面（零卫星贴图）** | 彻底移除 `HENAU_Terrain_Sat` 卫星墙纸；`HENAU_Terrain_3D` 由 `96×88` 实测平滑 DEM 网格与工程整平算法驱动，按分区直接赋予 `turf_grass_*`、`forest_mulch_*`、`HENAU_RiparianBank`、`HENAU_UrbanPaving` 实体 PBR 材质。 |
| **水系、护岸与跨河高架** | 扩展 `2.43×2.10 km` Overpass 矢量，新增 `贾鲁支河/魏河`、`东侧水塘`、连续石砌护岸（`Shoreline_Revetments`）、河堤土坡与 `东四环 / 京港澳高速 / 明理路 / 河道跨桥` 15 段高架箱梁桥面、护栏与双柱桥墩（`Viaducts_And_Bridges`）。 |
| **场地微地形与铺装构造** | 新增 80 座楼宇散水台基（`buildingAprons`）、西区 18 层高层组团庭院与西北教研广场、23 段绿化中分带与树池石框、6 处中心公园/南湖微地形草坡与石凳休憩圆台、24 个道路交叉口与 22 组斑马线、全量恢复 9 处停车场与南大门白柱铁艺围栏。 |
| **文化山登山系统与山顶观景亭** | `文化山` 抬升至 `18.2 m`，新增 2 条石砌挡土墙弧段、2 条登山石阶步道与山顶圆形石材观景平台 + 八角古典观景亭（`Cultural_Hill_Terraces_And_Summit`）。 |
| **无缝地面与建筑 PBR 库** | 纯 Pillow 程序生成 35 张无缝贴图（含新增 `turf_grass_*`、`paver_brick_*`、`forest_mulch_*`），直连 Principled BSDF 自动内嵌至 Draco `henau_longzihu_v6.glb`；Colab 端自动安装 `fonts-noto-cjk` 保证金色竖排「南苑餐厅」招牌清晰。 |
| **Colab A100 OptiX + GPU OIDN 防黑图** | 避开 Colab NVIDIA 驱动 `580.82` 下 `denoiser="OPTIX"` 置黑通道 Bug，默认采用 **`OPTIX` 硬件光追 + `GPU OpenImageDenoise`**，内置 5 档 1 秒首帧亮度自检、逐帧亮度断言及上传前 Pillow 非黑图拦截。 |

## 目录结构

- `data/fetch_elevation_and_osm.py` → `data/elevation_dem.json`、`data/raw/overpass_v6_wide.json`
- `data/build_campus_data.py` → `data/campus_data.json`（`schema: "v6"`）& `web-studio/campus_compact.json`
- `blender-colab/generate_pbr_textures.py`（纯 Pillow 生成 35 张 PBR / 镂空叶簇 / 招牌贴图）
- `blender-colab/build_henau_blender.py`（Blender 4.2.3 LTS 全三维建模、Cycles 8 机位渲染、GLB/Blend 导出）
- `blender-colab/HENAU_Longzihu_Colab_Cinema_Studio.ipynb`（Google Colab A100 4K 256 spp 一键工作站）
- `web-studio/` & `docs/`（Three.js 实时全景工坊，支持 v6 自动发现、新地面 PBR 材质水合、软渲染智能降帧）

## Colab A100 一键升级 4K 256 spp 成片

1. 点击上方 **Open In Colab**，选择运行时 **A100 GPU（高 RAM）**。
2. 依次运行第 **1–4** 格：自动安装 Blender 4.2.3 LTS + `fonts-noto-cjk`，准备高程与 `2K` PBR 材质，以 `OptiX + GPU OIDN 256 spp` 渲染 8 张 `3840×2160` 成片并导出 `henau_longzihu_v6_a100.blend` / `henau_longzihu_v6.glb`。
3. 在第 **5** 格填入 `UPLOAD_TOKEN`（或 Colab Secret `HENAU_UPLOAD_TOKEN`），自动通过亮度校验并回传至 Cloudflare R2。
