# 河南农业大学龙子湖校区 · 影视级 3D 全景拍摄沙盘

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xiaoxingxing2896-ctrl/henau-longzihu-3d/blob/main/blender-colab/HENAU_Longzihu_Colab_Cinema_Studio.ipynb)

基于**真实 OpenStreetMap 矢量地理数据**与实景航拍/湖畔参考影像构建的双引擎影视级 3D 校园场景：

1. **实时 WebGL2 PBR 交互沙盘 (`web-studio/index.html`)**：零外部依赖单文件 HTML，直接在浏览器内实时调控 24 小时郑州市太阳光照、6 种天气预设、路面/广场积水覆盖率、雨滴涟漪、实时镜面反射与 8 条电影运镜预设，支持一键截图与 WebM 视频录制。
2. **Google Colab GPU Blender 4.2 Cycles 光追管线 (`blender-colab/`)**：借助 Colab T4/L4/A100 算力进行全光线追踪渲染，生成 `.blend`、`.glb`、1080p/4K PNG 静帧及 H.264 `.mp4` 航拍成片。

## 真实地图数据与核心地标

数据来源：OpenStreetMap Overpass API (`0.7.62.4`, 2026-12-22，共 `3,794` 节点 / `435` 条路径 / `1` 组多边形关系)，经局部公制坐标变换（原点 `34.7995°N, 113.8160°E`）与 Wikimedia Commons 航拍/湖畔照片交叉校核：

| 地标名称 | OSM ID | 建筑风格 / 物理特征 |
| --- | --- | --- |
| 第一实验楼 | `way/574091419` | 176×84m H 型新古典主义主建筑群、深灰坡顶老虎窗、中央穹顶与四角钟塔、六柱门廊 |
| 第二实验楼 (中/北/南) | `way/1079679065–67` | 205×181m 四合院临湖宫殿群、面朝龙子湖连续山花门廊与倒影穹顶 |
| 行政综合楼 | `way/574091418` | 156×124m 对称新古典主义建筑、东/南八柱门廊、中央穹顶 |
| 图书馆 | `way/574091420` | 112×49m 中轴地标、南向临中央镜湖穹顶主楼与两侧副穹顶 |
| 繁塔楼 A–E 区 | `way/545129412–14`, `1079770663–64` | 133×287m E 型教学实验楼群，C 区中心穹顶与西向柱廊 |
| 英林讲堂（大礼堂） | `way/574392449` | 29.75m 纪念碑式石材立面、巨柱门廊与暖光玻璃中庭 |
| 创新大厦 | `way/1079679064` | 5 层“回”字裙房 + 西南/东北对角双 20 层（约 76m）玻璃幕墙姊妹塔 |
| 南湖 / 中央镜湖 / 龙子湖 | `way/545129411`, `relation/8161792` | 三大真实水域 + 南湖湖心岛 + 中央镜湖石拱桥 + 龙子湖东岸木栈道 |
| 南门 / 运动馆 / 田径场 | `way/1079770665`, `574091417`, `545129417` | 迎宾牌楼门、拱形顶体育馆、400m 塑胶跑道与四座高杆投光灯 |
| 东区园庭宿舍与食堂 | `way/574091402–16`, `1079770647–59` | 青梅园、紫竹园、兰亭园、玉兰园、海棠园、桂花园、牡丹园及第一/二餐厅 |

## 物理反射与光照技术

- **实时 WebGL2 (`web-studio/index.html`)**：
  - `2048×2048` PCF 3×3 软阴影贴图
  - `1024×1024` **真实平面镜像反射 FBO**（绕水面/积水基准面 `Y=0.12m` 镜像摄像机，精确倒映建筑穹顶、窗灯、路灯与天空）
  - **Schlick Fresnel (`IOR=1.333`, `F0=0.02`)** 混合湖体深色吸收与镜像反射，配合多层风浪与降雨同心圆涟漪法线扰动
  - **道路/广场积水着色器**：fBm 积水遮罩物理压暗湿润多孔沥青（`×0.38`），将粗糙度从 `0.84` 过渡至 `0.025`，并实时计算近处 20 盏路灯的 GGX 拉丝镜面高光条带
  - 半分辨率亮部提取 + 高斯模糊 Bloom + **ACES Filmic** 色调映射
- **Blender 4.2 Cycles GPU (`blender-colab/build_henau_blender.py`)**：
  - `ShaderNodeTexSky (NISHITA)` 物理大气模型（海拔 95m，匹配郑州纬度与太阳方位角）
  - 湖水 `Principled BSDF (IOR=1.333, Transmission=0.82)` + 多尺度波纹/雨滴涟漪凹凸
  - 积水沥青/花岗岩 `Coat Weight` + `Coat IOR=1.333` + 动态 `Roughness` 遮罩
  - `AgX - Punchy` 色彩管理 + Compositor `FOG_GLOW` 光学辉光

## 快速开始

### 方式一：本地浏览器直接打开实时 3D 沙盘
双击打开 `web-studio/index.html`（无需联网、无需安装依赖、无需启动服务器）。
- **操作**：拖拽环视 / 滚轮缩放 / `WASD` 飞行 / `Q/E` 升降 / `Space` 切换自动巡航
- **拍摄**：右下/底部切换 8 处经典机位，右侧摄影台调整时间、延时流速、天气、积水、雨雪、雾气、焦距并支持一键 **PNG 截图**与 **WebM 视频录制**。

### 方式二：一键使用 Google Colab GPU 光追渲染
点击顶部 **Open In Colab** 徽章，将运行时切换为 **T4 / L4 / A100 GPU**，按顺序执行单元格即可自动安装 Blender 4.2.3 LTS 并渲染 1080p/4K 光追大片或导出 `.blend` / `.glb`。

## 目录结构

```text
henau-longzihu-3d/
├── data/
│   ├── raw/export.json              # 真实 OpenStreetMap Overpass 原始矢量数据
│   ├── build_campus_data.py         # 纯 Python 地理投影与语义分类编译器
│   └── campus_data.json             # 完整公制蓝图 (供 Blender Cycles 使用)
├── web-studio/
│   ├── campus_compact.json          # 轻量化紧凑数据 (27 KB)
│   └── index.html                   # 零依赖 WebGL2 实时影视级 3D 沙盘
└── blender-colab/
    ├── build_henau_blender.py       # Blender 4.2/4.3 Cycles GPU 全流程建模渲染脚本
    └── HENAU_Longzihu_Colab_Cinema_Studio.ipynb
```
