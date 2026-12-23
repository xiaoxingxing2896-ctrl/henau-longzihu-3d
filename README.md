# 河南农业大学（龙子湖校区）3D 影视级全景工程 · v3

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xiaoxingxing2896-ctrl/henau-longzihu-3d/blob/main/blender-colab/HENAU_Longzihu_Colab_Cinema_Studio.ipynb)

在线交互与 4K 成片画廊：<https://school.wstarx.com>（已升级为 **Three.js v3 实时工坊**，直接加载 Colab GPU 导出的 Draco `.glb` + Z18 正射底图 + 实时镜面水面/积水反射，并内置 5 张 4K Cycles 成片画廊）。

## v3 真实影像精度升级

相比早期粗糙的 OSM 方盒拉伸版本，v3 已对照 **Esri World Imagery Z17/Z18 真实正射卫星影像** 与 **Wikimedia Commons 航拍/龙子湖实景照片** 完成像素级校准：

| 模块 | v3 真实影像与实景校准 |
| --- | --- |
| **地形与底图** | `blender-colab/fetch_satellite.py` 自动拉取并拼接 Z18（`4096×3584`, `~0.49 m/px`）或 Z17 正射底图，`220×192` 网格 1:1 映射，图书馆北侧 **马蹄形文化山** 平滑隆起 `+17.5 m`，四大水体下沉为真湖盆。 |
| **第一实验楼** | 双庭院 + 4 座八角钟楼 + 中央 12 肋穹顶（含牛眼圆窗）+ 南北三角山花门廊。 |
| **第二实验楼** | 3×3 法式曼萨德塔楼网格（4 座大庭院），西立面 3 座高耸折坡塔楼与山花翼楼完整倒映龙子湖。 |
| **行政综合楼** | 彻底替换 OSM 粗糙方盒，重建对称 5+ 殿双庭院新古典宫殿、青蓝采光天窗中庭与十字大厅穹顶。 |
| **图书馆与镜湖** | 三段式采光天窗主楼 + 全校最高穹顶钟塔 + 伸入有机弯月形 **镜湖** 的半圆形花岗岩滨水平台 + 东侧椭圆形林木湖心岛。 |
| **繁塔楼 A–E 与西水渠** | 5 道东西向主翼（4 座开放庭院）+ 主/副双穹顶 + 西侧 **蓝色倒影水渠**（雨夜路灯倒影核心机位）。 |
| **平安大道白色斜拉桥** | 龙子湖上双白色倾斜 A 型桥塔 + 扇形斜拉索 + 桥面钢箱梁。 |
| **校园周边还原** | 西区 27 栋住宅修正为真实 **18 层高层（51–58 m）**；补全英林讲堂西侧缺失的 **6 栋西北教研楼**；补全东区蓝绿网球/篮球场与 `1,559+` 株多簇枝叶植被（含文化山密林）。 |

## 物理光影与材质

- **Nishita 真实大气天空**（郑州 `34.7995°N, 113.8160°E`）+ Compositor **Mist 空气透视**（避免无限世界体积雾吞没阳光）。
- **真 3D 内凹窗洞**：青铜窗框/竖挺 + `IOR=1.52` 反射玻璃 + 内缩暖/冷色亮灯背板（彻底弃用容易拉伸的 Brick 程序贴图）。
- **物理水面与积水反射**：湖水/水渠 `IOR=1.333` + 波纹与雨滴涟漪凹凸；沥青道路与花岗岩广场采用世界坐标 fBm 积水遮罩（`Roughness 0.82 → 0.012`, `Coat IOR=1.333`）。
- **AgX Punchy** 电影色彩管理 + `FOG_GLOW` 光学辉光。

## 目录结构

- `data/build_campus_data.py` → `data/campus_data.json`（v3 校准矢量、地标结构、文化山与斜拉桥参数、1,559+ 树木与灯杆）
- `blender-colab/fetch_satellite.py`（多线程拉取 Esri Z18/Z17 正射卫星底图与精确本地米制元数据）
- `blender-colab/build_henau_blender.py`（Blender 4.2/4.3 Cycles GPU 建模、5 机位 `--showcase` 渲染、打包 `.blend` 与 Draco `.glb` 导出）
- `blender-colab/HENAU_Longzihu_Colab_Cinema_Studio.ipynb`（Colab 一键运行并回传至 `school.wstarx.com` 云端 R2）
- `web-studio/`（WebGL2 在线预览）

## Colab GPU 运行与自动回传

1. 点击顶部 **Open in Colab** 徽章打开笔记本，选择 `T4 / L4 / A100 GPU`。
2. 依次运行第 **1–4** 格：拉取代码 → 安装 Blender 4.2.3 LTS → 拼接 Z18 真实卫星图 → 渲染 5 张经典光影静帧并导出 `.blend` / `.glb`。
3. 在第 **5** 格填入一次性回传口令 `UPLOAD_TOKEN`（或存入 Colab Secrets 的 `HENAU_UPLOAD_TOKEN`），自动通过单次/分片上传写入 Cloudflare R2。
4. 完成后回到对话回复“**跑完了**”，智能体即可直接从 `https://school.wstarx.com/api/colab-list` 拉取全部渲染成片、`.glb` 与 `.blend`。
