# 河南农业大学（龙子湖校区）3D 影视级全景工程 · v5 A100 电影版

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xiaoxingxing2896-ctrl/henau-longzihu-3d/blob/main/blender-colab/HENAU_Longzihu_Colab_Cinema_Studio.ipynb)

在线交互与 4K 成片画廊：<https://school.wstarx.com>（目前线上默认托管经验证的 **v4** 实景版；一旦 Colab A100 将 `henau_longzihu_v5.glb` 与 8 张 4K 成片回传至 R2，站点将自动切换至 **v5 A100 电影版**）。

> **说明**：`map.henau.edu.cn` 在远程云端构建环境中无法直连（HTTPS 隧道失败 / HTTP 空页面），v5 目前汇集了用户提供的 **7 张实景/沙盘/雨天质感照片** + **Esri World Imagery Z18（~0.49 m/px，4096×3584）真实卫星正射底图** + **OpenStreetMap 全量校准矢量** 重建；如后续补充 3DGS 文件或截图，可继续迭代校准。

## v5 A100 电影版核心升级（相对 v4）

| 模块 | v5 实景与材质校准 |
| --- | --- |
| **南大门三拱凯旋门**（`photo-6` / `photo-7`） | 彻底去除黑屋顶，重建 **3 孔真半圆罗马拱券 + 平滑拱线**、双排凹槽古典柱、横向分格线脚与平顶阶梯女儿墙；配白色入口围栏、南门北侧标志性**椭圆中央绿岛**与无缝连续的雨天湿花岗岩镜面广场倒影。 |
| **镜湖驳岸与主楼拱窗**（`photo-1` / `photo-2` / `photo-3`） | 镜湖与蓝水渠沿岸新建**连续石雕宝瓶栏杆**（倒角无缝转角墩）与**带水位线竖向青苔雨痕的驳岸墙**；主教学/行政楼群升级上层拱窗与双柱巨拱门廊、平滑肋状**暗古铜灰穹顶**（`HENAU_DomeShell`）与深灰菱形石板瓦。 |
| **南苑餐厅英雄细节**（`photo-4`） | L 型淡暖石材翼楼 + 带深青铜幕墙竖挺的二三层玻璃窗（雨天低发光、保留天空倒影）+ 高耸暗金属竖向格栅 **`南苑餐厅` 金字发光招牌塔** + 悬挑玻璃混凝土采光廊架与通透室外台阶 + 一层亮灯商铺门头（倒映于湿花岗岩广场）。 |
| **东区宿舍与西区高层**（`photo-5` / `photo-7`） | 东区 9 座 U/E 型宿舍园上层切换为**淡米黄砂岩 PBR**（`dorm_sandstone_*`）；西区 18 层高层增加奶油色竖向壁柱与退台屋顶冠；繁塔楼新增南向门廊及无遮挡**翠绿草坪**。 |
| **2K PBR 材质库与植物学叶簇** | 纯 Pillow 生成 `2K` 无缝 PBR 贴图（灰米白干挂石材、菱形石板瓦、竖向雨渍驳岸墙、火烧面花岗岩地砖、沥青、淡砂岩）与汉字招牌（Colab 自动安装 `fonts-noto-cjk`）；**3,600 株 5 物种 Alpha-Cutout 交叉弯曲枝叶卡片树木**（法桐 / 垂柳 / 雪松 / 异色法桐 / 红橙秋景灌木）。 |
| **A100 OptiX 管线 & GLB 保护** | 针对 **A100（40 GB VRAM / 80 GB RAM）**：`transparent_max_bounces=24` + **`OptiX RGB_ALBEDO_NORMAL` 降噪** + **8 张 `3840×2160 @ 256 spp`**（新增 `south_gate_rainy`、`mirror_lake_rainy`、`nanyuan_canteen_rainy`）。保存全量 2K `.blend` 后自动精简导出 `< 14 MB` WebGL2 Draco `.glb`。 |

## 目录结构

- `data/build_campus_data.py` → `data/campus_data.json`（v5：3,600 株卫星冠层树木、椭圆绿岛、繁塔南草坪、镜湖驳岸栏杆折线、繁塔南门廊）
- `blender-colab/generate_pbr_textures.py`（纯 Pillow 无 `numpy` 依赖的 2K PBR、512px RGBA 叶簇图集与 `南苑餐厅` / 商铺招牌生成器）
- `blender-colab/fetch_satellite.py`（多线程拉取 Esri Z18/Z17 正射卫星底图与本地米制元数据）
- `blender-colab/build_henau_blender.py`（Blender 4.2/4.3 Cycles OptiX 建模、8 机位 `--showcase`、`--a100_optix`、`.blend` 与 WebGL2 `.glb` 导出）
- `blender-colab/generate_notebook.py` → `blender-colab/HENAU_Longzihu_Colab_Cinema_Studio.ipynb`（Colab A100 一键运行并回传 Cloudflare R2）
- `web-studio/` & `docs/`（Three.js 实时全景工坊，保留 GLB 内嵌 PBR/镂空叶簇贴图，新增 `rainy_day` 天气与 3 个雨景机位，自动识别 R2 最新 `v5 / v4`）

## Colab A100 一键运行与回传

1. 点击顶部 **Open in Colab** 徽章打开笔记本，选择 `代码执行程序 → 更改运行时类型 → A100 GPU（高 RAM）`。
2. 依次运行第 **1–4** 格：拉取 v5 工程并安装 Blender 4.2.3 LTS + `fonts-noto-cjk` → 拼接 Z18 卫星图、重算 3,600 株树木并生成 2K PBR 材质 → 以 **`OptiX 256 spp`** 渲染 **8 张 4K 招牌成片**并导出 `henau_longzihu_v5_a100.blend` / `henau_longzihu_v5.glb`。
3. 在第 **5** 格填入回传口令 `UPLOAD_TOKEN`（或 Colab Secret `HENAU_UPLOAD_TOKEN`），自动上传至 Cloudflare R2（可选第 6 格备份至 Google Drive `HENAU_Longzihu_3D_v5_A100`）。
4. 完成后回到对话回复“**跑完了**”，智能体将拉取核验全部 8 张 4K 成片，`school.wstarx.com` 亦会自动切换至 v5。
