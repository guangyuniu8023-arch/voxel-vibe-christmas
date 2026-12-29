---
name: voxel-vibe-christmas
description: 将抖音爆款「万物皆可 Vibe｜圣诞氛围拉满」（参考视频 7722839311258832137）的 3D 体素圣诞树 / 垂枝粉樱 / 荧光青盆景实景 AR 生长特效、金色飞檐肋骨骨架（Rib-Cage）、3D 线框 CAD 追踪盒与动态读数、真实地面湿倒影与环境反光、楼梯踩点霓虹灯带与弹跳彩球、跨切流星转场、半拍闪回卡点及黑客帝国绿码 ASCII 代码雨溶解尾声，纯本地离线代码（零生图/零生视频 API、100% 纯 CPU 无 GPU 沙箱开箱即用，存在 GPU/OpenGL 时自动启用 ModernGL 加速）应用到任意 1~5+ 张照片或视频，一键直出高清 H.264 MP4 与 3×3 质检图。当用户想把夜景照片或实拍视频做成“3D 体素圣诞树生长 / 万物皆可 Vibe 圣诞氛围拉满 / 实景长出圣诞树与樱花 / 赛博体素植物 AR / 带金色 3D 追踪框和黑客帝国绿码溶解的圣诞视频”时触发本 Skill。
license: MIT
---

# 万物皆可 Vibe · 3D 体素圣诞氛围拉满 (`voxel-vibe-christmas`)

将源自抖音参考视频（`7722839311258832137`）的 **3D 微立方体素圣诞/樱花/盆景 AR 实景生长视觉体系**，纯用本地 Python（**100% 纯 CPU 无 GPU / 无 OpenGL 沙箱开箱即用、零云端生图/生视频 API、100% 离线**；如运行环境装有 GPU 与 OpenGL/ModernGL 则自动加速，亦可传 `--no-gpu` 强制纯 CPU）应用到用户上传的 **1~5+ 张照片或视频**，直出电影级高清 H.264 MP4 与 3×3 标注质检图 `qa_keyframes.jpg`。

## 核心视觉与编舞亮点

1. **8 种雕塑级 3D 微立方体素原型（每棵主树 3,500–8,500 枚独立受光 3D 方块）**：
   - `christmas_pine`：多层墨绿/翠绿松针体素 + 红金亮面彩球 + 暖白螺旋灯串 + 3D 五角星树顶 + 底座红绿金丝带蝴蝶结 3D 礼盒。
   - `red_ribbon_tree`：压轴高耸松树 + 猩红与香槟金双螺旋体素丝带 + 闪耀灯带 + 礼盒群。
   - `champagne_tree`：轻奢霜绿/象牙白/香槟金松树 + 金色螺旋流光 + 礼盒群。
   - `cyan_bonsai`：苍劲深青树干 + 发光荧光青/薄荷绿云朵冠层（配合阶梯金青霓虹灯带与弹跳彩球）。
   - `pink_sakura`：倾斜深褐树干 + 霓虹粉/玫红/雪白垂枝樱花体素瀑布 + 飘落花瓣。
   - `autumn_ginkgo`（金黄银杏）、`frosted_magnolia`（银白霜花灌木）、`mini_pine`（迷你霜松）。
2. **1:1 复刻原片「弹弹的」欠阻尼弹簧生长编舞与 AR 质感**：
   - **地面信标 → 弹性冲天金柱（Stage 0）**：暖金地面光斑点亮，金色中央灯柱带欠阻尼弹簧过冲（弹高再回落）向上冲起，1px 细金 3D 线框 HUD 盒实时贴柱拉升并显示 3 位读数。
   - **逐层弹性伞骨张开（Stage 1）**：6 层上翘飞檐金色肋骨（Rib-Cage）自下而上错峰向外弹性爆开（径向过冲至 ~1.24× 再回弹微颤），伴随金色螺旋星尘光带盘旋上升。
   - **金转彩微立方体素弹跳 + 挤压拉伸 3D 礼盒（Stage 2）**：精致微立方松针体素由暖香槟金过渡至本色，逐颗向外弹跳膨胀；底座 3D 红绿金丝带礼盒以经典体积守恒 Squash & Stretch（先拉高、拍地压扁再弹起定型）错峰落地。
   - **螺旋灯串缠绕 → 延迟高潮星标弹射（Stage 3–4）**：暖白螺旋灯串逐颗点亮、HUD 盒柔和退场留出干净主树，随后顶部 5 角星标以大幅弹性弹跳（0 → 1.45× → 0.88× → 1.00×）与星芒闪耀压轴点亮，并实时同步至湿地面倒影与彩色环境漫反射光斑。
3. **默认「单场景 1 棵大气主圣诞树 + 真实 3D 水平平面锚定 + 像素级前后景遮挡 + 视频动态跟踪」**：
   - **内置纯 CPU 离线 3D 深度与人像分割双引擎（零外网、零磁盘写入）**：随包集成 Apache-2.0 `Depth Anything V2 Small` FP16（5 分片内存重组，~180ms/帧 CPU）与 `PP-HumanSeg V2`（~4ms/帧 CPU），结合霍夫灭点共识与地面深度线性回归（`D(y) = a·y + b`）自动求解真实光学地平线 `horizon_y` 与相机俯仰角 `camera_pitch_deg`；严格在 `content_box` 真实画面区域内定位**真实水平平面**（`∂D/∂y > 0`、`|∂D/∂x| ≈ 0` 的连续地面/走道/广场/庭院/路面/桌面，绝不落到混排画幅的模糊黑边/柱边、竖墙、天空或人脚上）。
   - **人物零遮挡优先选位（明确空地 / 前景人物之后）+ 像素级前后景遮挡**：
     - 选位引擎严格执行**「绝不挡前景人物」硬优先级**：优先把树放在**明确开阔无人的水平空地**（如走道/广场空位），或在空间紧凑时放在**前景人物后方的纵深平面**（让人物通过 `PP-HumanSeg V2` + `Depth Anything V2` 完整挡在圣诞树前方，同时确保 ≥60% 树体与树顶星标清晰露出）；严格拒绝把树落到前景人物脚前或正面遮挡人物主体（即使在未安装 `onnxruntime` 的极简沙箱中，也会自动启用 `cv2.dnn` 运行 `PP-HumanSeg V2` 完成人物避让与前景遮挡）。
     - 树高根据真实深度与小孔透视自动匹配高显眼大气实景比例（`scale ≈ 0.52–0.80`，处于人物后方时自动放大 `1.12–1.24×` 并确保顶部星标与 ≥76% 树冠高耸露出），同时叠加亮底白墙局部景深分离微阴影与前景轮廓暖金逆光裹边，让圣诞树即便在纯白室内墙面或被前景主体局部遮挡时依然一眼吸睛。
   - **视频输入专属锚点平面动态跟踪与逐帧遮挡**：针对视频自动执行前后向稀疏光流（Forward-Backward LK）+ `RANSAC` 平面单应性矩阵（Homography）动态追踪，并逐帧动态更新前景人物与物体遮挡蒙版，手持推拉摇移或行人穿行时树体既牢牢钉在原平面又具备真实动态前后遮挡。
   - 如需原片广场式的多树群组（陪衬迷你松、银杏、霜花灌木等），传入 `--multi-tree` 或在 JSON `anchors` 中自定义即可。
4. **自适应零裁剪画幅 & 按素材自然时长（绝不强撑完 21s 音乐）**：
   - **零裁剪自适应画幅（`--aspect auto` 默认）**：严格保留上传图片/视频的**原始宽高比与完整画面**（如 `1920×1280` 保持 `1920×1280`、`960×1280` 保持 `960×1280`，静图不做伪放大裁剪/伪摇镜，也不强行套暗夜滤镜，100% 保留原片构图与色彩；仅超长边超过 `--max-size 1920` 时等比缩放）。
   - **纯树相关动效默认最纯净**：默认仅叠加与树直接相关的 1:1 弹性生长动效、接触阴影、近地湿倒影与结尾 1.8s 黑客帝国绿码代码雨溶解；**默认关闭**全屏雪花/花瓣粒子、墙面霓虹灯带、天空流星、开场三闪、半拍闪回与暗夜滤镜（如需均可按需开启）。
   - **按素材自然时长，不强播整首歌**：单张照片默认 **`6.8s`**（`5.0s` 完整弹性生长 + 定格，接 `1.8s` 绿码代码雨溶解并平滑淡出音乐；传 `--no-matrix-outro` 时为 `5.0s`）；单段视频自动跟随原视频自身时长（`3.0–21.0s`，末尾保留 `1.8s` 代码雨溶解）；多素材（`2~N` 个）严格 **1 个输入 = 1 幕**，仅在最后一幕末尾接 `1.8s` 代码雨溶解，绝不强行重复凑满 21s。
5. **默认保留 Matrix 绿码 ASCII 溶解尾声（最后 `1.8s`，可用 `--no-matrix-outro` 关闭）**：实景无缝切入荧光绿等宽 ASCII/Hex 代码雨瀑布，自动延续前景人物/物体的前后景遮挡轮廓并逐层消散为孤星渐暗；如希望画面停在实景圣诞树上，传入 `--no-matrix-outro` 即可关闭。

## 工作流

1. **确认用户素材与输出模式**：
   - 接收用户上传的 **1 张或多张照片**（JPG/PNG/WebP/BMP）和/或 **1 段或多段视频**（MP4/MOV/MKV/WebM），支持纯图、纯视频或图文混排。
   - **1 个素材**默认进入 `single`（单图默认 `6.8s` 含结尾 `1.8s` 代码雨，单视频自动跟随原时长 `3.0–21.0s`，仅叠加与树相关的 1:1 弹性生长动效与代码雨尾声，音乐按时长自然淡出）；**2~N 个素材**严格 **1 个输入 = 1 幕**（每张照片 `4.5s`，每段视频跟原长，仅在最终幕末尾附加 `1.8s` 代码雨溶解），不强行重复凑满 21s。
   - 画幅 `--aspect auto` 默认严格保留原始图片/视频的宽高比（**零裁剪**、静图无伪放大摇镜、无默认暗夜滤镜）；也可显式指定 `16:9`、`9:16`、`1.89:1`、`3:4`、`1:1`、`original`。
2. **开箱即用智能随机选位 / 宿主 Agent 可选精控**：
   - **默认零配置即出大片（优先圣诞树，多素材互不重样，绝不挡前景人物）**：**强烈建议默认直接走零配置自动选位**，每张照片或视频会自动通过 `Depth Anything V2` + `PP-HumanSeg V2`（无 `onnxruntime` 时自动走 `cv2.dnn`）识别水平平面与前景人物，优先落位在**明确的开阔空地**或**前景人物后方**（绝不放到前景人物正前方遮挡主体）；1~3 个素材优先随机分配互不重复的 3 款圣诞树（`christmas_pine` / `red_ribbon_tree` / `champagne_tree`），第 4~8 个素材再依次补齐互不重样的粉樱花、青色盆景、金银杏等变体，并在 stdout JSON 输出 `seed`/`archetype`/`x`/`y`/`scale` 便于复现。
   - 仅当用户明确指定要放在某个具体地砖、台阶转角或门廊时，宿主 Agent 才需通过 `--config-file`（Windows PowerShell 下最稳）或 `--config-json` 传入自定义 `anchors`；若手动传坐标，**严禁把树锚点放到前景人物脚前或挡住人物面部/身体**，应放在人物身旁的开阔地面或人物身后更远平面（`y < 人物脚底 y`）。若想开启多棵陪衬树群组可加 `--multi-tree`。
3. **单命令本地离线渲染（100% 纯 CPU 无 GPU 沙箱零安装开箱即用）**：
   - **极简核心依赖（切勿因缺少可选包而中断执行！）**：仅依赖最基础的 `numpy`、`Pillow`、`opencv-python-headless` 与系统 `ffmpeg`（或 `imageio-ffmpeg`）；**完全不依赖 `scipy`，也不强依赖 `onnxruntime` 或 `moderngl`**！当沙箱未安装 `onnxruntime` 或 `moderngl` 时，脚本会自动走纯 CPU 矢量化 3D 渲染与 OpenCV `cv2.dnn` 运行内置 `PP-HumanSeg V2` 完成人物避让与前景遮挡——**严禁因缺少 `onnxruntime`/`scipy`/`moderngl` 而拒绝运行，直接执行 `scripts/render.py` 即可**！若运行环境已预装 `onnxruntime` 或 `moderngl`，脚本会自动启用增强深度平面与 GPU 加速。
   - **Windows 本地工作区**推荐使用 `.\.venv-3d\Scripts\python.exe`（切勿使用会指向应用商店空壳的 `python3`；内置 FFmpeg 9.0.2，无需系统 PATH 中有 `ffmpeg`/`ffprobe`）；Linux / macOS 沙箱直接使用已安装 `requirements.txt` 的 `python3` 即可。
   - 运行时**零外网请求、零向 Skill 目录写入**（临时音频/视频流全部置于系统临时目录）；日志严格输出至 `stderr`，`stdout` 仅输出一条干净的 JSON 汇总结果。

```powershell
# 1. 5 素材 21s 原片同款蒙太奇（Windows 推荐 .venv-3d）
.\.venv-3d\Scripts\python.exe ".agents\skills\voxel-vibe-christmas\scripts\render.py" `
  --inputs "scene1_plaza.jpg" "scene2_stairs.jpg" "scene3_park.jpg" "scene4_facade.jpg" "scene5_street.mp4" `
  --out "output\voxel_montage"

# 2. 单张夜景照 9:16 竖屏 11s 浓缩秀 + 纯程序化音效
.\.venv-3d\Scripts\python.exe ".agents\skills\voxel-vibe-christmas\scripts\render.py" `
  --input "night_street.jpg" `
  --out "output\voxel_single_916" `
  --aspect 9:16 `
  --audio sfx

# 3. 使用 --config-file 精控每场 3D 树位置、原型、礼盒与楼梯霓虹灯带
.\.venv-3d\Scripts\python.exe ".agents\skills\voxel-vibe-christmas\scripts\render.py" `
  --config-file "my_voxel_plan.json" `
  --out "output\voxel_custom"
```

## 宿主 Agent 锚点精控指南 (`--config-file` / `--config-json`)

`--config-file`（推荐）或 `--config-json` 支持顶层参数与逐场景 `scenes` 精控：

```json
{
  "inputs": ["plaza.jpg", "stairs.jpg", "park.jpg", "facade.jpg", "corner.mp4"],
  "mode": "montage",
  "aspect": "16:9",
  "fps": 30,
  "preset": "festive_full",
  "audio_mode": "reference",
  "grade_strength": 0.72,
  "scenes": [
    {
      "index": 0,
      "role": "plaza",
      "tilt_up_intro": true,
      "anchors": [
        {
          "x": 0.50,
          "y": 0.84,
          "scale": 0.54,
          "archetype": "christmas_pine",
          "spawn_t": 0.65,
          "grow_dur": 1.45,
          "gifts": 3,
          "hud_ids": ["380", "200"],
          "show_ribs": true,
          "show_star": true,
          "reflection_strength": 0.60
        },
        {
          "x": 0.23,
          "y": 0.82,
          "scale": 0.28,
          "archetype": "mini_pine",
          "spawn_t": 1.55,
          "grow_dur": 0.95
        },
        {
          "x": 0.77,
          "y": 0.81,
          "scale": 0.34,
          "archetype": "autumn_ginkgo",
          "spawn_t": 1.75,
          "grow_dur": 1.05
        }
      ]
    }
  ]
}
```

### 坐标摆放黄金法则
- **严禁遮挡前景人物**：无论自动选位还是手动传 `anchors`，树都必须落在**明确空旷的水平地面**或**前景人物身后纵深平面**（让人物完整位于树前方），绝不把树放到前景人物脚前挡住主体面部或身体。
- **`(x, y)` 为树底根部接触真实水平平面的归一化屏幕坐标**（`0.0` 为左/顶，`1.0` 为右/底）：
  - `y` 通常落在 **`0.60 ~ 0.91`**（竖屏 `0.58 ~ 0.90`）的广场地砖、人行道、桌面、平台或湿润路面上，底部保留空间给湿地面倒影。
  - `scale` 表示树高占画面高度的比例：自然实景 AR 比例默认按深度与透视景深取 **`0.52 ~ 0.80`**（处于人物后方时自动放大补偿至最高 `0.82`），确保树体大气挺拔、即便被前景遮挡依然一眼显眼且树顶星标不被顶边裁切；如需手动微调可用 `--scale` 或 JSON `anchors[].scale`。
- **场景 2 霓虹灯带 (`neon_strips`)**：每条为 `{"p0": [x0, y0], "p1": [x1, y1], "color_a": [1.0, 0.82, 0.28], "color_b": [0.18, 0.95, 0.98], "phase": 0.0, "width_px": 4.0}`，可沿真实楼梯踏步或建筑斜边摆放，配合 `"bouncing_ball": true`。
- **流星引燃 (`comet_from`)**：给副树设置 `"comet_from": [0.68, 0.42]` 即可在 `spawn_t` 前自动发射一道抛物线魔法流星飞向该树并将其点燃。

## 完整 CLI 与 JSON 参数说明

| CLI 参数 | JSON 字段 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--input`, `-i` | `inputs` | 必填（或用 `--inputs`/JSON） | 单个或可重复传入的照片/视频路径 |
| `--inputs` | `inputs` | 空 | 一次传入 1~5+ 个照片或视频路径 |
| `--config-file`, `--config` | — | 空 | 完整 JSON 配置文件路径（Windows PowerShell 强烈推荐） |
| `--config-json` | — | 空 | 内联 JSON 配置字符串 |
| `--out`, `-o` | `out` | 必填 | 输出目录（生成 `output.mp4` + `qa_keyframes.jpg`）或直接 `.mp4` 路径 |
| `--mode` | `mode` | `auto` | `auto`（1 素材=`single`；2+ 素材=`montage`，严格 1 输入 = 1 幕）、`montage`、`single` |
| `--aspect` | `aspect` | `auto` | `auto`（零裁剪自适应原素材比例，长边 `<=1920`）、`16:9`、`9:16`、`1.89:1`、`3:4`、`1:1`、`original` |
| `--fps` | `fps` | `30` | 输出帧率（推荐 `30`，支持 `25`、`30`、`60`） |
| `--duration` | `duration` | 自适应 | 可选总时长覆盖（秒）；不填则单图=`6.8s`（含 `1.8s` 代码雨；关闭代码雨为 `5.0s`）、单视频=跟随原视频时长（`3.0–21.0s`）、多素材=各幕自然求和 + 末尾 `1.8s` 代码雨 |
| `--preset` | `preset` | `festive_full` | 视觉预设：`festive_full`（原片全套）、`christmas_pure`（纯圣诞树群）、`sakura_night`（夜樱盛典）、`cyber_bonsai`（赛博青盆景） |
| `--archetype` | `archetype` | 优先圣诞树随机 | 主树原型覆盖（默认优先随机抽取 3 款圣诞树 `christmas_pine` / `red_ribbon_tree` / `champagne_tree`，多素材保证互不重样，第 4+ 素材依次补齐粉樱/青盆景/银杏等；也可显式指定 8 种 `SUPPORTED_ARCHETYPES` 之一） |
| `--scale` | `scale` | 自动高显眼透视（`0.52–0.80`） | 可选树高比例覆盖/缩放倍率（默认按 3D 深度、小孔透视与遮挡补偿自动给大气显眼尺寸） |
| `--multi-tree` | `multi_tree` | 关闭（单主树） | 开启每场景多棵陪衬树群组（默认关闭，每个画面只干净加载 1 棵主树） |
| `--audio` | `audio_mode` | `reference` | `reference`（从 `0.00s` 起播并按视频自然时长平滑淡出）、`bgm`、`sfx`、`original`、`mix`、`mute` |
| `--bgm` | `bgm_path` | 空 | 自定义外部音频路径（自动切换音频模式为 `bgm`，显式传 `--audio mix` 时混音） |
| `--bgm-volume` | `bgm_volume` | `1.0` | 背景音乐音量倍率 |
| `--sfx-volume` | `sfx_volume` | `0.45` | 程序化魔法音效音量倍率 |
| `--grade` | `grade_strength` | `0.0` | 可选暗夜蓝调/暖金电影调色强度（`0.0 ~ 1.0`，默认 `0.0` 完整保留原素材色彩） |
| `--crf` | `crf` | `18` | H.264 编码质量（越小画质越高，建议 `16~20`） |
| `--seed` | `seed` | `None`（每次随机） | 可选随机种子；不传则每次随机挑选合适地面位置与树种变体，stdout JSON 会打印实际 `seed` 供复现 |
| `--cold-open` | `cold_open: true` | 关闭（可选） | 开启多素材模式开场 0.28s 三连预告快闪（默认关闭） |
| `--flashback` | `flashback: true` | 关闭（可选） | 开启多素材模式中段半拍 0.20s 闪回频闪（默认关闭） |
| `--matrix-outro` | `matrix_outro: true` | 默认开启 | 结尾 1.8s 黑客帝国绿码 ASCII 代码雨溶解与孤星淡出（默认开启，且无缝延续前景遮挡轮廓） |
| `--no-matrix-outro` | `matrix_outro: false` | 关闭代码雨 | 关闭结尾 1.8s Matrix 绿码代码雨，让视频干净定格在实景圣诞树上 |
| `--no-gpu` | `prefer_gpu: false` | 自动检测 | 强制使用纯 CPU 渲染（无 GPU / 未安装 `moderngl` 的沙箱会自动进入纯 CPU 模式，无需手动指定） |
| `--no-occlusion` | `occlusion: false` | 默认开启 | 关闭基于 Depth Anything V2 + PP-HumanSeg V2 的 3D 前后景遮挡合成（默认开启） |
| `--no-qa` | `no_qa: true` | 生成 QA | 跳过生成 3×3 `qa_keyframes.jpg`，仅输出 `output.mp4` |

## 交付前质检清单 (`qa_keyframes.jpg`)

渲染完成后请用读图工具检查与 `output.mp4` 同目录的 3×3 标注质检图 `qa_keyframes.jpg`：
1. **构图与落地感**：确认每棵 3D 树的根部稳稳踩在地面/广场/人行道区域（不悬空于天空、树顶星标未被顶边裁切），下方留有自然柔和的湿地面倒影与彩色环境光斑。
2. **3D 体素与生长细节**：早期帧可见金色飞檐肋骨骨架（Rib-Cage）与金色 3D 线框 CAD 追踪盒及清晰 3 位读数；盛放帧可见立体微立方体素层次、暖白螺旋灯串、星芒辉光与底座 3D 蝴蝶结礼盒。
3. **场景丰富度与转场**：`montage` 模式下确认 Cold-Open 快闪、青色盆景+霓虹灯带、垂枝粉樱、香槟树、闪回/跨切流星与红金丝带压轴大树层次分明，无黑帧或拉伸畸变。
4. **Matrix 绿码溶解尾声**：默认模式下最后两格可见荧光绿等宽 ASCII 代码雨（自然延续前景遮挡轮廓）与漆黑中孤星渐暗；若显式传入 `--no-matrix-outro`，第 9 格展示实景璀璨 3D 圣诞树定格。
5. **音画与输出合规**：确认 `stdout` 返回 `"status": "success"`，H.264 `yuv420p` 偶数分辨率且音画时长严格一致，即可交付 `output.mp4`。

## 随包资源

- `assets/depth-anything-v2-small.onnx.part0..4`（Apache-2.0，共 47.2 MB 分片内存重组）与 `assets/pphumanseg.onnx`（Apache-2.0，6.1 MB）：离线纯 CPU 单目深度估计、水平平面检测与发丝级前景人像遮挡引擎。
- `assets/reference.m4a`：从参考视频 `7722839311258832137` 无损提取的 21.00s AAC 原声配乐。
- `assets/reference_beats.json`：`147.7 BPM` 精确节拍网格、场景切镜点（`0.28, 3.40, 7.04, 10.08, 13.76..14.36, 15.80, 19.20, 21.00s`）与能量曲线。
- `assets/fonts/JetBrainsMono-Bold.ttf` & `SpaceGrotesk-Bold.ttf`（SIL OFL）：用于 3D HUD 读数、Matrix 绿码字符图集与 QA 接触表标注。
