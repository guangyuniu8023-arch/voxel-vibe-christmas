# voxel-vibe-christmas

将抖音爆款**「万物皆可 Vibe｜圣诞氛围拉满」**（参考视频 `7722839311258832137`）的 3D 体素圣诞树 / 樱花 / 青色盆景实景 AR 生长特效、金色 3D CAD 追踪框、地面湿反射、节拍闪回剪辑与黑客帝国绿码 ASCII 溶解尾声，**纯用本地代码（100% 纯 CPU 无 GPU / 无 OpenGL 沙箱开箱即用、零生图模型、零生视频模型、100% 离线）**应用到任意用户上传的 **1~5+ 张照片或视频**上，直出高清 H.264 MP4 与 3×3 质检接触表的 Agent Skill。

## 核心视觉与动效特性

- **100% 纯 CPU 沙箱就绪的 3D 微立方体素引擎（可选 GPU ModernGL 自动加速）**：
  - 零 GPU / 零 OpenGL / 零 `scipy` / 零强依赖 `onnxruntime`：在无显卡容器/端内 Agent 沙箱中仅凭最基础的 `numpy + Pillow + opencv-python-headless + ffmpeg/imageio-ffmpeg` 即可直接开箱运行全部 3D 体素渲染、OpenCV `cv2.dnn` 人像避让遮挡、湿地面倒影、Bloom 辉光与 Matrix 代码雨（亦可传 `--no-gpu` 显式强制纯 CPU）；当环境预装了可选 `onnxruntime` 或 `moderngl` 时自动启用 Depth Anything V2 深度增强与 OpenGL 加速。
  - 内置 8 种精细雕塑的 3D 体素原型：`christmas_pine`（经典红金彩球圣诞树 + 3D 蝴蝶结礼盒）、`red_ribbon_tree`（红金双螺旋丝带压轴大树）、`champagne_tree`（香槟金雾凇圣诞树）、`cyan_bonsai`（荧光青霓虹盆景）、`pink_sakura`（垂枝霓虹粉樱花）、`autumn_ginkgo`（暖金银杏）、`frosted_magnolia`（银白霜花灌木）、`mini_pine`（陪衬迷你雪松）。
  - **1:1 复刻「弹弹的」欠阻尼弹簧生长编舞**：暖金地面信标 → 弹性过冲升起的金色灯柱与动态拉升 1px 金色 3D HUD 盒 → 6 层上翘飞檐肋骨自下而上弹性爆开与螺旋星尘涡旋 → 暖香槟金渐变为本色的精致微立方体素弹跳涌现 + Squash & Stretch 挤压拉伸 3D 蝴蝶结礼盒 → 螺旋灯串缠绕、HUD 柔和退场 → 高潮 5 角星标大幅弹性弹射点亮，并实时同步至湿地面倒影与彩色环境漫反射光斑。
- **视频锚点平面动态单应性跟踪 & 静图电影感运镜双引擎**：
  - **视频输入**：基于树底座所在真实平面执行前后向稀疏光流（Forward-Backward LK）+ `RANSAC` 平面单应性矩阵（Homography）动态跟踪，逐帧投影真实锚点与局部透视尺度，手持推拉摇移、旋转或走动时树体与倒影始终牢牢锁在原平面上不滑动。
  - **照片输入**：自动生成逼真的手持微漂移、柔和推镜与开场低机位仰拍揭示（Scene 1 Tilt-Up），让静图也拥有真实街拍实景质感。
- **默认大气单主树 + 3D 水平平面锚定 + 像素级前后景遮挡**：
  - 随包集成纯 CPU 离线 Apache-2.0 `Depth Anything V2 Small` FP16（分片内存直载，零磁盘写入）与 `PP-HumanSeg V2` 引擎，自动计算场景 3D 逆深度图、真实水平地面平面图（`∂D/∂y > 0`、`|∂D/∂x| ≈ 0`）与前景人像精细遮罩；结合霍夫灭点共识与深度平面线性回归精准求解地平线 `horizon_y` 与相机俯仰角 `camera_pitch_deg`，严格在有效画面区域 `content_box` 内选位（绝不落到混排画幅的模糊柱边/黑边），按真实透视深度赋予大气实景尺寸（`scale ≈ 0.46–0.70`）。
  - **绝不挡前景人物的智能选位与前后遮挡**：自动识别所有前景人物主体（即使沙箱未装 `onnxruntime`，也会自动走 `cv2.dnn` 运行 `PP-HumanSeg V2`），严格过滤会挡住前景人物的候选点，优先落在**明确开阔空地**或**前景人物身后的纵深平面**；比树更近的前景人物、发丝、背包、长椅、花盆、车体或前景枝叶会自然遮挡在 3D 圣诞树、礼盒、倒影、Bloom 辉光与结尾绿码代码雨前方，背景建筑与远景人物留在树后（视频模式同步逐帧更新动态遮挡）。
  - 默认**优先圣诞树且每个素材互不重样**：1~3 个素材优先从 3 款圣诞树（`christmas_pine` / `red_ribbon_tree` / `champagne_tree`）中随机不重复抽取，第 4~8 个素材再依次补齐不重样的 `pink_sakura` / `cyan_bonsai` / `autumn_ginkgo` / `mini_pine` / `frosted_magnolia`，并在 stdout JSON 输出 `seed`、`perspective`（含 `content_box`）与 `(archetype, x, y, scale)` 便于锁定复现。如需全圣诞树可传 `--preset christmas_pure`，如需多树群组可传 `--multi-tree`。
- **零裁剪自适应画幅 & 纯树相关动效**：
  - **绝不裁剪上传素材**：`--aspect auto` 默认严格按原图/原视频原始比例自适应（静图不做伪放大裁剪/伪摇镜，也不强行套暗夜滤镜，100% 保留原片构图与色彩）。
  - **纯树动效默认零干扰**：默认只保留与树直接相关的 1:1 弹性生长动效、近地接触阴影、湿反射与结尾 `1.8s` 黑客帝国绿码溶解；全屏飘雪/花瓣、墙面霓虹条、天空流星、开场三闪与半拍闪回均默认关闭（需要时再通过对应开关开启）。
  - **按素材自然时长，不强行播完整首音乐**：单图默认 **`6.8s`**（`5.0s` 弹性生长 + 定格 + `1.8s` 代码雨溶解后音乐平滑淡出；传 `--no-matrix-outro` 时为 `5.0s`）；单视频跟随原视频自身时长（`3.0–21.0s`）；多素材严格 1 输入 = 1 幕，仅在末幕末尾接 `1.8s` 代码雨，不重复凑满 21s。
- **默认保留黑客帝国绿码 ASCII 溶解尾声（最后 `1.8s`，可用 `--no-matrix-outro` 关闭）**：实景无缝转入荧光绿等宽 ASCII/Hex 代码雨瀑布，自动延续前景人物/物体的前后景遮挡轮廓并消散为孤星渐暗；如需定格在实景圣诞树上，传入 `--no-matrix-outro` 即可关闭。
- **多模式音频与自定义 BGM 自动卡点**：内置原片 21s 无损提取 AAC 原声（`147.7 BPM` 精准节拍表）、支持传入任意 `--bgm` 自动 FFT 频谱通量检测 BPM 与鼓点并吸附切镜、内置纯 NumPy 程序化魔法铃音/流星/体素弹出/代码雨音效（`--audio sfx`）及原声混音。

## 目录结构

- [`SKILL.md`](./SKILL.md) — Agent 完整工作流、锚点精控指南、CLI / JSON 参数规范与质检标准
- [`scripts/render.py`](./scripts/render.py) — 主 CLI 渲染编排器（Cold-Open / 场景调度 / 跨切流星 / 闪回频闪 / Matrix Outro / 3×3 QA）
- [`scripts/voxel_archetypes.py`](./scripts/voxel_archetypes.py) — 8 种 3D 微立方体素树、礼盒、飞檐肋骨骨架与 3D HUD 盒程序化生成器
- [`scripts/gpu_renderer.py`](./scripts/gpu_renderer.py) — 3D 微立方体素、镜像湿倒影、霓虹灯带与彗星渲染引擎（纯 CPU 矢量化路径免 GPU/OpenGL 开箱即用；环境支持时自动启用 ModernGL 加速）
- [`scripts/matrix_outro.py`](./scripts/matrix_outro.py) — 矢量化等宽霓虹绿 ASCII 代码雨与孤星溶解渲染器
- [`scripts/depth_occlusion.py`](./scripts/depth_occlusion.py) — 纯 CPU 离线 `Depth Anything V2 Small` + `PP-HumanSeg V2` 3D 深度、水平平面检测与前后景 Z-Occlusion 遮挡引擎
- [`scripts/config_schema.py`](./scripts/config_schema.py) — 配置数据模型、零裁剪画幅自适应、3D 平面透视求解与智能锚点摆放
- [`scripts/media_io.py`](./scripts/media_io.py) — 跨平台 FFmpeg 查找/解码/封装、光流平面单应性追踪、前景遮挡合成与多尺度 Bloom 辉光
- [`scripts/audio_engine.py`](./scripts/audio_engine.py) — 原片节拍表、自定义音乐 BPM 检测与程序化圣诞/魔法/Matrix 音效合成
- [`assets/depth-anything-v2-small.onnx.part0..4`](./assets/) & [`assets/pphumanseg.onnx`](./assets/pphumanseg.onnx) — 离线 Apache-2.0 单目深度与人像遮罩模型（纯内存分片重组）
- [`assets/reference.m4a`](./assets/reference.m4a) & [`assets/reference_beats.json`](./assets/reference_beats.json) — 21.00s 原声配乐与 147.7 BPM 精确节拍切镜表
- [`assets/fonts/`](./assets/fonts/) — `JetBrainsMono-Bold.ttf`、`SpaceGrotesk-Bold.ttf`（OFL）
- [`requirements.txt`](./requirements.txt) — Python 依赖列表

## 快速运行

```bash
pip install -r requirements.txt

# 1. 多素材 21 秒原片同款 5 场景蒙太奇（支持照片与视频混排）
python scripts/render.py \
  --inputs "night_plaza.jpg" "stairs.jpg" "park_path.jpg" "facade.jpg" "street_clip.mp4" \
  --out "out/voxel_montage"

# 2. 单张照片 9:16 竖屏 8 秒弹性生长秀（随机寻位 + 随机圣诞树变体 + 纯程序化音效）
python scripts/render.py \
  --input "night_street.jpg" \
  --out "out/voxel_vertical" \
  --aspect 9:16 \
  --audio sfx

# 3. 锁定种子 / 开启多树群组 / 可选 Matrix 绿码溶解尾声 / 自定义 BGM 自动卡点
python scripts/render.py \
  --inputs "clip1.mp4" "clip2.mp4" "clip3.mp4" \
  --out "out/voxel_pure_xmas" \
  --preset christmas_pure \
  --seed 2026 \
  --multi-tree \
  --matrix-outro \
  --bgm "my_christmas_song.mp3"
```

在无 GPU 的 Agent 沙箱 / Linux / macOS 中安装纯 CPU 依赖 `requirements.txt` 即可自动纯 CPU 运行（也可加 `--no-gpu` 显式指定）；在当前 Windows 本地工作区请使用 `.\.venv-3d\Scripts\python.exe` 运行（内置 FFmpeg 9.0.2，无需系统 PATH 含 `ffmpeg`/`ffprobe`）。输出包含 `output.mp4`（H.264 `yuv420p` + AAC）与 3×3 标注质检接触表 `qa_keyframes.jpg`（可用 `--no-qa` 关闭）。
