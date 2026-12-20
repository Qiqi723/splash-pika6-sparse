# Splash · Pika-6 稀疏注意力实验

**[正式 PR #1368](https://github.com/incoai/splash/pull/1368) · [师兄和 Agent 从这里开始](HANDOFF.md) · [H200 接入](H200_REFERENCE.md) · [算法配置](configs/pika6-h200.json)**

克隆本库后运行 `python3 -B tools/verify_handoff.py` 可离线核验样片、日志和配对配置。[正式 PR](PR.md) 基于上游 H3 混合精度分支，Metal 数值测试需 Apple10+ GPU。本库的 `splash/` 和下列成绩对应 12 月 14 日的 M4 实验版。

**M4 上的一组 480p 文生视频对照中，方案 B 将服务端任务时间从 40 分 00 秒降到 34 分 43 秒，节省 317.5 秒（13.2%）。** 去噪阶段省了 318.0 秒，两次 VAE 核心解码只差 2.1 秒。下一步在同一台 M5 上检验 768p 的速度、画面和声音。

[一页汇报 PDF](experiments/2026-12-14-m4-480p/report.pdf) · [完整实验记录](experiments/2026-12-14-m4-480p/README.md) · [M5 实验方案](M5-768p.md) · [方案 B 代码差异](https://github.com/Qiqi723/splash-pika6-sparse/commit/f1f29df559abea14bbdfb8ea3ebeb55ed5052ef6)

| 2026-12-14 · 时间单位为秒 | [Dense 成片](experiments/2026-12-14-m4-480p/Dense.mp4) | [方案 B 成片](experiments/2026-12-14-m4-480p/B.mp4) | 节省 |
|---|---:|---:|---:|
| 服务端任务 | 2,400.110 | 2,082.642 | 317.468 |
| 去噪 | 2,076.178 | 1,758.173 | 318.005 |
| VAE 核心解码 | 310.2 | 308.1 | 2.1 |

同一台 M4（8 核 GPU、16 GB），同一构建与 4-bit 文本编码器。海边金毛跑动，seed 42，832 × 480，4 秒请求，107 帧，带音频。以 Dense 为参照，B 的逐帧平均 PSNR 为 19.34 dB，亮度 SSIM 为 0.7451，音频相关系数为 0.9071。**每组只跑一次。** 成片有差异，需要逆序复测和不同场景的盲评才能判断收益是否稳定、观感是否可接受。

## 方案 B 做了什么

Pika-6 只做六步去噪。前两步、每步开头的两个 DiT block 和 QKFIX 层保留全量注意力。其余符合条件的位置按查询动态选择视频块，用分数均值加 0.7 倍标准差作阈值，同时保护局部时空邻域。保留块按完整注意力计算，跳过块用质心近似并合并残差。目的是减少注意力计算，同时保留远处内容对生成结果的影响。VAE 沿用同一套解码路径。

| 从哪里读代码 | 作用 |
|---|---|
| [VsaTable.mm](splash/runtime/video/ops/VsaTable.mm) · [DenoisingStage.mm](splash/runtime/video/stages/DenoisingStage.mm) | 参数、选块上下限、全量步骤与层 |
| [FastH3Block.mm](splash/runtime/video/stages/FastH3Block.mm) · [vsa.metal](splash/runtime/metal/kernels/video/dit/vsa.metal) | 动态选块、注意力与质心残差合并 |
| [DeviceProfile.hpp](splash/runtime/video/metal/DeviceProfile.hpp) · [families.py](splash/install/families.py) | M4/M5 内核选择、文本编码器位宽 |
| [CPU 测试](splash/dev/tests/engine/video_vsa_sparse_test.mm) · [Metal 测试](splash/dev/tests/engine/video_vsa_residual_metal_test.mm) | 路由、内存计划、残差数值校验 |

## 不用模型即可复查结果

从仓库根目录运行。第一条命令用 Python 3.9+ 标准库校验两段 MP4 的 SHA-256、请求、模型清单和构建指纹、实际路由、帧数、电源采样和分阶段时间。视频指标还需要 FFmpeg、ffprobe、NumPy 和 Pillow，建议为此使用 Python 3.12–3.14。

```sh
python3 tools/check_pair.py
python3 -m venv .venv
.venv/bin/python -m pip install numpy==2.5.2 Pillow==13.0.0
.venv/bin/python tools/eval_pika_sparse.py experiments/2026-12-14-m4-480p/Dense.mp4 experiments/2026-12-14-m4-480p/B.mp4
```

## 在 Apple Silicon 上复跑历史 M4 实验

建议用 Git 克隆到无空格的路径，便于 Make 处理。使用完整 Xcode 和 Metal Toolchain，Python 3.12–3.14。详见 [Splash 构建文档](splash/docs/README.md) 和 [视频接口](splash/docs/video.md)。下列命令均从本仓库根目录开始。

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
export SPLASH_H3_ENCODER=4bit
make -C splash -j6 build/splash build/splash.metallib build/engine-tests/video-vsa-sparse build/engine-tests/video-vsa-residual
splash/build/engine-tests/video-vsa-sparse
MTL_SHADER_VALIDATION=1 splash/build/engine-tests/video-vsa-residual splash/build/splash.metallib
```

先确认具备模型使用权限。仓库不含权重。新机器可用以下安装命令准备模型和运行环境，下载量较大。已有可用模型目录时可只执行 `make -C splash install-environment`，再给运行脚本加上 `--weights /path/to/prepared-model`，目录内应有 `model.json` 和 `encoder/config.json`。同一对照组固定编码器位宽。

```sh
./splash/splash install MiniMaxAI/MiniMax-H3:pika-6
caffeinate -i splash/.venv/bin/python tools/run_pair.py --out runs/m4-dog --size 832x480 B Dense
splash/.venv/bin/python tools/check_pair.py runs/m4-dog
splash/.venv/bin/python tools/eval_pika_sparse.py runs/m4-dog/Dense.mp4 runs/m4-dog/B.mp4
```

[运行脚本](tools/run_pair.py) 从归档 JSON 读取本轮提示词和 B 配置，每条单独启动服务，关闭逐算子分析，等服务就绪后提交。两条之间间隔 180 秒。接电、保持开盖，避免其他 GPU 任务。每次复测使用新目录，调换最后两个参数即可逆序。加 `--dry-run` 可预览参数。脚本在原复测驱动上增加了相对路径、场景与分辨率选项、可选的 swap 采样，历史记录保持原样。

## 版本来源与许可

这是独立实验仓库。[Splash](https://github.com/incoai/splash) 源码放在 [splash/](splash/)，保留 [上游 README](splash/README.md)、[Apache 2.0 许可证](splash/LICENSE) 和 [第三方声明](splash/THIRD_PARTY_NOTICES)。方法参考 [Sol-H3](https://nvlabs.github.io/Sana/Sol-Engine/Sol-H3/)。模型权重遵循各自的使用条款。

- 基线来自 `Qiqi723/splash@26b9fe2c`，包含 Apple9 支持。独立仓库保留了此基线，方便直接查看后续 16 个文件的实验改动。
- 实验版基于 [087cad26](https://github.com/Qiqi723/splash/tree/087cad26f495ba5bff2730390f83163bec3a23c7)，另含本轮实际使用的 4-bit 编码器安装选项。源树标识为 `ffc8108a22ca52fe0b193a582cb3c3bb44194c4d`。除上游 `.github/` 目录外，1,110 个文件内容与模式逐一核对。原始提交历史仍在原项目及个人 fork 中。
