# Pika-6 稀疏注意力交接

**代码评审从 [incoai/splash#1368](https://github.com/incoai/splash/pull/1368) 开始。** 本私有库保存样片、日志、对照配置、复现脚本和原始 M4 版本。接受 GitHub 邀请后，使用有权限的账号克隆。建议选无空格路径。

```sh
git clone https://github.com/Qiqi723/splash-pika6-sparse.git
cd splash-pika6-sparse
python3 -B tools/verify_handoff.py
```

离线核验需要 Python 3.9+。程序核对样片和请求指纹、日志、历史补丁、Mac 预览与 H200 的 100 条配对计划。末尾应显示 `PASS`。未安装 NumPy 时跳过合成 RGB 测试。有 NumPy 和 PyTorch 2.x 时运行 `python3 -B tools/verify_handoff.py --torch`，共 13 项单测。以上都无需权重或 GPU。

## 1. 复查正式 PR

[改动清单](https://github.com/incoai/splash/pull/1368/files) · [评审说明与配置](PR.md) · [引擎用法](https://github.com/Qiqi723/splash/blob/1862e87821997fe797e51bcc34b7cc619955dda2/docs/video.md#optional-sparse-attention-for-pika-6)

以下命令从私有库根目录执行。单独检出公开引擎，固定到本次评审的提交。需要 Apple Silicon、完整 Xcode、Metal Toolchain 和 Python 3.12–3.14。

```sh
git clone --single-branch --branch h3/pika-sparse-recipe https://github.com/Qiqi723/splash.git ../splash-sparse-pr
git -C ../splash-sparse-pr switch --detach 1862e87821997fe797e51bcc34b7cc619955dda2
sh tools/check_metal.sh ../splash-sparse-pr
```

目标分支为 [#1361](https://github.com/incoai/splash/pull/1361) 的 `h3/recipe-1213-on-1.8.0`。本次在 M4 上通过架构检查、构建和 CPU 路由测试。Metal 数值测试需要 Apple10+ GPU，M4 上会报告 `SKIP`。脚本只在两个测试都通过时返回成功。请优先在受支持的 Mac 上确认 Metal 输出 `PASS`，再用相同种子、请求、权重和构建做 Dense 与 B 对照，记录画质、时间和峰值内存。

## 2. 接入 H200 质量评测

[接入说明](H200_REFERENCE.md) · [三组配置](configs/pika6-h200.json) · [PyTorch 参考实现](tools/pika_sparse_reference.py) · [配对与 PSNR 工具](tools/h200_pair.py)

```sh
python3 -B tools/h200_pair.py plan
python3 -B tools/test_pika_sparse_reference.py -v
```

第一条命令生成计划，第二条用 PyTorch 在 CPU 跑合成测试。接入已有 Ct runner 后，先跑一条 A、Ct、CtB，检查初始噪声和保护层，再扩到 100 条。固定 BF16 文本编码器、seed 0、832×480、124 帧。CtB 只增加 [方案 B 参数](experiments/2026-12-14-m4-480p/B.json) 中的 `config`。仓库未附模型、完整提示词集或 Ct runner。H200 生成和打分尚待执行。

## 3. 复核历史 Mac 实验

[原始数据与视频](experiments/2026-12-14-m4-480p/README.md) · [安装与复跑](README.md) · [768p 计划](M5-768p.md)

```sh
SPLASH_H3_ENCODER=4bit python3 -B tools/run_pair.py --out runs/preview --dry-run B Dense
```

[本库 splash/](splash/) 与 [run_pair.py](tools/run_pair.py) 对应 12 月 14 日的 M4 实验版。该版本通过了 M4 上的 CPU 和 Metal 合成测试。历史样片使用 4-bit 编码器、seed 42、107 帧、832×480。B 先跑，两组各一次，服务端时间从 2400.110 秒降到 2082.642 秒，节省 13.23%。该结果仅适用于这组旧版对照，正式 PR、768p 和 H200 都需要独立验证。

[历史补丁](patches/) 和 [校验工具](tools/sparse_patch.py) 只用于追溯旧基线 `26b9fe2cc13fdcda1c5302f5bbb959a66a979883` 和 `df828932987567460e30b0abe70ef8c174b3207f`。正式 PR 和本库的引擎已经包含各自的改动，无需再应用补丁。
