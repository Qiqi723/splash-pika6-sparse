# Pika-6 在 H200 上接入方案 B

这是一份可单独测试的 [PyTorch 注意力参考实现](tools/pika_sparse_reference.py)，用于给现有 Ct 评测增加稀疏对照。只读取 [B.json](experiments/2026-12-14-m4-480p/B.json) 的 `config` 字段。Mac 的文本编码器、帧数和 seed 不随配置带入。仓库未包含师兄的 Ct runner、权重或评测数据。以下接入示例需要在 runner 中接好张量与步号后才能出片。

## 先在 CPU 上检查

在已安装 PyTorch 2.x 的环境中，从仓库根目录运行。无需模型、GPU 或网络。

```sh
python3 tools/test_pika_sparse_reference.py -v
```

预期 5 项测试全部通过。覆盖两种实际网格、所有受保护的步和层、分数并列时的选块、边缘小块、前缀、质心合并及独立量化分支。测试使用合成张量。

## 在 Ct 的联合自注意力处接入

只修改新增的 **Ct + B** 实验组。先保留 A 和 Ct 原有执行路径。对每个样本，在 Q/K 完成归一化和 RoPE 后、进入注意力 QK 量化前保留 `q, k`，并取同位置的 `v`。在原注意力输出投影前插入下面的逻辑。把本仓库的 `tools/` 加到 Python 导入路径。

```python
from pika_sparse_reference import PikaSparseReference

# 在每种布局、设备上各初始化一次，跨 step 和 block 复用。
ref = PikaSparseReference((37, 15, 26), prefix_rows, device=q.device)
assert (ref.n, ref.min_keep, ref.max_keep) == (280, 28, 140)

# 每个 block 内。original_ct_attention 和 q_ct / k_ct_centered 由接入方提供。
out = ref(q, k, v, step=step_id, block=block_id,
          fine_qk=(q_ct, k_ct_centered), chunk=128)
if out is None:
    out = original_ct_attention(q, k, v)  # 沿用原有参数和实现
```

- 输入、输出均为 `[batch, heads, tokens, dim]`。Pika-6 有 56 个头，每头 128 维。按 `[文本、条件、音频 | 目标视频]` 排列，无 padding。目标视频按时间、高、宽展平，宽度变化最快。若 runner 已经重排为 tile 顺序，先还原，输出再按原布局重排。不同长度样本分开处理。此函数不支持额外的注意力掩码。
- `prefix_rows` 取实际的非目标视频 token 数。832×480、124 帧对应 37×15×26 个目标 token，需验证 `q.size(-2) == prefix_rows + 14430`。107 帧旧样例为 32×15×26，对应 224 块，保留 27–112 块。参见 [Geometry.hpp](splash/runtime/video/ops/Geometry.hpp)。
- `step_id` 从 0 到 5，`block_id` 从 0 到 49。第 0、1 步、每步的第 0、1 层以及 QKFIX 层 45、48、49 直接返回 `None`。也可在准备量化张量前先判断 `ref.is_dense(step_id, block_id)`。六步单次遍历共有 180 个稀疏调用位置和 120 个保护位置。DiT 原权重只用于第 0 步，和前两步保留 Dense 是独立设置。
- `q_ct` 和 `k_ct_centered` 是 Ct 量化再还原出的浮点 Q、K，未乘 `1/sqrt(dim)`。K 应以该头**全部有效行**的原始 K 均值为中心，质心分支也使用同一均值。若 Ct 的量化器采用其他中心或行顺序，先核对基准，避免把量化差异归给稀疏。省略 `fine_qk` 可用浮点 Q/K 调试，结果不能直接当作 Ct + B 的验收数据。
- 此参考按查询分片计算完整分数，再遮掉未选 token。显存紧张时可减小 `chunk` 或分头调用。不要用它估算 Metal 的速度。内部关闭 autocast，按 FP32 计算，输出转回 Q 的 dtype。比较时保持各组一致的浮点设置，核对数值时关闭 TF32。

## 核对结果

1. 每头对 4×4×4 视频块求 Q、K 均值，边界只数有效行。按块点积除以 `sqrt(dim)` 计算分数。对每个查询块，保留分数大于等于均值加 0.7 倍总体标准差的块，并保留三轴距离各不超过 1 的块。超出保留数量边界时，优先保留局部，再按分数从高到低、同分按块编号升序取足。上下界均受最大局部邻域大小保护。参见 [VsaTable.mm](splash/runtime/video/ops/VsaTable.mm) 和 [dit_vsa_route](splash/runtime/metal/kernels/video/dit/vsa.metal)。
2. 前缀查询可见所有行。视频查询可见全部前缀和选中块的逐 token K/V。对每个未选块，用平均 K 和平均 V 代表该块，分数加 `ln(实际 token 数)`。将它们与精细分支一起做 softmax，数学上等价于引擎两路 LSE 合并。这里没有模拟 Metal 的半精度中间舍入、在线 softmax 或 INT8 内核，不能宣称逐位对齐。
3. 获得集群运行许可后，先在同一条提示词上核查 A、Ct、Ct + B。固定 BF16 文本编码器、seed 0、相同初始噪声、832×480、124 帧、24 fps。确认保护路径返回原 Ct、其他位置实际执行过稀疏分支且输出有限，再扩大到 100 条。两组分别对 A 用原始 RGB 计算指标，并报告每条相对 A 的指标差值。记录生成端为 H200 PyTorch，保留量化配置和代码版本。正式评测仍由现有 runner 和评分脚本完成。

## 检查样本与分数

三组共用 [评测配置](configs/pika6-h200.json)。A 使用原厂 BF16 权重与实现。Ct 走已有 h3c 量化路径，DiT 第 0 步用原厂 BF16，后五步沿用 Ct 的 8-bit 规则及例外，LoRA 运行时加载。CtB 仅增加方案 B。CtB 是本次建议增加的对照，尚无实测分数。

```sh
# 只打印计划。默认首条 M001 为原始文件下标 5，即第 6 行。
python3 tools/h200_pair.py plan
python3 tools/h200_pair.py plan --prompts /path/to/MovieGenVideoBench.txt --count 100 > plan.json
# 在已有三份同一条样本的原始 RGB 时运行，依次为 A、Ct、CtB。需要 NumPy。
python3 tools/h200_pair.py score M001/A/frames.rgb M001/Ct/frames.rgb M001/CtB/frames.rgb
```

脚本要求原始文件有 1003 行，按零基下标 `floor((i+0.5)×1003/100)` 取样。已有评测端的提示词清单时，先逐项核对。样本目录名仅为示例，可直接传入任意三个路径。必须先核对样本 ID、提示词、初始噪声指纹、生成批次和实际调用记录。仅凭裸 RGB 文件无法验证这些条件。

每份文件是 124×480×832×3 个 uint8，按 THWC 排列。对整片计算一次 MSE，再取 PSNR。`delta_dB` 为 PSNR(CtB,A) 减去 PSNR(Ct,A)，负数表示加入稀疏后相对 A 的 PSNR 下降。与 A 完全相同时对应分数为 `"inf"`，差值留空。汇总时报告均值、中位数、极值、达到 20 dB 的样本数和配对变化，保留退化明显的样本。约 20 dB 是整体参考值。

SSIM、LPIPS 沿用原始 RGB 评分器。VQA_A、VQA_T、DOVER++、Q-Align、FIRM-Video 使用统一编码的 MP4 和原有评分器。当前脚本仅复核 PSNR。不要把 Mac 的 `eval_pika_sparse.py` 输出混入这组数据。
