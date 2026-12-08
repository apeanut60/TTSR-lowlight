# Block-amend FGRG

这是 v3 研究里的一个新恢复主干候选。它不改写已经跑完的 v3 loss-only 实验。那些实验的网络仍是 `csfi_lfca_mgain_topk_v2`，只是目标函数加了多尺度梯度项。

本次计算图的身份是：

- `model_variant = csfi_fgrg_mgain_topk_v3`
- `restoration_layout = fgrg_interleaved_v1`
- `experiment_version = v3`
- `training_recipe = fgrg_fresh_v1`
- `loss_recipe = l1_msssim_signed_grad2scale_v1`（`msgrad_w = 0.1`）

`model_variant` 决定计算图。`loss_recipe` 决定训练目标。两者分开记录。

LFCA 沿用 `model/frequency_mixer.py` 里已有的实现。组内残差块沿用恢复主干里原有的两层 3×3 ResBlock。下面只说明这次如何把它们装进六个恢复分支，不把这个组合或命名说成已经证实的首创。

## 组公式

每个恢复分支是一个 Frequency-Guided Residual Group：

```
G_n(F) = F + Tail(PostRBs(LFCA(PreRBs(F))))
```

`n` 是该组的 ResBlock 总数，必须是大于等于 2 的偶数。前半和后半各 `n/2` 个。每组只有一个 LFCA，深度固定为 1。Tail 是普通 3×3 卷积。组外只加一次输入。ResBlock 自身的残差和 LFCA 内部的残差都保留。

默认 `num_res_blocks = 8+8+4+2` 的含义不变：SFE 深度、coarse 组的 RB 数、middle 每个分支的 RB 数、fine 每个分支的 RB 数。SFE 仍是 8 个 RB，不加 LFCA。

## 六个组

六组参数独立，不共享。

| 名称 | 位置 | 尺度 | RB 拆分 | LFCA |
| --- | --- | --- | --- | --- |
| fgrg11 | coarse 注入之后 | H/4 | 4 → LFCA → 4 | 1 |
| fgrg21 | CSFI2 之后的粗分支 | H/4 | 2 → LFCA → 2 | 1 |
| fgrg22 | CSFI2 之后的中分支 | H/2 | 2 → LFCA → 2 | 1 |
| fgrg31 | CSFI3 之后的粗分支 | H/4 | 1 → LFCA → 1 | 1 |
| fgrg32 | CSFI3 之后的中分支 | H/2 | 1 → LFCA → 1 | 1 |
| fgrg33 | CSFI3 之后的细分支 | H | 1 → LFCA → 1 | 1 |

默认 160×160 输入时，这六组的特征图是 40×40、40×40、80×80、40×40、80×80、160×160。

计数：

- SFE：8 个 RB
- 六个恢复组：8+4+4+2+2+2 = 22 个 RB
- 主干普通 RB：30
- 恢复路径 LFCA：6
- 恢复组 Tail Conv：6

增益头里的残差块和空间 attention 不计入这些数。

图里如果用一个 FGRG 框表示一个阶段，意思是该阶段里每个尺度各自过自己的 FGRG。每个尺度是独立参数。跨尺度交换仍由 CSFI2（两进两出）和 CSFI3（三进三出）完成，不是把不同分辨率拼进同一个 FGRG。

## 和旧恢复布局的差别

旧布局 `legacy_rg_lfca_v1`：每个分支先做一组 RB，再在组外加回输入，然后只在 coarse 和 middle 的一个分支外面再接 LFCA。fine 的三个分支没有 LFCA。

新布局：六个恢复分支都走 `G_n`。LFCA 在组级残差的内部，位于前后两半 RB 之间。组尾卷积之后只加一次组输入。

因此这次同时改了 LFCA 的数量、所在分支，以及它和组级残差的相对位置。以后若分数有变化，不能把全部差别自动归因于“穿插顺序”。

## 主干数据流

1. 原始 Low 做 pad，SFE 读原始 Low，得到 e0、e1、e2。多尺度增益头用同一张 Low 生成 base。SFE 不读 base。
2. coarse：向 e2 注入参考，再过 `fgrg11`（G8）。
3. middle：skip 与参考注入之后做 CSFI2，再分别过 `fgrg21` 和 `fgrg22`（两个 G4）。
4. fine：skip 与参考注入之后做 CSFI3，再分别过 `fgrg31`、`fgrg32`、`fgrg33`（三个 G2）。全分辨率分支会执行自己的 LFCA。
5. MergeTail 把三个尺度合成 RGB residual，然后 `output = base + rgb_residual`，再裁回原始尺寸。

无参考时只跳过参考提取、匹配和注入，六个 FGRG 仍执行。`stage_mode=branch_bypass` 只跳过对应的参考注入，不跳过该尺度的 FGRG。`residual_decomp` 的 coarse、middle、fine 仍是注入残差。GT 不进网络。

## 保持不变的部分

- 增益头仍是 `multiscale_spatial_v1`，网格策略 `scaled_budget_v1`。
- 匹配仍是 `topk_soft`，k=4，temperature=0.1，query chunk=128，recompute 打开。
- LFCA 内部数学不变：5×5 二项低通，Q/K 来自低通特征，V 来自完整特征，保留高频局部分支、LayerNorm、FFN 和内部残差。
- 数据清单、参考来源和 `rgb_float_clipped_v1` 指标协议不变。
- v3 梯度损失的公式、权重和边界不变。`msgrad_w=0` 时仍走原来的 L1 + MS-SSIM。

默认目标：

```
L_total = L1 + MS-SSIM + 0.1 * L_msgrad
```

## 加载规则

新架构默认 fresh。旧 v2 权重和 loss-only v3 权重都不能作为新计算图的 strict resume。

- 旧 pack 按旧 layout 构建，并 strict load。
- 新 pack 按六个 FGRG 构建，并 strict load。
- `model_variant` 或 `restoration_layout` 对不上时，在恢复 optimizer 之前拒绝。
- 不把旧的两处 LFCA 拷贝到新增的四处，也不做 warm-start。
- 已有的 LTE-only 初始化仍只加载 LTE 白名单，不改新主干的初始化。
- 恢复配置里若缺少 `restoration_layout` 或 `fgrg_*` 字段，直接报错，不用当前默认值猜计算图。

`csfi_lfca_v1` 和 `csfi_lfca_mgain_topk_v2` 的 state_dict 键与前向含义保持原样。loss-only 的 C0/C1 仍用原来的 20 轮适配入口。

## 实测参数

CPU 上按 C=64、heads=1、FFN expansion=4 构建，增益头与旧 v2 相同。

| 模块 | 参数量 |
| --- | --- |
| 旧 CSFIUNet | 4,116,372 |
| 新 CSFIUNet | 4,327,576 |
| 差值 | 211,204 |
| 单个 LFCA | 52,801 |
| fgrg11（8 RB） | 680,577 |
| fgrg21 / fgrg22（4 RB） | 385,153 |
| fgrg31 / fgrg32 / fgrg33（2 RB） | 237,441 |

差值等于 4 × 52,801。RB 数和组尾卷积数与旧主干相同，多出来的是 4 个 LFCA。没有为了凑这个数删模块。

同一次真实 LTE 构建（`freeze_lte=True`，RefCorrection 打开）：

| 范围 | 参数量 |
| --- | --- |
| MainNet 全部 | 4,327,576 |
| MainNet 可训练 | 4,322,988 |
| `global_illum_head`（仍注册，默认不训练） | 521 |
| `ref_illum`（仍注册，默认不训练） | 4,067 |
| 一份 LTE（ImageNet VGG19 切片，冻结） | 555,340 |
| LTE 与 LTE_copy 两份 | 1,110,680 |
| RefCorrection | 895 |
| 整网参数 | 5,439,151 |
| optimizer 收录 | 4,323,883 |

optimizer 收录 = MainNet 可训练 + RefCorrection。六个 FGRG 的可训练参数都在其中，且各只出现一次。LTE 不在 optimizer 里。低通 buffer 不是参数。新主干不再注册旧的六组 RB、组尾和两处外挂 LFCA。

## 工程测试

环境：conda `ttsr`，Python 3.10，PyTorch 1.12.1+cu113。

已通过：

```
python3 tests/test_fgrg.py
python3 tests/test_csfi_fgrg_v3.py
```

覆盖了组公式与反向、非法深度、160 尺度上的六次调用、有参考/无参考/奇数尺寸、loss 反向、optimizer 只收录六个组一次、单 tile 对齐、旧 v1/v2 键与 strict load、保存恢复和错误 layout 拒绝。

旧回归：

```
python3 tests/test_block_amend_lfca.py
python3 tests/test_mgain_topk_v2.py
python3 tests/test_v3_msgrad_pair.py
python3 tests/test_multiscale_gradient_loss.py
python3 tests/test_csfi_unet_stage_a.py
```

显存 smoke（真实冻结 LTE、RefCorrection 打开、batch=4、crop=160、k=4，一次前向和反向）：

```
python3 tests/smoke_fgrg_gpu.py
```

2026-12-08 在空闲的 24GB GPU 上跑过一次。真实 VGG19 缓存已使用，没有重新下载。配置是 batch=4、crop=160、k=4、chunk=128、recompute 打开、`msgrad_w=0.1`。输出和 loss 有限。`max_memory_allocated` 为 3,959,259,648 字节（约 3.69 GiB），`max_memory_reserved` 为 4,198,498,304 字节（约 3.91 GiB）。这是一次前向加反向的峰值，不是训练速度或画质结论。

## 解释边界

- RB 不是严格的高频算子。
- LFCA 不是只输出低频。
- 分辨率不等于严格频带。
- 还没有证明“缺少全分辨率 LFCA”就是平滑的原因。
- 不承诺 PSNR、SSIM 或锐度会提高。
- 新结构同时改变了 LFCA 数量、位置和组级残差组织。

## 命令

脚本只在显式传入子命令时才执行。不带参数时只打印命令。

Preflight：

```bash
bash train/train_block_amend_fgrg_v3.sh preflight
```

Fresh training（新目录，不加载旧主干，不跑 Test，不串联别的实验）：

```bash
bash train/train_block_amend_fgrg_v3.sh train
```

同架构 resume（checkpoint 必须已经是 `csfi_fgrg_mgain_topk_v3`）：

```bash
RESUME_CHECKPOINT=/path/to/checkpoint_last.pt \
  bash train/train_block_amend_fgrg_v3.sh resume
```

内部验证（val split，不是 Official Test）：

```bash
MODEL_PATH=/path/to/checkpoint_best_val_psnr.pt \
SPLIT_DIR=/path/to/that_run/splits \
  bash train/train_block_amend_fgrg_v3.sh val
```

这些命令本轮只准备，不执行正式训练。
