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

脚本只在显式传入子命令时才执行。不带参数时只打印帮助。下面使用已经存在的 Real v2 固定划分。preflight 和 train 的目录不同。这些命令本轮没有执行。

```bash
SPLIT=/root/data/experiments/TTSR-lowlight-block-amend/csfi_lfca_mgain_topk_v2_lolv2_partial_20261127/splits
ROOT=/root/data/experiments/TTSR-lowlight-block-amend
RUN=csfi_fgrg_mgain_topk_v3_lolv2_real_split

SPLIT_DIR="$SPLIT" \
PREFLIGHT_DIR="$ROOT/${RUN}_preflight" \
  bash train/train_block_amend_fgrg_v3.sh preflight

SPLIT_DIR="$SPLIT" \
SAVE_DIR="$ROOT/$RUN" \
  bash train/train_block_amend_fgrg_v3.sh train

RESUME_CHECKPOINT="$ROOT/$RUN/checkpoint_last.pt" \
  bash train/train_block_amend_fgrg_v3.sh resume

# 无清单的历史 pack 才需要下面两行。profile 和 evidence 都是占位，
# 不是对某一次真实训练来源的判断。普通 FGRG resume 不要加它们。
# OPTIMIZER_ORDER_PROFILE=legacy_b122247 \
# OPTIMIZER_ORDER_EVIDENCE="<该 pack 对应的 run、冻结源码或核验说明>" \
# RESUME_CHECKPOINT="<historical pack without optimizer_param_manifest>" \
#   bash train/train_block_amend_fgrg_v3.sh resume

MODEL_PATH="$ROOT/$RUN/checkpoint_best_val_psnr.pt" \
VAL_DIR="$ROOT/$RUN/val_internal" \
  bash train/train_block_amend_fgrg_v3.sh val
```

resume 和 val 不传 fresh 的数据根目录。val 使用该 run 自己的内部 val。只有需要换路径时才额外设置 `DATA`、`TRAIN_REF` 或 `SPLIT_DIR`。

## 工程修复

审查基点是 `774701e`（v3-FGRG）。这一轮只修启动契约、legacy Adam 顺序、固定划分和梯度配方记录。网络、梯度公式、默认权重 0.1、batch、crop、Adam 和 StepLR 都没有改。MainNet 默认参数量仍是 4,327,576。上面的显存数字来自上一轮，本轮没有重测。

### 启动脚本

`train/train_block_amend_fgrg_v3.sh` 不再传 `--num_res_blocks`、`--n_feats`、`--res_scale`。这三个值留在 `BASELINE_FIXED`，解析结果是 `8+8+4+2`、`64`、`1.0`。

四种模式分开传参：

- preflight 和 train 传入新架构、loss 和训练设置。输出目录分开：preflight 用 `PREFLIGHT_DIR`，默认是训练目录名加 `_preflight`。
- resume 只传 checkpoint、保存目录，以及调用者真正设置过的路径或运维变量。
- val 只传 `model_path`、`eval_split=val`、输出目录，以及同样的显式覆盖。
- `DATA` 这类变量只有在调用前已经设置时才进入 resume/val。脚本内部的 fresh 默认路径不会把另一次 run 改指到 Real。
- `--require_model_variant csfi_fgrg_mgain_topk_v3` 在读完 checkpoint 之后核对身份，不改写保存的配置。
- 无子命令只打印帮助。`ALLOW_PARTIAL_COVERAGE` 不是 0 或 1 时在进入 Python 前返回非零。解释器不存在时直接失败。

resume 和 eval 在读 pack 之前只处理废弃的 `igab_*` 别名，以及明确写出来且当前代码不能构建的 `model_variant`。模型默认值和冲突检查使用 checkpoint 里的身份。

### legacy optimizer 顺序

`csfi_lfca_v1` 和 `csfi_lfca_mgain_topk_v2` 恢复 `b122247` 的注册顺序：共享编码器之后是 `conv11_head`、`RB11`、`conv11_tail`，然后下一尺度的 head，增益头在两处外挂 LFCA 之前，最后是 MergeTail 和两个可选头。FGRG 仍按 `774701e` 的六组顺序注册，计算图没有改。

新保存的 pack 带 `optimizer_param_manifest`，`version` 为 1。名字来自 optimizer 里的 Parameter 到 `named_parameters()` 的对应关系。buffer 不计入。恢复时核对 version、组数、每组 role、成员集合、名字唯一性和每个名字的 shape，再按保存的 state id 装入当前顺序。同一 role 组内允许按名字重排。role 顺序或成员变化会拒绝，组的学习率留在原来的组上。

Adam 的 `exp_avg`、`exp_avg_sq`，以及存在时的 `max_exp_avg_sq`，必须和该参数 shape 一致。`step` 只要求是标量，不要求等于参数 shape，也不搬到参数所在设备。某个参数的真实 state id 没有槽，表示它还没有动量，不会补成零。槽在但缺字段，视为损坏。

state id 使用 `param_groups` 里保存的值。可以不连续、很大、不递增。整数 `1` 和字符串 `"1"` 是同一个 id，不能同时各占一个槽。不属于任何参数的 state 会拒绝。校验全部通过之后才 `load_state_dict`；失败时当前 optimizer 保持原样。

没有清单时，moment 的 shape 序列不能用来选择来源。两个同 shape 参数对调后，序列仍可能只符合某一个已知顺序。默认拒绝恢复非空 Adam，不把动量清空，也不降级成 warm-start。模型权重仍然可以 strict load，用于推理。

只有在调用者显式给出下面三个已经测试过的 profile 之一，并同时给出来源说明时，才按该声明恢复无清单的历史 pack：

| profile | 声明的 MainNet 构造顺序 |
| --- | --- |
| `legacy_b122247` | `b122247` 的 legacy 注册顺序 |
| `legacy_774701e_reordered` | `774701e` 里重排后的 legacy 顺序 |
| `fgrg_774701e` | `774701e` 的六组 FGRG 顺序 |

这是人工声明，不是程序证明当时的源码就是这个顺序。pack 里如果记录了 dirty tree，说明里必须承认 dirty。清单存在时不允许用 profile 覆盖它；清单损坏、版本未知或和内容冲突时直接拒绝，不会退回去猜。`state` 这个字典本身为空，才是没有动量；用错 id 找不到槽不是“尚未初始化”。空 state 也要通过组大小和 role 检查。

普通 FGRG resume 不传 profile。从第一次保存起，新 pack 自己带清单。启动脚本只有在同时设置了 `OPTIMIZER_ORDER_PROFILE` 和 `OPTIMIZER_ORDER_EVIDENCE` 时才把它们传给 resume。

恢复记录写在 `run_meta.json` 的 `resume_history` 里，包括源 checkpoint 路径和 SHA256、用的是清单还是显式 profile、profile 名称、来源说明、清单版本，以及组内是否真的重排过。原始 checkpoint 不改写。

### 固定划分

`SPLIT_DIR` 会传成 `--split_dir`。显式清单决定成员：不重新扫描参考目录，不因为新参考扩大，也不因为缺参考缩小。清单内文件缺失则报错，不退回 fresh 扫描。

fresh 的非空目录检查通过之后，才把已核验清单复制到新 run 的 `splits/`，并写 `split_source.json`（来源路径、两个源文件的 sha256、清单身份）。源目录只读。resume 使用本 run 的清单并核对 `split_identity`。

`ALLOW_PARTIAL_COVERAGE=1` 只在没有显式 split 时生效，并且只排除缺参考。缺 GT、重复 ID 和配对错误仍然报错。两者同时给出时，split 优先，日志写明 partial 不增删成员。FGRG preflight 与 train 使用同一套解析，不扫描 Official Test。

### 梯度配方和分项日志

构建 loss、写 run metadata 和保存 checkpoint 之前调用 `bind_msgrad_recipe`。`msgrad_w=0.1` 时写入固定配方：`epsilon=1e-3`，尺度权重 `[1.0, 0.5]`，`normalize=true`，`border=3`，`domain=raw_01`，`channels=rgb`，`downsample=binomial5_then_stride2`，`msgrad_version=signed_rgb_sobel_binomial2_v1`。

没有 `msgrad_w` 的旧 pack 保持权重 0 和旧 loss。已经写了 `msgrad_w=0.1` 和固定 `loss_recipe`、但缺部分配方字段的 pack，只按这份已知定义补齐，并记 `msgrad_recipe_source=resolved_from_historical_fixed_recipe`。已有字段和固定定义冲突则拒绝。新 pack 的来源记为 `fixed_recipe_v1`。

分项按 batch 样本数加权，在内存里汇总。`lr_used_this_epoch` 是 `scheduler.step` 之前的学习率，`lr_next_epoch` 是之后的。`msgrad_w=0` 且没有计算 raw 梯度项时，这些 raw 字段是 JSON `null`，加权贡献记 0。

### epoch 提交

协议名是 `last_authoritative_v1`。`checkpoint_last.pt` 的原子替换是该 epoch 的提交点。train/val JSON、best 和可选的 `checkpoint_epoch_XXXX.pt` 都从这份 pack 派生。控制台进度不是提交凭证。验证过程中的图也不当作该轮已完成。

一次正常 epoch 的顺序是：optimizer 更新，`scheduler.step` 一次，在内存汇总训练指标，按原来的 `val_every` 做内部验证并更新 best 记账，捕获 RNG，把 `epoch_commit_protocol`、`epoch_commit_id`、`epoch_metrics` 和 `validation_summary`（没验证就是 `null`）放进 pack，原子写入 last。last 成功之后才写 best、snapshot 和 JSON。`epoch_commit_id` 来自操作系统熵，不消耗训练用的 Python、NumPy 或 Torch RNG。同一轮的派生 JSON 使用同一个 id。

last 成功之后如果 best、snapshot 或 JSON 失败，进程退出，不进入下一轮。resume 在创建下一轮 iterator 之前，用已提交的 last 补上缺失的派生文件，然后从 `last.epoch + 1` 继续，不重复已提交轮的 optimizer 更新和 `scheduler.step`。

和 last 语义相同的 JSON 可以再写一次。`run_id`、epoch、`global_step`、commit id 或指标不同就停止，不因为文件名相同就覆盖。比较的是内容，不看缩进和键顺序；数字按 JSON 往返规范化，不用容差抹平差异。

同 run、epoch 晚于 last 的 `train_metrics_epXXXXX.json` / `val_metrics_epXXXXX.json`，如果确认不是“拿更旧 snapshot 在原目录回退”，就原样移入 `recovery_orphans/<记录>/`，并记下原路径、SHA256、原因和恢复基点。不删除字节，不覆盖已有归档。`run_id` 对不上或认不出的文件不自动归档。指定本 run 里更旧的 best 或 snapshot 做原目录回退会被拒绝，后续真实记录留在原地。本轮没有自动另建回退实验。

best 的四种情况：

1. `last.best_epoch == last.epoch`，但 best 缺失或仍是同 run 更早的合法 best：用 last 里的同一份 pack 补写 best。
2. `last.best_epoch` 更早，且 best 缺失：只从能核对上的 `checkpoint_epoch_XXXX.pt` 恢复。没有就不把当前权重新标成那一次 best，直接停止。
3. 磁盘上的 best 比 last 更新，或分数高于 last 的记账：不覆盖，不降低记账，停止并说明冲突。
4. 还没有成功的 best：允许缺文件，不凭空生成。

旧 pack 没有 `epoch_metrics` 时不编造 loss。已有且对得上的日志保留；缺失的统计写成 `historical_metrics=not_recorded`。之后的新 epoch 使用上面的协议。

这里覆盖的是本轮测试过的提交和中断点：验证前、验证中、last 替换前、last 之后的 best / snapshot / JSON，以及只写成一个 JSON。不承诺任意文件系统或任意掉电都安全。C0/C1 的 jsonl 仍由原来的 v3 流程在 checkpoint 之前追加；那条日志不会因为同名而挡住 resume，本轮没有改写那套 20 epoch 协议。Adam 恢复和 FGRG 正式入口共用同一套身份规则。

### 本轮测试

环境：conda `ttsr`，Python 3.10.20，PyTorch 1.12.1+cu113。GPU 当时空闲，但工程路径用的是 CPU 和 LTE stub。没有启动正式训练，也没有重测上一轮的显存。

```
python tests/test_fgrg_engineering.py
```

其中四类脚本子命令都通过真实 parser；b122247 的 v1/v2（含 `freeze_stages=stage1` 和独立 RefCorrection 组）以及 `774701e` 重排 legacy 状态在显式 profile 下都能恢复并完成下一步更新。没有清单、也没有显式 profile 时直接拒绝，不再因为 shape 序列刚好唯一就选定来源。显式 split、缺清单内参考、split 身份冲突、partial 只删缺参考、缺 GT 拒绝，都在临时数据上通过。梯度配方进入 checkpoint，冲突字段被拒绝，权重只乘一次。

正式 main 路径用标注过的微型 FGRG（`n_feats=16`，`2+2+2+2`，LTE stub，合成图）走完 preflight、1 个 epoch、resume、内部 val。默认宽度 4,327,576 由 `tests/test_csfi_fgrg_v3.py` 的参数核算对过，没有用这个宽度做 CPU 短训。

上一轮相关旧测试当时通过：`test_csfi_unet_stage_a.py`、`test_block_amend_round3.py`（含一次真实 CUDA resume smoke）、`test_block_amend_baseline.py`。`test_tiled_blending.py` 没有 `__main__`，五个测试函数当时单独调用后通过。这四项本轮没有重跑。

### 恢复可靠性

同一环境和同一条 CPU / LTE stub 边界。没有启动正式训练，没有重测显存，也没有为 11 月 27 日的真实 checkpoint 选择 profile。

`tests/test_fgrg_recovery.py` 用临时数据和微型模型通过了这些路径：

- 旧顺序下 epoch 2 的训练日志已经存在、last 仍是 epoch 1。resume 把那份同 run 日志原样归档，再从 epoch 1 重跑并提交 epoch 2。
- 七个中断点（验证前、验证中、last 替换前、best 前、snapshot 中、JSON 前、只写成 train JSON）之后，连续跑两轮的权重、Adam moment 和 step、scheduler、RNG、best 权重以及 loss 分项与恢复结果一致。last 提交前失败会重跑该轮；提交后失败只补派生文件，scheduler 停在 2，不把已提交轮再更新一次。
- 同 commit 重复补写不产生第二份归档。run_id 不同、指标冲突、best 领先 last、更早 best 缺失且没有对应 snapshot、从旧 snapshot 回退原目录，都会拒绝且不改已有字节。没有 `epoch_metrics` 的旧 pack 标成历史未记录，不编造 loss。
- 只交换两个同 shape 参数时，shape 序列仍唯一符合 `legacy_b122247`，默认拒绝。附上真实 manifest 后按名字恢复到原来的 moment。
- state id 改成不连续的大整数、字符串 id、以及缺一个槽，都能按名字恢复；多余 state、重复 id、损坏 manifest 在 `load_state_dict` 之前拒绝。CUDA 可用时 moment 跟到参数设备，`step` 留在 CPU。
- `b122247` legacy、`774701e` reordered legacy、`774701e` FGRG 都在显式 profile 和测试证据下恢复，并完成同一次下一步更新。错 profile、缺证据、dirty 记录未被说明时拒绝。权重前向不依赖这份 profile。

本轮又跑过：`test_fgrg.py`、`test_multiscale_gradient_loss.py`、`test_csfi_fgrg_v3.py`（MainNet 仍是 4,327,576，v2 仍是 4,116,372）、`test_v3_msgrad_pair.py`、`test_block_amend_round2.py`（含 atomic 保存失败保留旧文件）、`test_mgain_topk_v2.py`、`test_block_amend_lfca.py`，以及更新后的 `test_fgrg_engineering.py`。这些都通过。没有重新做画质评测或显存实验。


