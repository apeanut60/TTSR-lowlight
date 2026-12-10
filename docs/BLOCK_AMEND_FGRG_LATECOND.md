# 末级增益条件候选

这是在 `csfi_fgrg_mgain_topk_v3` 上增加的一个结构候选，不是已经确认的模糊原因修复。不保证画质或指标提升。

身份：

- `model_variant = csfi_fgrg_mgain_topk_v3_latecond`
- `gain_conditioning = last_level_affine_v1`
- 条件来源 `zf`，只进入 `fgrg31`、`fgrg32`、`fgrg33`
- 投影 `conv1x1_affine_v1`，权重和偏置初始化为 0
- 损失仍是 `l1_msssim_signed_grad2scale_v1`，`msgrad_w = 0.1`
- Top-k 仍是 k=4、temperature=0.1

旧身份 `csfi_fgrg_mgain_topk_v3` 的 `gain_conditioning` 是 `none`。它的前向不建立这三条连接。

## 数据流

增益头仍只跑一次，返回 readout 之前的 `Zf`（默认 32 通道，H/4）和原来的 `log_gain`。`log_gain → base` 不变。`Zf` 不 detach。

三个 32 通道条件图各自从 `Zf` 做一次 bilinear（`align_corners=False`）对齐到编码器特征：

- `gain_context31` 对齐 e2，H/4，送入 `fgrg31`
- `gain_context32` 对齐 e1，H/2，送入 `fgrg32`
- `gain_context33` 对齐 e0，H，送入 `fgrg33`

同尺寸直接使用原张量。不先放大到 H/2 再放大到 H。

每个末级组在 LFCA 之后、post RB 之前做自己的 1×1 映射，参数不共享：

```
gamma, beta = Conv1x1(Z_s).chunk(2)
v = (1 + gamma) * v + beta
```

初始化时 gamma 和 beta 为 0，所以这一步是恒等。组外的 `identity + tail` 不变。`fgrg11`、`fgrg21`、`fgrg22` 不接收条件。

分块推理仍对整图 Low 计算一次增益。三个整图条件只生成一次，每个 tile 按现有的 4 对齐网格裁剪，不在 tile 里重跑增益，也不把裁下来的低分辨率条件再 resize。

训练仍在当前 crop 上计算条件，分块推理仍在整图 Low 上计算条件。这两处上下文不一样。本轮没有引入整图缩略图或 crop 坐标，所以新增连接没有消除这个差异。

## 命令

正式训练不在这里执行。源 checkpoint 用调用者给出的路径，脚本不挑选已有 run。

Fresh：

```bash
SPLIT_DIR=/path/to/splits bash train/train_block_amend_fgrg_latecond.sh preflight
SPLIT_DIR=/path/to/splits bash train/train_block_amend_fgrg_latecond.sh train
```

从已有 FGRG 或同一新模型做 weights-only 初始化。这会新建 Adam，不恢复源优化器，也不是继续原训练：

```bash
INIT_CHECKPOINT=/path/to/source.pt SPLIT_DIR=/path/to/splits \
  bash train/train_block_amend_fgrg_latecond.sh train
```

同一次新 run 的 resume 仍走完整恢复，新参数在 optimizer 里且只出现一次：

```bash
RESUME_CHECKPOINT=/path/to/this_run/checkpoint_last.pt \
  bash train/train_block_amend_fgrg_latecond.sh resume
```

v4.2 是这次候选的从头训练名，不是另一个网络。top-k 固定为 2，temperature 仍是 0.1。三个数据集沿用已有 v2 划分，队列是 `train/queue_fgrg_v4.2.sh`。它不挑选旧权重，也不跑 Official Test。
