# block-amend v3：多尺度有符号梯度监督

v3 是训练配方，不是新网络。前向、增益头、LFCA、Top-k、tile 和指标协议都保持 v2。增益分支的设计和已知的上下文差异保持原样，这一轮不处理它的去留。

诊断没有证明 L1 / MS-SSIM 造成了平滑。这里的梯度项是针对细节恢复不足的一个固定候选，不是已经验证的最优权重，也不承诺 PSNR 或 SSIM 上升。边缘更锐但更偏离 GT，不算改善。

## 身份

| 字段 | 值 |
| --- | --- |
| experiment_version | `v3` |
| model_variant | `csfi_lfca_mgain_topk_v2` |
| training_recipe | `v3_msgrad_adapt20_v1` |
| C0 | `experiment_arm=C0_control`，`loss_recipe=l1_msssim_v1`，`msgrad_w=0` |
| C1 | `experiment_arm=C1_msgrad`，`loss_recipe=l1_msssim_signed_grad2scale_v1`，`msgrad_w=0.1` |

`msgrad_w=0.1` 是这一轮写死的候选，不搜索。旧 v1/v2 训练的 `msgrad_w` 仍是 0。旧 checkpoint 如果没有这个字段，恢复时解释为关闭新增项，不会被新的默认值升成 v3。v3 的 constant-lr 包不能用 `block_amend_main --mode resume` 续上，只能走本组的 resume 命令。

## 损失

旧项不变，仍在 `[-1, 1]` 上：

```
L_old = 1.0 * L1(sr, gt) + 1.0 * MSSSIMLoss(sr, gt)
```

新增项只看最终预测。先映射，不 clip：

```
P0 = (sr + 1) / 2
G0 = (gt + 1) / 2
```

尺度 0 是原图。尺度 1 是逐通道 5×5 二项低通（reflect pad 2）之后取 `::2` 网格。每个尺度做逐通道 Sobel/8（reflect pad 1），四边各去掉 3 个像素，用 Charbonnier（`eps=1e-3`）比较有符号梯度差：

```
Ls = 0.5 * (mean rho(Ex) + mean rho(Ey))
L_msgrad = (L0 + 0.5 * L1) / 1.5
```

C1 的优化目标是 `L_old + 0.1 * L_msgrad`。权重只乘这一次。C0 的优化图里没有这一项；需要记日志时对 detach 后的预测另算。比较的是有符号梯度之差，不是梯度幅度越大越好，也不是对预测做 TV。

核是 buffer，没有可训练参数。记录名是 `signed_rgb_sobel_binomial2_v1`，域 `raw_01`，通道 `rgb`，下采样 `binomial5_then_stride2`。

## 这一轮实验

只准备 Real，各 20 个 adapt epoch，不是从头 100 轮，也不是从 epoch 100 接到 120。

共同起点是

`/root/data/experiments/TTSR-lowlight-block-amend/csfi_lfca_mgain_topk_v2_lolv2_partial_20261127/checkpoint_best_val_psnr.pt`

以及该 run 的 `splits/split_train.json` 和 `split_val.json`。启动时核对它是这个 Real run 的内部验证 best（epoch 与 best epoch 一致，记录上是 95），不是 short_ft 或 Test 选型。核对失败就停，不换别的权重。

两组从这份包派生：同一套权重、Adam 动量和 step、同一套 RNG。学习率改成常数 `1e-5`，不再走原来的 StepLR。源 scheduler 只作为来源元数据保存。增强编号用 `source_epoch + adapt_epoch`，所以源是 95 时，训练增强是 96 到 115。

C1 从共同起点重新派生，不从 C0 的 last 接着训。顺序固定为 C0 然后 C1，不看中途分数。主比较是两组的 adapt epoch 20。内部验证 PSNR 仍是唯一选型指标。梯度误差不改 best 规则。

## 命令

下面的命令都不会因为被列出来就自己开跑。`test` 和 `preflight` 不训练。只有 `execute` 会训练。

```bash
cd /root/projects/TTSR-lowlight-v1-data1SOTA
export TORCH_HOME=/root/data/cache/torch

# 1. 单元测试
bash train/train_block_amend_v3_msgrad_pair.sh test

# 2. 只做来源核对，不训练。需要顺手做一次真实反向时再加 V3_SMOKE=1，
#    并且 GPU 必须空闲。
RUN=/root/data/experiments/TTSR-lowlight-block-amend/v3_msgrad_real_<timestamp>
bash train/train_block_amend_v3_msgrad_pair.sh preflight "$RUN"

# 3. 正式 20 轮。C0 完成之后才开始 C1。
bash train/train_block_amend_v3_msgrad_pair.sh execute "$RUN"

# 4. 只恢复 C0，从本组 last 继续，不改权重，不改成 C1
bash train/train_block_amend_v3_msgrad_pair.sh resume-c0 "$RUN"

# 5. 只恢复 C1
bash train/train_block_amend_v3_msgrad_pair.sh resume-c1 "$RUN"

# 6. 汇总已有的内部验证和日志
bash train/train_block_amend_v3_msgrad_pair.sh summarize "$RUN"
```

Huawei / Nikon 不在这一轮运行。以后要跑，必须显式给出那个数据集自己的源包和 split，不能加载 Real 的权重：

```bash
python3 train/run_v3_msgrad_pair.py execute \
  --dataset data1_huawei --allow-other-dataset \
  --source <huawei internal-val best> \
  --split-dir <huawei splits> \
  --run-dir <new empty run dir>
```

Official Test 不在队列里。不根据 Test 追加训练或搜索 `msgrad_w`。
