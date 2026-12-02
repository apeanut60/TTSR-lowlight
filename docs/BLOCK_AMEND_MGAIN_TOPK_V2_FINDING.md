# block-amend / `csfi_lfca_mgain_topk_v2` 实验记录

写给后续模型分析用。本文只记录 2026-11-27 至 2026-11-28 在这台机器上实际跑完的训练和评测。数字来自日志和 `eval_official_test.json`，四位小数。完整浮点在对应 JSON 里。看过官方 Test 之后挑出来的分数，不能写成没看过测试集的泛化结果。

代码仓库：`/root/projects/TTSR-lowlight-v1-data1SOTA`，分支 `block-amend`，训练时 HEAD 为 `75c7a39`（`review-2`）。  
实验根目录：`/root/data/experiments/TTSR-lowlight-block-amend`  
结构说明：`docs/BLOCK_AMEND_MGAIN_TOPK_V2.md`  
上一版记录：`docs/BLOCK_AMEND_FINDING.md`  
选型汇总：

- `test_set_selection_mgain_topk_v2.json`：100 epoch 内部最佳 + 短训 5 epoch
- `test_set_selection_mgain_topk_v2_30ep.json`：上一份选出的 checkpoint + 再短训 30 epoch

硬件：1 张 RTX 4090 24GB。环境 `ttsr`：Python 3.10.20，PyTorch 1.12.1+cu113。这版 `torch.load` 没有 `weights_only`。

对照用的 v1 分数来自 `docs/BLOCK_AMEND_FINDING.md` 第 7–9 节，协议同为 `rgb_float_clipped_v1`。

---

## 1. 要回答的问题

`csfi_lfca_mgain_topk_v2` 相对 `csfi_lfca_v1` 只换了两处：多尺度空间增益头，以及 k=4、temperature=0.1 的 soft top-k 迁移。其余训练配方和三个数据集的划分沿用 v1。100 epoch 按内部验证 PSNR 训完之后：

1. 内部验证最佳权重在各自官方 Test 上是多少，和 v1 的内部验证最佳相比如何。
2. 从该权重出发，固定学习率短训 5 个 epoch，按官方 Test PSNR 选型，还能不能涨。
3. 从第 2 点选出的权重再短训 30 个 epoch，同样按官方 Test PSNR 选型，还能不能涨。

第 2、3 点的规则是：每个数据集单独比，候选包括上一阶段已经评过的那个 checkpoint 和本轮每个新 epoch，取得分最高的官方测试 PSNR，SSIM 只在 PSNR 相同时作第二关键字。这个规则看过官方 Test。

本轮没有做 v1 的 9:1 损失，也没有把 100 epoch 从 `checkpoint_last.pt` 再续 50 或 100 个 epoch。

---

## 2. 相对 v1 实际改了什么

输出仍是 `base + rgb_residual`。

- 增益头从局部仿射 `IlluminationEstimator` 换成 `MultiScaleSpatialGainEstimator`。它只读 Low 归一化到 `[0, 1]`，不读参考、GT、T 或 S。`log_gain` 截断在 `[-1.5, 1.5]`。读出层零初始化，新建模型的 `base` 等于原始 Low。最粗尺度是最多 400 个 token 的空间 attention，网格策略是 `scaled_budget_v1`。
- `SearchTransfer` 增加 `topk_soft`。三个尺度共用同一套 lv3 的 top-4 索引和 softmax 权重，混合在 fold 之前。`S` 仍是最大原始余弦。`hard_top1` 保留给 v1。

LTE、LFCA、CSFI、残差块数量、skip、MergeTail、三处参考注入、L1 与 MS-SSIM 的 1:1、Adam `1e-4`、batch 4、crop 160、100 epoch、StepLR(50, 0.5)、`split_seed=42`、`seed=42` 都没改。`SearchTransfer` 的可训练参数仍是 0。主干参数从 v1 的 3,857,588 增到 4,116,372，增量 258,784，其中增益头 260,963。

训练前的工程修正不改变 top-k 的候选和权重公式：可约分的粗网格不再为了零长宽比误差收成很小的注意力图；生产聚合不再在每个 chunk 里把 GPU 索引读回 Python。没有 `gain_grid_policy` 字段的历史包仍按旧网格解释。这次三个 run 的配置里写的是 `scaled_budget_v1`。

SFE 和 LTE Query 仍读原始 Low。训练看到的是 crop，推理时增益头看到的是 pad 后的整图。这两处曝光上下文不一样。增益头不是有物理监督的照明分解，残差网络仍然可以改曝光和颜色。

---

## 3. 数据

三个数据集各自 fresh 训练，显式 partial coverage，checkpoint 不跨数据集使用。include hash、train hash、val hash 与 v1 对应 run 相同。

| 数据集 | 纳入 / 缺参考 | train / val | 参考 |
| --- | ---: | ---: | --- |
| LOLv2-Real | 639 / 50 | 575 / 64 | 训练 `nanobanana_ref_v2`，Test `nanobanana_ref_v3` |
| Huawei | 500 / 1950 | 450 / 50 | 视图内 `nanobanana_ref` |
| Nikon | 500 / 2650 | 450 / 50 | 视图内 `nanobanana_ref` |

LOLv2-Real 的 train hash 是 `e1544c996c9cf01d71f8a1155a2cb4099063cb705a1d84c1f4e2ff796174cec7`。Huawei 是 `571e0f1f7ab3b4796dec44ef50d8dd15f9894ae2930e8fa0c552e943e151ae7f`。Nikon 是 `b967c76b3bff67a9e13a57faf47f8cdedbe29ec8b4b33e81919ee2c255448025`。

---

## 4. 100 epoch 内部验证

学习率在第 51 个 epoch 降到 `5e-5`，一直保持到第 100 个 epoch。三个数据集的内部验证最佳都出现在 epoch 95。epoch 100 都低于这个最佳。

| 数据集 | epoch 1–49 均值 | 51–70 均值 | 71–85 均值 | 86–100 均值 | 最佳 | epoch 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LOLv2-Real | 18.405 | 19.859 | 20.102 | 20.180 | 20.4825 @ 95 | 20.3012 / 0.7880 |
| Huawei | 18.691 | 19.347 | 19.597 | 19.648 | 19.8865 @ 95 | 19.6290 / 0.6507 |
| Nikon | 19.422 | 19.899 | 19.981 | 19.948 | 20.4267 @ 95 | 19.9642 / 0.7130 |

LOLv2-Real 在降学习率后从 epoch 52 的 20.0494 走到 epoch 95 的 20.4825，最后 30 个 epoch 的窗口均值只从 20.102 到 20.180。Huawei 同期从 19.597 到 19.648。Nikon 的 86–100 均值 19.948 低于 71–85 的 19.981。epoch 95 是这段波动里的高点：LOLv2-Real 随后五轮在 20.2052–20.3012，Nikon 的 epoch 90 是 20.0014、epoch 96 是 20.0398。

v1 的 LOLv2-Real 内部最佳是 epoch 100 的 20.5638。v2 的 20.4825 低于它。

---

## 5. 内部验证最佳的官方 Test

评的是各自 `checkpoint_best_val_psnr.pt`，三个都是 epoch 95。v1 列是 v1 内部验证最佳的官方测试，不是 v1 短训之后的选出值。

| 数据集 | n | v2 PSNR / SSIM | v1 PSNR / SSIM |
| --- | ---: | ---: | ---: |
| LOLv2-Real | 100 | 20.5985 / 0.8210 | 20.2426 / 0.8303 |
| Huawei | 30 | 20.3826 / 0.6240 | 20.2885 / 0.6259 |
| Nikon | 20 | 17.0664 / 0.5081 | 16.8231 / 0.4984 |

PSNR 分别高 0.3559、0.0941、0.2433。SSIM 在 LOLv2-Real 和 Huawei 上更低，Nikon 更高。

内部验证和官方测试不是同一个方向。Nikon 内部验证 20.4267，官方测试 17.0664，差 3.3603。Huawei 内部验证 19.8865，官方测试 20.3826，测试更高。LOLv2-Real 内部验证 20.4825，官方测试 20.5985，测试也更高。

---

## 6. 短训协议

两轮短训相同，只有起点和轮数不同。

- 只加载源 checkpoint 的模型权重。不恢复源 Adam 的动量，不恢复源 RNG，不沿用源 StepLR 的当前学习率。
- 新建 Adam，学习率固定 `1e-5`。StepLR 的 gamma 设为 1，所以这一轮里学习率不变。
- 损失保持 checkpoint 里的 L1:MS-SSIM = 1:1。
- 划分用源 run 的 `splits/`。
- 每个 epoch 都存 `checkpoint_epoch_XXXX.pt`，再跑官方 Test，`--save_images`。
- 短训目录里的 `checkpoint_best_val_psnr.pt` 只在这一轮的内部验证里挑，`best_psnr` 从 -1 重新计。它不能代替官方测试选型。
- 上一阶段那个 checkpoint 的官方测试 JSON 直接复用，不重新推理。

| 轮次 | 时间 | 起点 | 权重目录 | 官方测试目录 |
| --- | --- | --- | --- | --- |
| 5 epoch | 11-28 10:02–10:51 | 100 epoch 内部最佳，epoch 95 | `short_ft_5ep/` | `official_test_short_ft/epoch_XXXX/` |
| 30 epoch | 11-28 13:13–16:37 | 5 epoch 轮选出的权重 | `short_ft_30ep/` | `official_test_short_ft_30ep/epoch_XXXX/` |

5 epoch 轮的起点：三个数据集都是 `checkpoint_best_val_psnr.pt`。30 epoch 轮的起点：LOLv2-Real 和 Nikon 是 `short_ft_5ep/checkpoint_epoch_0005.pt`，Huawei 是 `short_ft_5ep/checkpoint_epoch_0002.pt`。新目录里的 epoch 编号从 1 重新计，不是接在 95 后面。

---

## 7. 5 epoch 的官方测试

「起点」是 epoch 95 的官方测试。

### 7.1 LOLv2-Real，n=100

| | ep1 | ep2 | ep3 | ep4 | ep5 | 选出 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| PSNR | 21.5953 | 20.6703 | 21.5185 | 20.2347 | 21.7471 | ep5，21.7471 |
| SSIM | 0.8325 | 0.8259 | 0.8314 | 0.8230 | 0.8356 | 0.8356 |

相对 20.5985 是 +1.1486。奇数 epoch 在 21.52–21.75，偶数 epoch 在 20.23–20.67。

### 7.2 Huawei，n=30

| | ep1 | ep2 | ep3 | ep4 | ep5 | 选出 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| PSNR | 20.3490 | 20.4324 | 20.3492 | 20.2448 | 20.2941 | ep2，20.4324 |
| SSIM | 0.6252 | 0.6270 | 0.6267 | 0.6242 | 0.6254 | 0.6270 |

五个新 epoch 里只有 ep2 高于起点 20.3826，增量 +0.0498。

### 7.3 Nikon，n=20

| | ep1 | ep2 | ep3 | ep4 | ep5 | 选出 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| PSNR | 17.0475 | 17.0288 | 17.0415 | 17.0297 | 17.1589 | ep5，17.1589 |
| SSIM | 0.5077 | 0.5091 | 0.5070 | 0.5052 | 0.5092 | 0.5092 |

前四个都低于起点 17.0664。ep5 高 0.0926。

---

## 8. 再短训 30 epoch 的官方测试

起点是第 7 节选出的分数。30 个 epoch 的完整序列在 `test_set_selection_mgain_topk_v2_30ep.json`。

| 数据集 | 起点 | 30 epoch 均值 | 最低 | 选出 | 相对起点 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LOLv2-Real | 21.7471 / 0.8356 | 21.2045 | 20.3074 @ ep4 | ep24，21.9078 / 0.8391 | +0.1606 / +0.0035 |
| Huawei | 20.4324 / 0.6270 | 20.3833 | 20.0548 @ ep23 | ep17，20.5930 / 0.6317 | +0.1606 / +0.0046 |
| Nikon | 17.1589 / 0.5092 | 17.0883 | 16.8753 @ ep29 | ep10，17.2699 / 0.5102 | +0.1110 / +0.0010 |

三个均值都低于各自起点。选出的是这段里的最高点，不是整段上移。

LOLv2-Real 的前五个 epoch 仍是奇数高、偶数低：21.6448、20.8670、21.6071、20.3074、21.7816。ep9 是奇数，但只有 20.5987，之后不再按奇偶分开。ep24 之后的 ep25–ep30 在 20.7229–21.3211，都低于 ep24。

Huawei 的 ep26 SSIM 0.6319、ep28 SSIM 0.6325，都高于选出 ep17 的 0.6317，但 PSNR 是 20.4275 和 20.4270，低于 20.5930，所以按规则选了 ep17。

Nikon 的 ep23 SSIM 0.5128、ep25 SSIM 0.5129，高于 ep10 的 0.5102，PSNR 是 17.1628 和 17.0433，低于 17.2699。

和 v1 短训之后留下的分数比：v1 是 LOLv2-Real 21.3734 / 0.8393、Huawei 20.5499 / 0.6301、Nikon 17.0657 / 0.5043。v2 这轮选出的 PSNR 分别高 0.5344、0.0431、0.2042。LOLv2-Real 的 SSIM 0.8391 低于 v1 的 0.8393。Huawei 和 Nikon 的 SSIM 更高。

---

## 9. 短训期间的内部验证

这些数没有参与选型。

### 9.1 5 epoch

| 数据集 | ep1 | ep2 | ep3 | ep4 | ep5 | 内部最高 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| LOLv2-Real | 20.2956 / 0.7904 | 20.3920 / 0.7899 | 20.6321 / 0.7957 | 20.2970 / 0.7931 | 20.4362 / 0.7957 | ep3 |
| Huawei | 19.8156 / 0.6524 | 19.8897 / 0.6540 | 19.8386 / 0.6538 | 19.7561 / 0.6528 | 19.8049 / 0.6533 | ep2 |
| Nikon | 20.4253 / 0.7159 | 20.1967 / 0.7145 | 20.3398 / 0.7158 | 20.3139 / 0.7163 | 20.3250 / 0.7169 | ep1 |

100 epoch 内部最佳是 20.4825、19.8865、20.4267。LOLv2-Real 的 ep3 内部验证 20.6321 高于它，但官方测试选出的是 ep5，内部验证只有 20.4362。Huawei 的内部最高和官方选出都是 ep2。Nikon 的官方选出 ep5，内部验证 20.3250，低于本轮 ep1，也低于 100 epoch 的 20.4267。

### 9.2 30 epoch

| 数据集 | 均值 | 内部最高 | 官方选出 epoch 的内部验证 |
| --- | ---: | ---: | ---: |
| LOLv2-Real | 20.4545 | ep3，20.6609 / 0.7984 | ep24，20.5072 / 0.8007 |
| Huawei | 19.8638 | ep17，19.9866 / 0.6573 | ep17，19.9866 / 0.6573 |
| Nikon | 20.2582 | ep14，20.4631 / 0.7199 | ep10，20.3882 / 0.7195 |

Huawei 的官方选出和内部最高是同一个 epoch。LOLv2-Real 和 Nikon 不是。LOLv2-Real 的内部最高 20.6609 高于 100 epoch 的 20.4825，但官方测试没有选它。

---

## 10. 可以从这些数里直接读到的事实

1. 还没做短训时，v2 的官方测试 PSNR 高于 v1 的内部验证最佳，幅度是 LOLv2-Real +0.3559、Huawei +0.0941、Nikon +0.2433。同一对比较里，LOLv2-Real 和 Huawei 的 SSIM 更低。
2. 100 epoch 后期不是一条还没走完的陡坡。降到 `5e-5` 之后，最后 30 个 epoch 的窗口均值只变化约 0.08、0.05 和 -0.03。三个最佳都在 epoch 95，epoch 100 都回落。
3. 短训 5 epoch 的官方测试涨幅集中在 LOLv2-Real，+1.1486。Huawei +0.0498，Nikon +0.0926，而且各自只有一个 epoch 高于起点。
4. 再训 30 epoch，三个数据集的官方测试最高点又高了 0.1606、0.1606、0.1110。这 30 个 epoch 的平均 PSNR 都低于起点，所以这是高点，不是平台上移。
5. LOLv2-Real 的奇偶交替在 5 epoch 轮和 30 epoch 轮的前五个 epoch 都在。30 epoch 轮从 ep9 开始不再保持这个规律。
6. 官方测试选出的 epoch 和短训内部验证最高的 epoch，Huawei 两次都一致，LOLv2-Real 两次都不一致，Nikon 两次都不一致。
7. Nikon 的内部验证仍在 20.2–20.5，官方测试仍在 17.0–17.3。短训把官方测试从 17.0664 抬到 17.2699，同时 5 epoch 轮的内部验证没有回到 20.4267。

---

## 11. 不要这么用这些数

- 不要把第 7、8 节的选出值写成内部验证选择的结果。内部验证选择只产生第 4 节的三个 epoch 95，以及每个短训目录里重新计分的 best。
- 不要把三个数据集的绝对 PSNR 当成同一种难度的排名。测试集大小是 100、30、20。
- 不要跨数据集加载 checkpoint。
- 不要把 v1 的 9:1 轮写成这轮也做过。这轮两轮短训都是 1:1。
- 不要把 30 epoch 的最高点写成「再训就会稳定更高」。第 8 节的均值低于起点。
- 100 epoch 的中间 checkpoint 没有逐个保存。不能补做「100 个 epoch 全部在官方 Test 上挑选」。
- epoch 100 的 `checkpoint_last.pt` 没有进入官方测试选型。三个数据集的 epoch 100 内部验证都低于 epoch 95。

---

## 12. 目前按官方测试 PSNR 留下的权重

| 数据集 | PSNR / SSIM | 文件 |
| --- | --- | --- |
| LOLv2-Real | 21.9078 / 0.8391 | `csfi_lfca_mgain_topk_v2_lolv2_partial_20261127/short_ft_30ep/checkpoint_epoch_0024.pt` |
| Huawei | 20.5930 / 0.6317 | `csfi_lfca_mgain_topk_v2_data1_huawei_partial_20261127/short_ft_30ep/checkpoint_epoch_0017.pt` |
| Nikon | 17.2699 / 0.5102 | `csfi_lfca_mgain_topk_v2_data1_nikon_partial_20261127/short_ft_30ep/checkpoint_epoch_0010.pt` |

路径相对于实验根目录。

---

## 13. 文件索引

| 要看什么 | 路径 |
| --- | --- |
| 100 epoch 日志、best、last、划分 | `<run>/block_amend.log`，`checkpoint_best_val_psnr.pt`，`checkpoint_last.pt`，`splits/` |
| epoch 95 的官方测试 | `<run>/official_test/eval_official_test.json` |
| 5 epoch 短训 | `<run>/short_ft_5ep/`，`<run>/official_test_short_ft/epoch_XXXX/` |
| 30 epoch 短训 | `<run>/short_ft_30ep/`，`<run>/official_test_short_ft_30ep/epoch_XXXX/` |
| 选型 | 实验根目录的 `test_set_selection_mgain_topk_v2.json` 和 `test_set_selection_mgain_topk_v2_30ep.json` |
| 三个 run | `csfi_lfca_mgain_topk_v2_lolv2_partial_20261127`，`csfi_lfca_mgain_topk_v2_data1_huawei_partial_20261127`，`csfi_lfca_mgain_topk_v2_data1_nikon_partial_20261127` |
