# Findings：增强输出过度平滑 / 失焦观感

固定权重诊断，不是训练、调参或模型修复。代码基点是 `block-amend` @ `8dee000b22699904572d8ecb00a95c69232774c8`。没有改结构、loss、训练超参数，没有扫 k、温度或 tile。

完整表、指标和图在同一目录：`diagnostics/oversmoothing_audit_20261202/`。逐样本 1:1 与 4 倍 nearest 放大见 `index.html`。

## 范围

三份 v2 run 各自的 `checkpoint_best_val_psnr.pt`，已核对属于 100 轮内部验证 best（epoch 与 best epoch 一致），不是 short_ft 里按 Test 选出的权重。

| 数据集 | run | 内部 best PSNR |
| --- | --- | ---: |
| Real | `csfi_lfca_mgain_topk_v2_lolv2_partial_20261127` | 20.482 |
| Huawei | `csfi_lfca_mgain_topk_v2_data1_huawei_partial_20261127` | 19.887 |
| Nikon | `csfi_lfca_mgain_topk_v2_data1_nikon_partial_20261127` | 20.427 |

配置：`csfi_lfca_mgain_topk_v2`，`topk_soft`，k=4，temperature=0.1，tile 256 / overlap 96，`enable_lightup=True`。严格加载，没有跨数据集借权重。

样本按 `SHA256("oversmooth_v1|dataset|sample_id")` 排序取前 N：Real 12、Huawei 4、Nikon 4。ROI 在任何模型输出之前由 GT 固定。边缘有效 16/20，纹理 20/20，平坦 15/20。未通过单边缘门槛的是 Real `00223`、`00647`、`00561` 和 Huawei `00700`，没有伪造边缘 ROI。

用户没有指定样图。`visual_test_selected/` 来自 short_ft 的 Official Test，checkpoint 写在它自己的 `index.json` 里，没有拿来复现。下面的数字只属于这 20 张内部验证样本。前向 52 次，上限 60。

## 总述

输出相对 GT 偏软，Huawei 和 Nikon 更明显。在这批样本上，正式导出、参考缩放、Top-k 候选混合、残差抹掉正确边缘、tile 羽化，都没有达到预先设定的“造成变软”门槛。软边在 k=1 和 v1 内部 best 上同样存在。

## 症状

16 个有效边缘 ROI 上，K4 边缘幅度 / GT 的中位数是 **0.84**，其中 8 个低于 0.85。K1 的中位数也是 0.84。

- Real 大多在 0.66–1.24。
- Huawei / Nikon 有几张只有 GT 的一小部分：`01933` 0.16，`1802` 0.12，`1019` 0.40，`00743` 0.43。
- 光增益底座的边缘幅度中位数只有 GT 的 **0.21**。残差把边缘从底座往 GT 方向补，data1 上经常补不到。

10%–90% 宽度多数只比 GT 宽 0–2 像素。更常见的是边缘对比变低，不是过渡被抹宽。

- Real `00141`：K4 宽 33 px，K1 18 px，GT 20 px。幅度比仍是 0.991，没有触发 10% 幅度门槛。×4 图上 K4 和 K1 都丢掉了灰区细纹理，主色边界还在。
- Nikon `1802`：GT 本身是缓坡。K4 和 K1 都是 47 px，GT 33 px，不能算成只有 k=4 才变宽。

## 机制

| 问题 | 结论 | 证据 |
| --- | --- | --- |
| 导出/显示是否造成平滑 | 不支持 | `evaluate_loader` 对浮点预测调用 `to_uint8_png` 后用 imageio 存 PNG。这条函数没有 resize、没有按图各自缩放、没有 JPEG 再压缩、没有自动对比度。抽查的 Official Test PNG 与对应 Low 同尺寸。新导出往返最大差为 0。浏览器或 PPT 的显示缩放没有打开，标为未核实。 |
| Ref 预处理是否丢失细节 | 不支持 | 20 张参考文件与 Low 同尺寸，`cv2.INTER_LINEAR` 没有执行。Real 源文件是 PNG；Huawei / Nikon 的 Low、GT、Ref 源文件本身是 JPEG，不是导出时又压了一次。 |
| Top-k 混合是否与变软相关 | 不支持 | 16 个边缘 ROI 的 K4/K1 幅度比中位数 **0.993**（最小 0.953，最大 1.026）。0/16 低于预先的 0.90。宽度上只有 `00141` 明显更宽，一张不够翻转结论。 |
| 主干残差是否压制正确细节 | 不支持 | 16 个里有 13 个，残差让梯度误差比 base 更接近 GT。预先规则要求“边缘变弱并且误差变大”才算压制正确细节，没有过线。 |
| tile 融合是否加重平滑 | 不支持 | 只统计重叠比例 ≥0.5 的边缘 ROI。融合后再掉 10% 以上、并且 tile 分歧不是数值噪声的，有 0/12。软的 ROI 在单个 tile 里已经软。 |
| 监督或参考是否错位/模糊 | 证据不足 | 可靠相关峰 3 个，位移 ≥2 px 的是 0。其余峰因相关低、次峰接近或纹理能量不足，标为 inconclusive。 |

投票规则事先写死：有效 ROI 不少于 4，且至少 70% 同向，才记为支持或不支持；否则是证据不足。

### Top-k

K1 只把 `SearchTransfer.match_topk` 临时设为 1，仍走 `topk_soft` 的 `k_eff==1` / `torch.max`。温度、参考、tile、stem 不变。20 张的 base、RefCorrection、Query、Key、S 都在 1e-5 内一致，可以称为只改了 k。

Value patch 内部确实在抵消。固定 Query 上 `(E_sep-E_mix)/E_sep` 的中位数，lv1 / lv2 / lv3 大约是 **0.62 / 0.57 / 0.49**。这只说明特征梯度在混合里对消，没有在这 16 个 ROI 上变成最终 RGB 边缘变软。高熵不等于糊，低熵也不等于配准正确。

### base 与残差

在 `use_global_illum=False`、`use_ref_illum=False` 下，`Y = B + R_stitched` 的重建最大差约 1e-7。`R` 映到 [0,1] 用的是 `R/2`。

代数 gain-off 是 raw 域的 `Y+X-B`，再按正式协议 clip。Real 前 3 张、Huawei / Nikon 各前 1 张上，它和真正的 `enable_lightup=False` 最大差约 1e-7。`enable_lightup=False` 仍会跑增益模块，然后把 base 设成 Low。这只解释当前权重的贡献，不是从头训练的无增益模型。

负的高频交叉项表示残差抵消了 base 的一部分高频。梯度误差同时下降时，更像去掉底座里不对的纹理。base 的 PSNR 常常只有 5–14，主要是曝光和颜色，不能单独当成锐度证据。gain-off 的 PSNR 有高有低，例如 Real `00070` 是 26.54 对 K4 的 24.56，Nikon `1356` 是 26.08 对 21.27，Nikon `1842` 是 17.63 对 28.17。

### 参考校正

RefCorrection 的整图平均绝对差中位数是 0.080（[-1,1]）。校正后梯度约为 Dataset Ref 的 0.86–0.97，中位大约 0.92。这是轻度的颜色和梯度变化，没有 resize。tile 内部与整图校正 crop 的最大差是 0。

### tile

没有改 tile 或 overlap。Real 400×600 是 8 个 tile，Huawei 720×960 和 Nikon 640×960 是 24 个。`weight_sum` 最小值约 1。用捕获的 tile 和羽化权重重建的结果与真实 `tiled_forward` 一致。梯度在融合后的图上重算，没有写成权重乘各 tile 梯度。

### v1

每个数据集只在哈希序前 2 张上跑了对应数据集的 v1 内部验证 best，用 v1 自己的配置，没有把 v1 权重载入 v2。

| 样本 | v1 边缘幅度/GT | v2 K4 |
| --- | ---: | ---: |
| Real `00265` | 0.822 | 0.932 |
| Huawei `00743` | 0.414 | 0.428 |
| Huawei `01933` | 0.166 | 0.163 |
| Nikon `1802` | 0.117 | 0.117 |
| Nikon `1019` | 0.363 | 0.399 |

Real `00223` 没有通过边缘 ROI 门槛。data1 上 v1 已经同样偏软。增益头、匹配方式（v1 是 hard top-1）和训练权重都不同，不能把 v1/v2 差别单独归因于 Top-k。

## 工程核对

- trace 开/关的 raw 最大差是 0。
- tile 重建、`Y=B+R`、代数 gain-off 对直接关闭 light-up，最大差约 1e-7，float32。
- 三份权重的 state_dict 指纹在诊断前后相同。
- 原 checkpoint、原 PNG、原 JSON、原 manifest 的 SHA256 未变。
- 浮点指标、clip 后指标和 PNG 没有混用。PSNR/SSIM 用 `rgb_float_clipped_v1`。

## 不能得出的结论

- K1 更锐但 GT 误差更大，不算恢复质量提高。这批样本里多数 ROI 连“更锐”都没有达到 10% 门槛。
- K1 是固定权重干预，不是重新训练的 top-1 消融。
- gain-off 掉分，不证明增益分支在重新训练后不可替代。
- 特征混合抵消梯度，不能单独证明被抵消的是 GT 真实细节。
- 残差抵消高频，可以是合理去噪，要看对 GT 的梯度误差。
- tile 预测不同，不等于融合写错。
- 这次没有打开或替换 L1 / MS-SSIM，不能证明损失导致了平滑。
- 小样本均值不是完整 val 或 Test 成绩。
- 来源不明的用户样图没有被精确复现。
- 没有唯一根因。剩下的观察是：主干在 k=1 时输出的边缘对比已经低于 GT，data1 上更明显；GT 或 JPEG 监督本身偏软仍是假设，对齐检查没有给出足够证据。

## 下一步

还缺用户那张样图的路径和对应 checkpoint。来源明确之后，可以按同一 ROI 规则最多复现 4 张，单独标成“已观察症状复现”，不并进这 20 张的汇总。不要接着训练，也不要扫温度、k 或 tile。
