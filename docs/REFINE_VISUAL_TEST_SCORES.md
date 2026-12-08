# Refine 图跑分

nanobanana 对选型集的官方测试增强图做了一次 refine。这里整理两套分数：直接把 refine PNG 和 GT 比较，以及把 refine 图当作参考再跑一次模型。

权重是各数据集 `visual_test_selected` 里的 short-finetune 选型包，模型身份都是 `csfi_lfca_mgain_topk_v2`。不是 block-amend v3。

| 数据集 | 张数 | checkpoint |
| --- | ---: | --- |
| LOLv2-Real | 100 | `csfi_lfca_mgain_topk_v2_lolv2_partial_20261127/short_ft_30ep/checkpoint_epoch_0024.pt` |
| data1 Huawei | 30 | `csfi_lfca_mgain_topk_v2_data1_huawei_partial_20261127/short_ft_30ep/checkpoint_epoch_0017.pt` |
| data1 Nikon | 20 | `csfi_lfca_mgain_topk_v2_data1_nikon_partial_20261127/short_ft_30ep/checkpoint_epoch_0010.pt` |

实验根目录是 `/root/data/experiments/TTSR-lowlight-block-amend`。refine 图在 `/root/data/Loop_refine/block-amend-v3/refine_visual_test_selected/`。

## 1. 直接测 refine PNG

协议 `png_uint8_rgb_v1`：uint8 图解码成 `[0,255]` 浮点后算 RGB PSNR 和三通道平均 SSIM。不 resize，不做亮度或颜色对齐。GT 方面，LOLv2 是 `Test/Normal/normal{id}.png`，Huawei / Nikon 是视图里的 `Test/Normal/{id}.jpg`。

「原增强 PNG」是送去 refine 的那批模型导出图，用同一协议重算，所以和 refine 的差值可以比较。旁边的浮点参考是当时官方测试 JSON 里的 `rgb_float_clipped_v1`，只说明来源，不能和 PNG 分数当成同一个数。

| 数据集 | refine PSNR | refine SSIM | 原增强 PNG PSNR | 原增强 PNG SSIM | ΔPSNR | ΔSSIM | 原浮点 PSNR / SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LOLv2-Real | 17.5774 | 0.7418 | 21.9066 | 0.8385 | -4.3293 | -0.0967 | 21.9078 / 0.8391 |
| Huawei | 18.0135 | 0.5677 | 20.5922 | 0.6311 | -2.5786 | -0.0634 | 20.5930 / 0.6317 |
| Nikon | 16.8441 | 0.4645 | 17.2696 | 0.5097 | -0.4254 | -0.0452 | 17.2699 / 0.5102 |

逐图结果：

- `refine_visual_test_selected/scores/lolv2_real.json`
- `refine_visual_test_selected/scores/data1_huawei.json`
- `refine_visual_test_selected/scores/data1_nikon.json`

三个数据集上，refine PNG 的 PSNR 和 SSIM 都低于送去 refine 的原增强图。LOLv2 平均低 4.33 dB，Huawei 低 2.58 dB，Nikon 低 0.43 dB。

## 2. 把 refine 图当作参考再测

Low 和 GT 仍是各自的官方测试集。参考从原来的 `nanobanana_ref` 换成 refine 图，目录名 `refine_visual_selected`。权重与上一节相同。指标是模型前向的 `rgb_float_clipped_v1`，和当时那次官方测试同一口径。

| 数据集 | 原参考 PSNR | 原参考 SSIM | refine 参考 PSNR | refine 参考 SSIM | ΔPSNR | ΔSSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LOLv2-Real | 21.9078 | 0.8391 | 19.1529 | 0.8086 | -2.7549 | -0.0305 |
| Huawei | 20.5930 | 0.6317 | 20.0160 | 0.6243 | -0.5769 | -0.0074 |
| Nikon | 17.2699 | 0.5102 | 16.9091 | 0.5113 | -0.3608 | +0.0011 |

输出目录：

- `csfi_lfca_mgain_topk_v2_lolv2_partial_20261127/official_test_refine_ref_ep0024`
- `csfi_lfca_mgain_topk_v2_data1_huawei_partial_20261127/official_test_refine_ref_ep0017`
- `csfi_lfca_mgain_topk_v2_data1_nikon_partial_20261127/official_test_refine_ref_ep0010`

每个目录里有 `eval_official_test.json` 和 `images_official_test/`。三份日志里的参考目录都是 `refine_visual_selected`。

换成 refine 参考后，三个数据集的 PSNR 都下降。SSIM 在 LOLv2 和 Huawei 上下降，在 Nikon 上高 0.0011。

## 读数时分开的两套口径

直接测的是已经量化的 PNG / JPEG。作为参考再测的是模型重新前向后的浮点预测。第 1 节的 17.5774 和第 2 节的 19.1529 不是同一次计算，不能相减。原增强 PNG 和原浮点官方测试很接近，是因为 PNG 只多了一次 uint8 取整。
