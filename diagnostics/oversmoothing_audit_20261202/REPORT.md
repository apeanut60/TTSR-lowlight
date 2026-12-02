# 增强输出过度平滑 / 失焦观感：固定权重诊断

这是 `block-amend` @ `8dee000b22699904572d8ecb00a95c69232774c8` 上的固定权重检查。没有训练、没有改 loss、没有改结构、没有扫 k 或 tile。

用户没有指定某一张样图。`visual_test_selected/` 里的图来自 short_ft 的 Official Test 导出，checkpoint 写在它自己的 `index.json` 里，**不是**这次诊断的权重，也没有拿来复现。下面的数字只属于内部验证集上按哈希抽出的固定样本。

| 问题 | 结论状态 | 主要证据 |
| --- | --- | --- |
| 导出/显示是否造成平滑 | 不支持 | 抽查的已有 Official Test PNG 与对应 Low 同尺寸，格式是 PNG。evaluate_loader 用 to_uint8_png 后 imageio 存 PNG，这条函数里没有 resize。浏览器或 PPT 的显示缩放没有在这次打开，标为未核实。 |
| Ref预处理是否丢失细节 | 不支持 | 选中的样本里，参考文件和送入模型的尺寸一致，数据集没有做 resize。 |
| Top-k混合是否与变软相关 | 不支持 | 16 个边缘 ROI 的 K4/K1 幅度比中位数 0.993，没有一张低于 0.90。特征梯度抵消的中位数约 0.5–0.6，但没有变成最终边缘变软。宽度例外只有 00141。 |
| 主干残差是否压制正确细节 | 不支持 | 在 16 个有效边缘 ROI 里，有 13 个是残差让梯度误差更接近 GT。预先规则把「变软且误差变大」才算压制正确细节，这一项没有过线。 |
| tile融合是否加重平滑 | 不支持 | 只统计重叠比例≥0.5 的边缘 ROI。融合结果的边缘幅度比「完整盖住该 ROI 的各 tile」最小值还低 10% 以上、并且 tile 预测分歧不是数值噪声的，有 0/12。tile 预测不同本身不是融合错误。 |
| 监督或参考是否存在错位/模糊 | 证据不足 | 可靠峰 3 个，其中位移≥2px 的有 0 个，没有到 70%。 |

## 输出相对 GT 的症状

上面的表回答的是「哪一个机制在制造变软」，不是「输出和 GT 一样锐」。

16 个通过门槛的边缘 ROI 上，K4 边缘幅度 / GT 的中位数是 0.84，有 8 个低于 0.85。Real 大多在 0.66–1.24；Huawei / Nikon 里有几张只有 GT 的 0.12–0.43（`01933`、`1802`、`1019`、`00743`）。K1 的中位数是 0.84，和 K4 几乎一样。base 的中位数只有 0.21：光增益底座本身几乎没有这些边缘，残差把幅度从底座往 GT 方向补，但在 data1 上经常补不到 GT。

10%–90% 宽度多数和 GT 差 0–2 像素，所以更常见的是边缘对比变低，不是过渡被抹得很宽。明确更宽、而且 K4 和 K1 不一样的只有 Real `00141`（K4 33、K1 18、GT 20）。同一块的 ×4 图上，K4 和 K1 都丢掉了 GT 灰区里的细纹理，两条主边界还在，肉眼差别不大。`1802` 的 GT 本身就是一段缓坡，K4 和 K1 都是 47 像素宽，不能算成 Top-k 才变宽。

RefCorrection 的整图平均绝对差中位数（[-1,1]）是 0.080。梯度幅度比（校正后 / Dataset Ref）落在 0.86–0.97，中位大约 0.92。这是轻度的梯度下降，加上颜色/亮度变化；没有缩放大掉高频。

## 样本

选择规则：`SHA256("oversmooth_v1|dataset|sample_id")` 升序取前 N。Real 12、Huawei 4、Nikon 4。ROI 在任何前向之前由 GT 固定。

| 数据集 | id | K4 PSNR | K1 PSNR | base PSNR | gain-off PSNR | 边缘幅度 K4/K1 | 前提 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| lolv2_real | 00223 | 23.060 | 22.953 | 6.508 | 22.657 |  | ok |
| lolv2_real | 00265 | 24.277 | 24.321 | 8.115 | 24.708 | 0.969 | ok |
| lolv2_real | 00308 | 21.657 | 21.788 | 8.198 | 17.009 | 1.012 | ok |
| lolv2_real | 00165 | 24.279 | 24.454 | 7.039 | 23.676 | 0.957 | ok |
| lolv2_real | 00505 | 23.683 | 23.749 | 7.753 | 23.130 | 0.953 | ok |
| lolv2_real | 00141 | 15.776 | 15.768 | 9.584 | 16.613 | 0.991 | ok |
| lolv2_real | 00647 | 19.573 | 19.909 | 5.693 | 20.467 |  | ok |
| lolv2_real | 00195 | 17.368 | 17.307 | 4.688 | 16.720 | 1.011 | ok |
| lolv2_real | 00561 | 16.472 | 16.134 | 10.709 | 16.419 |  | ok |
| lolv2_real | 00070 | 24.559 | 24.852 | 5.589 | 26.540 | 0.979 | ok |
| lolv2_real | 00215 | 23.388 | 23.147 | 7.204 | 21.384 | 0.974 | ok |
| lolv2_real | 00579 | 24.667 | 24.529 | 6.937 | 22.174 | 0.961 | ok |
| data1_huawei | 00743 | 19.124 | 19.005 | 11.438 | 15.260 | 0.997 | ok |
| data1_huawei | 01933 | 15.155 | 15.117 | 8.716 | 12.964 | 0.994 | ok |
| data1_huawei | 00199 | 21.455 | 21.549 | 14.365 | 20.508 | 0.997 | ok |
| data1_huawei | 00700 | 17.965 | 17.651 | 12.123 | 15.179 |  | ok |
| data1_nikon | 1802 | 12.797 | 12.830 | 7.226 | 10.558 | 0.994 | ok |
| data1_nikon | 1019 | 21.779 | 21.716 | 14.423 | 21.344 | 1.026 | ok |
| data1_nikon | 1842 | 28.169 | 28.163 | 11.935 | 17.634 | 1.000 | ok |
| data1_nikon | 1356 | 21.266 | 21.169 | 16.854 | 26.081 | 0.967 | ok |

PSNR/SSIM 用 `rgb_float_clipped_v1`，作用在未量化的浮点预测上。PNG 只用于查看。
小样本均值不是完整 val 或 Test 成绩。

## 工程核对

- hook_restore_after_exception: True
- trace_on_off_max_abs: {'dataset': 'lolv2_real', 'id': '00223', 'max_abs': 0.0, 'dtype': 'float32', 'tol': 0.0001, 'pass': True}
- gainoff_direct_max_abs: [{'dataset': 'lolv2_real', 'id': '00223', 'max_abs': 2.384185791015625e-07, 'tol': 0.0001, 'pass': True, 'note': 'enable_lightup=False still evaluates the gain module, then sets base=low'}, {'dataset': 'lolv2_real', 'id': '00265', 'max_abs': 3.5762786865234375e-07, 'tol': 0.0001, 'pass': True, 'note': 'enable_lightup=False still evaluates the gain module, then sets base=low'}, {'dataset': 'lolv2_real', 'id': '00308', 'max_abs': 2.384185791015625e-07, 'tol': 0.0001, 'pass': True, 'note': 'enable_lightup=False still evaluates the gain module, then sets base=low'}, {'dataset': 'data1_huawei', 'id': '00743', 'max_abs': 4.172325134277344e-07, 'tol': 0.0001, 'pass': True, 'note': 'enable_lightup=False still evaluates the gain module, then sets base=low'}, {'dataset': 'data1_nikon', 'id': '1802', 'max_abs': 5.811452865600586e-07, 'tol': 0.0001, 'pass': True, 'note': 'enable_lightup=False still evaluates the gain module, then sets base=low'}]
- recon: [{'dataset': 'lolv2_real', 'id': '00223', 'blend_max_abs': 2.0322004190553855e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 2.128789182709312e-07, 'weight_min': 0.9999999403953552, 'n_tiles_captured': 8, 'n_spans': 8, 'rc_interior_max_abs': 0.0}, {'dataset': 'lolv2_real', 'id': '00265', 'blend_max_abs': 2.418686155802874e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 2.506493588239067e-07, 'weight_min': 0.9999999403953552, 'n_tiles_captured': 8, 'n_spans': 8, 'rc_interior_max_abs': 0.0}, {'dataset': 'lolv2_real', 'id': '00308', 'blend_max_abs': 1.6288710225076386e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 1.6546081782475852e-07, 'weight_min': 0.9999999403953552, 'n_tiles_captured': 8, 'n_spans': 8, 'rc_interior_max_abs': 0.0}, {'dataset': 'lolv2_real', 'id': '00165', 'blend_max_abs': 2.1146114392855964e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 2.1146114392855964e-07, 'weight_min': 0.9999999403953552, 'n_tiles_captured': 8, 'n_spans': 8, 'rc_interior_max_abs': 0.0}, {'dataset': 'lolv2_real', 'id': '00505', 'blend_max_abs': 2.713717819347039e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 2.715808504749617e-07, 'weight_min': 0.9999999403953552, 'n_tiles_captured': 8, 'n_spans': 8, 'rc_interior_max_abs': 0.0}, {'dataset': 'lolv2_real', 'id': '00141', 'blend_max_abs': 3.000922228491021e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 3.009216515970081e-07, 'weight_min': 0.9999999403953552, 'n_tiles_captured': 8, 'n_spans': 8, 'rc_interior_max_abs': 0.0}, {'dataset': 'lolv2_real', 'id': '00647', 'blend_max_abs': 1.6500197064228672e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 1.6707696048889886e-07, 'weight_min': 0.9999999403953552, 'n_tiles_captured': 8, 'n_spans': 8, 'rc_interior_max_abs': 0.0}, {'dataset': 'lolv2_real', 'id': '00195', 'blend_max_abs': 2.1548513151614657e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 2.1956542761714104e-07, 'weight_min': 0.9999999403953552, 'n_tiles_captured': 8, 'n_spans': 8, 'rc_interior_max_abs': 0.0}, {'dataset': 'lolv2_real', 'id': '00561', 'blend_max_abs': 1.7374603811237677e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 1.7374603822339907e-07, 'weight_min': 0.9999999403953552, 'n_tiles_captured': 8, 'n_spans': 8, 'rc_interior_max_abs': 0.0}, {'dataset': 'lolv2_real', 'id': '00070', 'blend_max_abs': 1.9209982871082332e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 1.8890994257780847e-07, 'weight_min': 0.9999999403953552, 'n_tiles_captured': 8, 'n_spans': 8, 'rc_interior_max_abs': 0.0}, {'dataset': 'lolv2_real', 'id': '00215', 'blend_max_abs': 2.152977831570979e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 2.1463355415196617e-07, 'weight_min': 0.9999999403953552, 'n_tiles_captured': 8, 'n_spans': 8, 'rc_interior_max_abs': 0.0}, {'dataset': 'lolv2_real', 'id': '00579', 'blend_max_abs': 2.1736845989828169e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 2.4593971859054875e-07, 'weight_min': 0.9999999403953552, 'n_tiles_captured': 8, 'n_spans': 8, 'rc_interior_max_abs': 0.0}, {'dataset': 'data1_huawei', 'id': '00743', 'blend_max_abs': 3.958252299263165e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 3.7039794076321186e-07, 'weight_min': 0.9999998807325028, 'n_tiles_captured': 24, 'n_spans': 24, 'rc_interior_max_abs': 0.0}, {'dataset': 'data1_huawei', 'id': '01933', 'blend_max_abs': 3.185323043108923e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 3.3302270074919704e-07, 'weight_min': 0.9999998807325028, 'n_tiles_captured': 24, 'n_spans': 24, 'rc_interior_max_abs': 0.0}, {'dataset': 'data1_huawei', 'id': '00199', 'blend_max_abs': 2.441170333655762e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 2.442438553629245e-07, 'weight_min': 0.9999998807325028, 'n_tiles_captured': 24, 'n_spans': 24, 'rc_interior_max_abs': 0.0}, {'dataset': 'data1_huawei', 'id': '00700', 'blend_max_abs': 2.549047073419075e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 2.763001387684483e-07, 'weight_min': 0.9999998807325028, 'n_tiles_captured': 24, 'n_spans': 24, 'rc_interior_max_abs': 0.0}, {'dataset': 'data1_nikon', 'id': '1802', 'blend_max_abs': 4.921063445628704e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 5.186114431232625e-07, 'weight_min': 0.9999998807325028, 'n_tiles_captured': 24, 'n_spans': 24, 'rc_interior_max_abs': 0.0}, {'dataset': 'data1_nikon', 'id': '1019', 'blend_max_abs': 2.109253849358339e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 2.149920619309853e-07, 'weight_min': 0.9999998807325028, 'n_tiles_captured': 24, 'n_spans': 24, 'rc_interior_max_abs': 0.0}, {'dataset': 'data1_nikon', 'id': '1842', 'blend_max_abs': 1.7562937293380543e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 1.8478739205463057e-07, 'weight_min': 0.9999998807325028, 'n_tiles_captured': 24, 'n_spans': 24, 'rc_interior_max_abs': 0.0}, {'dataset': 'data1_nikon', 'id': '1356', 'blend_max_abs': 2.1686224127570597e-07, 'add_max_abs': 0.0, 'full_add_max_abs': 2.675630486059788e-07, 'weight_min': 0.9999998807325028, 'n_tiles_captured': 24, 'n_spans': 24, 'rc_interior_max_abs': 0.0}]
- state_sha256_lolv2_real: {'before': '2acf969952eba08a58dd1ca88c2300ffd07cb5229fa692035e6ca422718a3f0c', 'after': '2acf969952eba08a58dd1ca88c2300ffd07cb5229fa692035e6ca422718a3f0c', 'same': True}
- state_sha256_data1_huawei: {'before': '76d1d55cf3a6bebd921913a16de8bfec95297c2233ad2ba53adbf129e324b283', 'after': '76d1d55cf3a6bebd921913a16de8bfec95297c2233ad2ba53adbf129e324b283', 'same': True}
- state_sha256_data1_nikon: {'before': 'afa9978c7b1377e0860b37749bdc5e7de562b4bf9c154dd6ad7617be0beca37f', 'after': 'afa9978c7b1377e0860b37749bdc5e7de562b4bf9c154dd6ad7617be0beca37f', 'same': True}
- original_files_unchanged: True

## 分项

### 导出和显示

`block_amend_main.evaluate_loader` 对每张图调用 `tiled_forward`，再 `to_uint8_png`，再 `imageio.imsave` 写 PNG。这段没有把图缩小再放大，也没有按图各自 resize，没有 JPEG 重压缩，没有自动对比度。训练日志里的 Official Test 导出指向 `checkpoint_best_val_psnr.pt`。`visual_test_selected/index.json` 写明那些拷贝来自 short_ft 的 Test 导出，不是这次的诊断对象。用户若在浏览器或幻灯片里看过缩小的图，那一层没有被复现。

抽查：`[{"dataset": "lolv2_real", "log_mentions_best": true, "log_mentions_short_ft": false, "samples": [{"png": "/root/data/experiments/TTSR-lowlight-block-amend/csfi_lfca_mgain_topk_v2_lolv2_partial_20261127/official_test/images_official_test/00690.png", "format": "PNG", "png_wh": [600, 400], "low": "/root/data/datasets/lol-v2-real/Test/Low/low00690.png", "low_wh": [600, 400], "same_size": true}, {"png": "/root/data/experiments/TTSR-lowlight-block-amend/csfi_lfca_mgain_topk_v2_lolv2_partial_20261127/official_test/images_official_test/00691.png", "format": "PNG", "png_wh": [600, 400], "low": "/root/data/datasets/lol-v2-real/Test/Low/low00691.png", "low_wh": [600, 400], "same_size": true}, {"png": "/root/data/experiments/TTSR-lowlight-block-amend/csfi_lfca_mgain_topk_v2_lolv2_partial_20261127/official_test/images_official_test/00692.png", "format": "PNG", "png_wh": [600, 400], "low": "/root/data/datasets/lol-v2-real/Test/Low/low00692.png", "low_wh": [600, 400], "same_size": true}]}, {"dataset": "data1_huawei", "log_mentions_best": true, "log_mentions_short_ft": false, "samples": [{"png": "/root/data/experiments/TTSR-lowlight-block-amend/csfi_lfca_mgain_topk_v2_data1_huawei_partial_20261127/official_test/images_official_test/2037.png", "format": "PNG", "png_wh": [960, 720], "low": "/root/data/experiments/TTSR-lowlight-block-amend/views/data1_huawei/Test/Low/2037.jpg", "low_wh": [960, 720], "same_size": true}, {"png": "/root/data/experiments/TTSR-lowlight-block-amend/csfi_lfca_mgain_topk_v2_data1_huawei_partial_20261127/official_test/images_official_test/2038.png", "format": "PNG", "png_wh": [960, 720], "low": "/root/data/experiments/TTSR-lowlight-block-amend/views/data1_huawei/Test/Low/2038.jpg", "low_wh": [960, 720], "same_size": true}, {"png": "/root/data/experiments/TTSR-lowlight-block-amend/csfi_lfca_mgain_topk_v2_data1_huawei_partial_20261127/official_test/images_official_test/2039.png", "format": "PNG", "png_wh": [960, 720], "low": "/root/data/experiments/TTSR-lowligh`

### 参考

模型真正读到的参考来自 `BlockAmendEvalSet`：`imageio.imread` → RGB uint8 → 若尺寸和 Low 不同则 `cv2.INTER_LINEAR` 缩到 Low → `/127.5-1`。
诊断里的 RefCorrection 是 `get_effective_reference` 的整图结果，也就是 `RefCorrectionHead` 的输出。
匹配时每个 tile 还会对自己的参考 crop 再跑一次 RefCorrection。3×3 局部卷积在 tile 边界和整图校正的 crop 可以差 1 个像素，内部区域的最大差记在每张图的 `rc_interior_max_abs`。
选中的样本里，参考文件和送入模型的尺寸一致，数据集没有做 resize。

### Top-k

K4 使用 checkpoint 里的 `match_topk`（这三份包都是 4）和 `match_temperature=0.1`，模式 `topk_soft`。
K1 只把 `SearchTransfer.match_topk` 临时设为 1，仍然走 `k_eff==1` 的 `torch.max` 路径。温度、参考、tile、stem 都不变。
前提是 base、RefCorrection、Query、Key、S 在容差 1.0e-05 内一致。20 张全部通过，可以称为只改了 k。
K4/K1 边缘幅度比的中位数是 0.993（最小 0.953，最大 1.026）。按预先的 0.90 门槛，16 个有效边缘 ROI 里 0 个算「K4 更软」。宽度上只有 `00141` 的 K4 比 K1 宽出 1 像素以上（33 对 18，GT 为 20），一张不够把结论翻成支持。
Value patch 内部的梯度抵消是另一件事。主导 tile 上固定 Query 的归一化差 `(E_sep-E_mix)/E_sep`，lv1 / lv2 / lv3 的中位数大约是 0.62 / 0.57 / 0.49。特征混合里确实有相互抵消。它没有变成最终 RGB 边缘的变软：K4 和 K1 的边缘幅度、以及多数剖面宽度，都贴在一起。所以「混合抵消了特征梯度」成立，「因此输出边缘被 Top-k 抹宽」在这 16 个 ROI 上不成立。
K1 更锐但误差更大，不算恢复变好。这里多数 ROI 连「更锐」都没有达到门槛。这是固定权重把 k 临时改成 1，不是重新训练的 top-1。
逐尺度数字在 `feature_mix_cancellation.csv`，没有跨尺度比能量。
高熵不等于糊，低熵也不等于配准正确。

### base 与残差

在 `use_global_illum=False` 且 `use_ref_illum=False` 时核对 `Y = B + R_stitched`。
`R` 映射到 [0,1] 用的是 `R/2`，不是 `(R+1)/2`。
gain-off 先在 raw 域做 `Y+X-B`，再按正式协议 clip。直接 `enable_lightup=False` 只在 Real 前 3 张、Huawei/Nikon 各前 1 张上重跑了 stem。
这条路径仍会执行增益模块，然后把 base 设成 Low；它不是「模块没运行」，也不是从头训练的无增益模型。
在 16 个有效边缘 ROI 里，有 13 个是残差让梯度误差更接近 GT。预先规则把「变软且误差变大」才算压制正确细节，这一项没有过线。
负的高频交叉项只说明残差抵消了 base 的一部分高频。误差下降时，这更像在去掉 base 里不对的纹理，而不是把对的边缘抹掉。

### tile

没有改 tile 或 overlap。分歧 `V_tile` 是各 tile 预测和融合结果的差，不是 GT 误差。
梯度是在融合后的图上重新算的，没有把 `grad(blend)` 写成权重乘 `grad(tile)`。
只统计重叠比例≥0.5 的边缘 ROI。融合结果的边缘幅度比「完整盖住该 ROI 的各 tile」最小值还低 10% 以上、并且 tile 预测分歧不是数值噪声的，有 0/12。tile 预测不同本身不是融合错误。

### 监督和参考内容

可靠峰 3 个，其中位移≥2px 的有 0 个，没有到 70%。
Low 里的噪声没有被当成被抹掉的真实纹理。参考上多出来的锐利纹理也没有被当成 GT。
自动 10%–90% 边宽只出现在通过单边缘检查的 ROI 上，其余是 N/A。

### v1 历史对照

v1 用各自内部验证 best，不用 Test 高点，也不把 v1 权重载入 v2。 每个数据集只跑了哈希序的前 2 张。 lolv2_real/00223 epoch 100 PSNR 20.874 边缘幅度/GT=n/a。 lolv2_real/00265 epoch 100 PSNR 23.120 边缘幅度/GT=0.822。 data1_huawei/00743 epoch 92 PSNR 19.714 边缘幅度/GT=0.414。 data1_huawei/01933 epoch 92 PSNR 15.418 边缘幅度/GT=0.166。 data1_nikon/1802 epoch 79 PSNR 12.071 边缘幅度/GT=0.117。 data1_nikon/1019 epoch 79 PSNR 22.735 边缘幅度/GT=0.363。 增益头、匹配方式和训练权重都不同，不能把 v1/v2 的差别单独归因于 Top-k。

## 解释边界

- K1 更锐但 GT 误差更大，不是恢复质量提高。
- K1 是固定权重干预，不是重新训练的 top-1 消融。
- gain-off 变差，不证明增益分支重新训练后不可替代。
- 残差抵消高频，可能是在去噪，要看对 GT 的误差。
- tile 预测不同，不等于融合写错。
- 这次不能证明 L1 或 MS-SSIM 导致了平滑。损失没有被打开或替换。
- 没有强行指定唯一根因。

## 最小下一步

这次没有把平滑收成一个机制。已基本排除的是：正式 PNG 导出函数里的缩放、以及在前提通过时把 K4/K1 的差别说成 stem 或 S 变了。还缺的是用户那张样图的确定来源；在没有指定文件之前，不要用这批内部验证图代替它。不要接着训练，也不要扫温度或 k。

前向次数：52（上限 60）。命令：`python3 diagnostics/run_oversmooth_audit.py --out /root/projects/TTSR-lowlight-v1-data1SOTA/diagnostics/oversmoothing_audit_20261202`

