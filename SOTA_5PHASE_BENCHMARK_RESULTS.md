# Bảng Tổng Hợp Kết Quả Benchmark 7 Mô Hình SOTA 5 Pha (`nnUNetv2`, Ngày `05/12/2026`)

> **Trạng thái:** **HOÀN TẤT `7 / 7` MÔ HÌNH SOTA CHUẨN HÓA** (cộng 1 mốc sàn `Vanilla 3D U-Net` không Deep Supervision).  
> **Bộ dữ liệu:** `Dataset501_BreastDCE_ISPY2` (I-SPY2 Breast DCE-MRI, **5 pha**: `[Pre, Early, Late, SubEarly, SubLate]`), cố định `splits_final.json` **Fold 0 (`785 train / 197 validation`)**.  
> **Quy chuẩn thực nghiệm đồng nhất:** Chuẩn `nnU-Net v2` (I-SPY2 5 pha, spacing `[1.0, 1.0, 1.0] mm`, Z-score theo từng kênh, **200 epochs × 250 iterations**, `33%` foreground oversampling, **Full 8 phép Online Data Augmentation**, hàm mất mát `DC_and_CE_loss`, suy luận `perform_actual_validation()` 3D Gaussian sliding window 50% overlap + 8-flip Mirror TTA trên `checkpoint_final.pth`). Trong đó mô hình #2–#7 và Ref chạy thống nhất tại **`patch_size = [192, 192, 64]`, `batch_size = 2`**; riêng **#1 `ResEnc-UNet L` (04/11/2026)** chạy đúng preset gốc `nnUNetPlannerResEncL` tại **`[256, 256, 80]`, `batch_size = 3`** (file `scripts/nnUNetResEncUNetLPlans.json` chỉ được hạ về `192×192×64, bs=2` từ 24–25/11 cho đợt 3 pha trên RTX 4090).

---

## 1. Bảng Xếp Hạng Tổng Hợp (`197 / 197` Ca Validation Fold 0)

*(Lưu ý đo tham số: Số tham số là tổng số **trainable parameters thực tế** của `in_channels = 5, num_classes = 2`, đã loại bỏ các tensor tham chiếu lặp nội bộ như `decoder.encoder.*` / `all_modules.*` trong `dynamic-network-architectures`.)*

| Hạng | Tên mô hình | Trường phái | Năm | Tham số | Mean Dice ± SD | 95% Bootstrap CI | Median Dice (IQR) | Median HD95 | Median ASSD | Mean IoU | Recall / Prec | Ca `<0.01` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **ResEnc-UNet L** *(`256×256×80, bs=3`)* | Residual CNN | 2024 | `141.07M` | **`0.7793 ± 0.1644`** | `[0.7557, 0.8013]` | `0.8207` (`0.7479–0.8780`) | **`4.36 mm`** | **`0.93 mm`** | **`0.6617`** | `0.7896` / **`0.8142`** | `1` |
| **#2** | **MedNeXt-L k3** | ConvNeXt 3D | 2023 | `61.78M` | `0.7781 ± 0.1569` | `[0.7551, 0.7995]` | **`0.8245`** (`0.7331–0.8760`) | `4.58 mm` | `1.05 mm` | `0.6588` | **`0.8185`** / `0.7797` | **`0`** |
| **#3** | **SwinUNETR V2** | Hybrid Swin ViT | 2023 | `72.77M`* | `0.7647 ± 0.1596` | `[0.7416, 0.7864]` | `0.8112` (`0.7263–0.8638`) | `5.83 mm` | `1.29 mm` | `0.6413` | `0.8063` / `0.7705` | **`0`** |
| **#4** | **SegMamba** (`ToM v3`) | Hybrid Mamba | 2024 | `67.43M` | `0.7526 ± 0.1694` | `[0.7289, 0.7754]` | `0.7967` (`0.7016–0.8647`) | `8.38 mm` | `1.60 mm` | `0.6281` | `0.7994` / `0.7562` | **`0`** |
| **#5** | **U-Mamba Bot 3D** | Hybrid Mamba | 2024 | `42.12M` | `0.7451 ± 0.1776` | `[0.7194, 0.7690]` | `0.7988` (`0.6751–0.8597`) | `6.71 mm` | `1.50 mm` | `0.6202` | `0.7906` / `0.7518` | `1` |
| **#6** | **Standard 3D nnU-Net** | Plain CNN | 2021 | `30.79M` | `0.7432 ± 0.1709` | `[0.7190, 0.7664]` | `0.7940` (`0.7029–0.8501`) | `7.28 mm` | `1.50 mm` | `0.6158` | `0.7797` / `0.7582` | **`0`** |
| **#7** | **PrimusV2-S** | Pure ViT | 2024 / 2026 | `25.79M` | `0.7281 ± 0.1519` | `[0.7071, 0.7489]` | `0.7665` (`0.6939–0.8203`) | `6.00 mm` | `1.53 mm` | `0.5913` | `0.7642` / `0.7390` | `1` |
| *(Ref)* | *Vanilla 3D U-Net (không DS)* | *Plain CNN* | *2016* | *`30.79M`* | *`0.7129 ± 0.1862`* | — | *`0.7668`* | *`9.43 mm`* | *`1.99 mm`* | *`0.5818`* | *`0.8041` / `0.6940`* | *`0`* |

*\*`SwinUNETR V2` có `72.77M` tham số thực tế (`72,768,980` floats); nếu cộng cả bảng hằng `relative_position_index` (`int64` buffer trong state dict) là `73.71M`.*

---

## 2. Hồ Sơ Chi Tiết Từng Mô Hình (Summary, Kiến Trúc & Cấu Hình)

### #1. ResEnc-UNet L (`ResidualEncoderUNet`)
- **Công trình gốc & Năm:** Isensee et al., *"nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation"*, **MICCAI 2024** (`MIC-DKFZ/nnUNet`).
- **Số lượng tham số:** **`141.07M`** (`141,073,868`).
- **Tóm tắt kiến trúc & cấu hình:**
  - Bộ mã hóa Residual sâu **7 tầng** (`features_per_stage = [32, 64, 128, 256, 320, 320, 320]`, số residual block mỗi tầng `n_blocks_per_stage = [1, 3, 4, 6, 6, 6, 6]`), kết hợp bộ giải mã bất đối xứng nhẹ (`n_conv_per_stage_decoder = [1, 1, 1, 1, 1, 1]`), `InstanceNorm3d` + `LeakyReLU`.
  - Huấn luyện trên GCP bằng preset gốc `nnUNetPlannerResEncL` (`patch_size = [256, 256, 80]`, `batch_size = 3`, xác minh từ `init_args` trong [resenc_l_fold0_checkpoint_best.pth](file:///d:/breastcancer_segmentation/checkpoints/resenc_l_fold0_checkpoint_best.pth)), `SGD(lr=1e-2, momentum=0.99, nesterov=True, wd=3e-5)` + `PolyLR`, Deep Supervision bật. *(Lưu ý: File [nnUNetResEncUNetLPlans.json](file:///d:/breastcancer_segmentation/scripts/nnUNetResEncUNetLPlans.json) trong repo được cập nhật ngày 24–25/11 xuống `192×192×64, bs=2` để tránh OOM khi chạy bản 3 pha trên RTX 4090 tắt cuDNN.)*
- **Kết quả (`04/11/2026`, `checkpoint_final.pth`):** Mean Dice **`0.7793 ± 0.1644`**, Median Dice **`0.8207`**, HD95 **`4.36 mm`**, ASSD **`0.93 mm`**, IoU **`0.6617`**, Recall/Precision **`0.7896 / 0.8142`** ([3D_UNET_BEST_PRACTICES.md](file:///d:/breastcancer_segmentation/3D_UNET_BEST_PRACTICES.md#L201-L207), [resenc_l_fold0_summary.json](file:///d:/breastcancer_segmentation/checkpoints/resenc_l_fold0_summary.json)).
- **Nhận xét:** Đứng **#1** về Mean Dice (`0.7793`), IoU (`0.6617`), Precision (`0.8142`), HD95 (`4.36 mm`) và ASSD (`0.93 mm` — mô hình duy nhất có ASSD dưới `1 mm`).

---

### #2. MedNeXt-L k3
- **Công trình gốc & Năm:** Roy et al., *"MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation"*, **MICCAI 2023** (`MIC-DKFZ/MedNeXt`).
- **Số lượng tham số:** **`61.78M`** (`61,781,323`).
- **Tóm tắt kiến trúc & cấu hình:**
  - Khối ConvNeXt 3D với nút thắt đảo ngược (*Inverted Bottleneck*: $1{\times}1{\times}1 \to 3{\times}3{\times}3\text{ Depthwise} \to \text{GELU} \to 1{\times}1{\times}1$), hệ số mở rộng bất đối xứng theo độ sâu `exp_r = [3, 4, 8, 8, 8, 8, 8, 4, 3]`, `block_counts = [3, 4, 8, 8, 8, 8, 8, 4, 3]`, residual connections ở cả khối nâng/hạ mẫu (`do_res=True, do_res_up_down=True`), `GroupNorm`, `checkpoint_style='outside_block'`.
  - Huấn luyện chuẩn tác giả trong `nnUNetv2` ([add_trainer_mednext_v2_200epochs.py](file:///d:/breastcancer_segmentation/scripts/add_trainer_mednext_v2_200epochs.py)): `AdamW(lr=1e-3, wd=3e-5, eps=1e-4)` + `PolyLR`, Deep Supervision **5 thang đo** (`[1.0 .. 0.0625]`), chạy trên GCP L4 (`VM2`, median `943.6 s/epoch`, Best EMA pseudo Dice **`0.8147`**).
- **Kết quả (`04/12/2026`, `checkpoint_final.pth`):** Mean Dice **`0.7781 ± 0.1569`**, Median Dice **`0.8245`**, HD95 **`4.58 mm`**, ASSD **`1.05 mm`**, IoU **`0.6588`**, Recall/Precision **`0.8185 / 0.7797`**, **`0`** ca `<0.01` ([paper_metrics_summary.txt](file:///d:/breastcancer_segmentation/results/vm2_mednext_nnunet/paper_metrics_summary.txt)).
- **Nhận xét:** Bám sát #1 (`0.7781` vs `0.7793`, chênh lệch **không có ý nghĩa thống kê** với $p = 0.649$), đồng thời dẫn đầu toàn bảng về **Median Dice (`0.8245`)** và **Recall (`0.8185`)**, ít hơn `ResEnc-UNet L` tới `2.3×` số tham số (`61.78M` vs `141.07M`), nhưng thời gian train chậm nhất (`~944 s/epoch`).

---

### #3. SwinUNETR V2
- **Công trình gốc & Năm:** He et al., *"SwinUNETR-V2: Stronger Swin Transformers with Stagewise Convolutions for 3D Medical Image Segmentation"*, **MICCAI 2023** (`Project-MONAI`, nâng cấp từ `Swin UNETR` CVPR 2022).
- **Số lượng tham số:** **`72.77M`** (`72,768,980` float params).
- **Tóm tắt kiến trúc & cấu hình:**
  - Backbone Swin Transformer 3D phân cấp kết hợp **khối tích chập residual ở từng stage** (`use_v2=True`), tầng hạ mẫu cải tiến `downsample="mergingv2"`, `feature_size=48`, `use_checkpoint=True`, kết hợp skip connection U-Net về bộ giải mã CNN.
  - Huấn luyện chuẩn *nnU-Net Revisited* & *Primus Appendix A.2 #5* ([add_trainer_swinunetr_v2_200epochs.py](file:///d:/breastcancer_segmentation/scripts/add_trainer_swinunetr_v2_200epochs.py)): `AdamW(lr=5e-4, wd=3e-5, eps=1e-4)` + `PolyLR`, `grad_clip=12`, Deep Supervision tắt, chạy trên `node1` RTX 4090 (median `298.8 s/epoch`, Best EMA pseudo Dice **`0.8091`**).
- **Kết quả (`05/12/2026`, `checkpoint_final.pth`):** Mean Dice **`0.7647 ± 0.1596`**, Median Dice **`0.8112`**, HD95 **`5.83 mm`**, ASSD **`1.29 mm`**, IoU **`0.6413`**, Recall/Precision **`0.8063 / 0.7705`**, **`0`** ca `<0.01` ([paper_metrics_summary.txt](file:///d:/breastcancer_segmentation/results/node1_swin_nnunet/paper_metrics_summary.txt)).
- **Nhận xét:** Kiến trúc lai Transformer–CNN mạnh nhất trong bảng, xếp **#3 toàn bảng** và vượt có ý nghĩa thống kê cả `SegMamba`, `U-Mamba Bot 3D`, `Standard 3D nnU-Net` lẫn `PrimusV2-S`.

---

### #4. SegMamba (`ToM v3`)
- **Công trình gốc & Năm:** Xing et al., *"SegMamba: Long-range Sequential Modeling Mamba for 3D Medical Image Segmentation"*, **MICCAI 2024** (`ge-xing/SegMamba`, `arXiv:2401.13560v4`).
- **Số lượng tham số:** **`67.43M`** (`67,433,906`).
- **Tóm tắt kiến trúc & cấu hình:**
  - Bộ mã hóa lai CNN–SSM gồm mô-đun **Gated Spatial Convolution (`GSC`)** trích xuất đặc trưng không gian cục bộ trước khi đưa vào **Tri-Orientated Mamba (`ToM`, `bimamba_type="v3"`)** quét tuần tự đủ 3 chiều (*Forward*, *Backward*, *Inter-slice* với `num_slices_list=[64, 32, 16, 8]`) + `MlpChannel`, 4 tầng `[48, 96, 192, 384]` (`depths=[2, 2, 2, 2]`), bottleneck `768`, giải mã bằng `UnetrBasicBlock` & `UnetrUpBlock`.
  - Huấn luyện chuẩn paper gốc ([add_trainer_segmamba_200epochs.py](file:///d:/breastcancer_segmentation/scripts/add_trainer_segmamba_200epochs.py)): `SGD(lr=1e-2, momentum=0.99, nesterov=True, wd=3e-5)` + `PolyLR`, Deep Supervision tắt, chạy trên `node1` RTX 4090 (median `468.5 s/epoch`, Best EMA pseudo Dice **`0.8014`**).
- **Kết quả (`04/12/2026`, `checkpoint_final.pth`):** Mean Dice **`0.7526 ± 0.1694`**, Median Dice **`0.7967`**, HD95 **`8.38 mm`**, ASSD **`1.60 mm`**, IoU **`0.6281`**, Recall/Precision **`0.7994 / 0.7562`**, **`0`** ca `<0.01` ([paper_metrics_summary.txt](file:///d:/breastcancer_segmentation/results/node1_segmamba_nnunet/paper_metrics_summary.txt)).
- **Nhận xét:** Vượt `Standard 3D nnU-Net` về Mean Dice (`+0.0094`, $p = 3.0\times 10^{-4}$), đồng thời là mô hình Mamba tốt nhất về Dice, dù biên bề mặt (HD95 `8.38 mm`, ASSD `1.60 mm`) chưa sắc nét bằng nhóm CNN/Swin.

---

### #5. U-Mamba Bot 3D
- **Công trình gốc & Năm:** Ma, Wang et al., *"U-Mamba: Enhancing Long-range Dependency for Biomedical Image Segmentation"*, **2024** (`bowang-lab/U-Mamba`, `arXiv:2401.04722`).
- **Số lượng tham số:** **`42.12M`** (`42,123,978`: ~`41.45M` Res-CNN + ~`0.68M` Mamba bottleneck).
- **Tóm tắt kiến trúc & cấu hình:**
  - Kế thừa khung `UNetResEncoder` 6 tầng (`[32, 64, 128, 256, 320, 320]`) và `UNetResDecoder` của `nnU-Net`, chèn đúng 1 tầng **`MambaLayer`** (`mamba_ssm.Mamba`, `d_state=16, d_conv=4, expand=2`, ép FP32 qua `@autocast(enabled=False)`) ngay tại bottleneck độ phân giải thấp nhất để học phụ thuộc tầm xa.
  - Huấn luyện chuẩn tác giả ([add_trainer_umamba_200epochs.py](file:///d:/breastcancer_segmentation/scripts/add_trainer_umamba_200epochs.py)): `SGD(lr=1e-2, momentum=0.99, nesterov=True, wd=3e-5)` + `PolyLR`, Deep Supervision bật, chạy trên `node1` RTX 4090 (median `342.6 s/epoch`, Best EMA pseudo Dice **`0.7866`**).
- **Kết quả (`03/12/2026`, `checkpoint_final.pth`):** Mean Dice **`0.7451 ± 0.1776`**, Median Dice **`0.7988`**, HD95 **`6.71 mm`**, ASSD **`1.50 mm`**, IoU **`0.6202`**, Recall/Precision **`0.7906 / 0.7518`**, `1` ca `<0.01` ([paper_metrics_summary.txt](file:///d:/breastcancer_segmentation/results/node1_umamba_nnunet/paper_metrics_summary.txt)).
- **Nhận xét:** Nhỉnh hơn nhẹ so với `Standard 3D nnU-Net` (`+0.0019` Mean Dice, HD95 cải thiện từ `7.28 mm` xuống `6.71 mm`, $p = 9.87\times 10^{-4}$), khớp sát kết quả ghi nhận trong *nnU-Net Revisited*.

---

### #6. Standard 3D nnU-Net (`PlainConvUNet`)
- **Công trình gốc & Năm:** Isensee et al., *"nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation"*, **Nature Methods 2021** (`MIC-DKFZ/nnUNet`).
- **Số lượng tham số:** **`30.79M`** (`30,789,450`).
- **Tóm tắt kiến trúc & cấu hình:**
  - Mạng `PlainConvUNet` chuẩn 6 tầng (`features_per_stage = [32, 64, 128, 256, 320, 320]`, mỗi stage 2 tích chập `3×3×3` + `InstanceNorm3d` + `LeakyReLU`), tự động cấu hình bởi `ExperimentPlanner`.
  - Huấn luyện mặc định `nnUNetTrainer_200epochs` (`SGD lr=1e-2`, `PolyLR`, Deep Supervision bật).
- **Kết quả (`04/11/2026`, `checkpoint_final.pth`):** Mean Dice **`0.7432 ± 0.1709`**, Median Dice **`0.7940`**, HD95 **`7.28 mm`**, ASSD **`1.50 mm`**, IoU **`0.6158`**, Recall/Precision **`0.7797 / 0.7582`**, **`0`** ca `<0.01` ([standard_nnunet_fold0_evaluation_summary.txt](file:///d:/breastcancer_segmentation/checkpoints/standard_nnunet_fold0_evaluation_summary.txt)).
- **Nhận xét:** Mốc đối chứng tiêu chuẩn cực kỳ gọn nhẹ (`30.79M`) và ổn định (`0` ca sụp `<0.01`); bật Deep Supervision giúp cải thiện mạnh so với `Vanilla 3D U-Net` (`0.7432` vs `0.7129`, HD95 giảm từ `9.43 mm` xuống `7.28 mm`).

---

### #7. PrimusV2-S
- **Công trình gốc & Năm:** Wald et al., *"Primus: Enforcing Attention Usage for 3D Medical Image Segmentation"*, **arXiv 2024 / TMLR 2026** (`MIC-DKFZ/nnUNet`, `nnUNet_PrimusV2S_Trainer`).
- **Số lượng tham số:** **`25.79M`** (`25,785,118`).
- **Tóm tắt kiến trúc & cấu hình:**
  - Kiến trúc **Pure Vision Transformer 3D** giữ toàn vẹn độ phân giải thấp của patch `192×192×64` qua bộ mã hóa **EVA ViT với 3D Axial RoPE**, tokenizer residual (`patch_embed_size=(8,8,8)`), `SwiGLU MLP`, `LayerScale` và giải mã thẳng không dùng skip connection dày đặc kiểu U-Net.
  - Kế thừa trực tiếp `nnUNet_PrimusV2S_Trainer` ([add_trainer_primus_200epochs.py](file:///d:/breastcancer_segmentation/scripts/add_trainer_primus_200epochs.py)): `AdamW(lr=3e-4, wd=5e-2, betas=(0.9, 0.98))`, **10 epochs linear warmup** + `PolyLRScheduler_offset`, `grad_clip=1`, Deep Supervision tắt, chạy trên `node1` RTX 4090 (median `131.0 s/epoch` — nhanh nhất bảng, Best EMA pseudo Dice **`0.7669`**).
- **Kết quả (`02/12/2026`, `checkpoint_final.pth`):** Mean Dice **`0.7281 ± 0.1519`**, Median Dice **`0.7665`**, HD95 **`6.00 mm`**, ASSD **`1.53 mm`**, IoU **`0.5913`**, Recall/Precision **`0.7642 / 0.7390`**, `1` ca `<0.01` ([paper_metrics_summary.txt](file:///d:/breastcancer_segmentation/results/node1_primus_nnunet/paper_metrics_summary.txt)).
- **Nhận xét:** Nhẹ nhất (`25.79M`) và nhanh nhất (`131 s/epoch`), HD95 khá tốt (`6.00 mm`, tốt hơn `SegMamba`, `U-Mamba` và `Standard nnU-Net`), nhưng trong ngân sách **200 epochs** trên `785` ca, Pure ViT thiếu inductive bias tích chập cục bộ nên chưa theo kịp nhóm CNN/Hybrid (theo bài báo gốc, Primus phát huy tối đa ở lịch `1000 epochs`).

---

### *(Tham chiếu sàn)* Vanilla 3D U-Net (Không Deep Supervision)
- **Công trình gốc & Năm:** Çiçek et al., *"3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation"*, **MICCAI 2016** (cài đặt bằng `PlainConvUNet` tắt Deep Supervision trong `nnUNetv2`).
- **Số lượng tham số:** **`30.79M`** (`30,789,450`).
- **Kết quả (`04/11/2026`, `checkpoint_final.pth`):** Mean Dice **`0.7129 ± 0.1862`**, Median Dice **`0.7668`**, HD95 **`9.43 mm`**, ASSD **`1.99 mm`**, IoU **`0.5818`**, Recall/Precision **`0.8041 / 0.6940`** ([3D_UNET_BEST_PRACTICES.md](file:///d:/breastcancer_segmentation/3D_UNET_BEST_PRACTICES.md#L201-L212)).

---

## 3. Kiểm Định Thống Kê Cặp (Paired Wilcoxon Signed-Rank Test, `n = 197` Ca)

| Mô hình | p-value so với #1 (`ResEnc-UNet L`) | p-value so với #6 (`Standard 3D nnU-Net`) | Kết luận thống kê ($\alpha = 0.05$) |
| :--- | :---: | :---: | :--- |
| **ResEnc-UNet L** (`0.7793`) | — | $8.59 \times 10^{-17}$ | Vượt chuẩn nnU-Net rất mạnh ($p < 0.001$) |
| **MedNeXt-L k3** (`0.7781`) | **`0.649`** *(NS)* | $2.04 \times 10^{-17}$ | Ngang ngửa #1 ($p > 0.05$), vượt xa chuẩn nnU-Net |
| **SwinUNETR V2** (`0.7647`) | $8.99 \times 10^{-4}$ | $1.33 \times 10^{-9}$ | Thua nhóm đỉnh nhưng vượt chuẩn nnU-Net ($p < 0.001$) |
| **SegMamba** (`0.7526`) | $9.86 \times 10^{-7}$ | $3.00 \times 10^{-4}$ | Vượt chuẩn nnU-Net ($p < 0.001$) |
| **U-Mamba Bot 3D** (`0.7451`) | $6.74 \times 10^{-14}$ | $9.87 \times 10^{-4}$ | Nhỉnh hơn chuẩn nnU-Net có ý nghĩa thống kê ($p < 0.001$) |
| **Standard 3D nnU-Net** (`0.7432`) | $8.59 \times 10^{-17}$ | — | Mốc đối chứng chuẩn |
| **PrimusV2-S** (`0.7281`) | $9.42 \times 10^{-23}$ | $1.34 \times 10^{-12}$ | Thấp hơn chuẩn nnU-Net ở ngân sách 200 epochs |

---

## 4. Kết Luận Khoa Học Cốt Lõi (Khớp Với *nnU-Net Revisited* & *Krikun et al. 2026*)

1. **Nhóm kiến trúc CNN/ConvNeXt hiện đại dẫn đầu rõ rệt:** `ResEnc-UNet L` (`0.7793`) và `MedNeXt-L k3` (`0.7781`) tạo ra phân tầng dẫn đầu cách biệt (`+0.013` đến `+0.051` Mean Dice so với các kiến trúc còn lại), đạt ngưỡng tiệm cận và nhỉnh hơn mốc tham chiếu `0.760` trong *Krikun et al. (2026) Table 2*.
2. **Kiến trúc Hybrid Transformer (`SwinUNETR V2 = 0.7647`) vượt trội Mamba & Plain CNN:** Nhờ giữ skip connection CNN đa tỉ lệ kèm self-attention cửa sổ dịch chuyển 3D, `SwinUNETR V2` đứng vững ở vị trí **#3**, xếp trên `SegMamba` (`0.7526`), `U-Mamba Bot 3D` (`0.7451`) và `Standard 3D nnU-Net` (`0.7432`).
3. **Kiến trúc Mamba lai (`SegMamba`, `U-Mamba Bot`) cải thiện nhẹ so với `Standard 3D nnU-Net`**, nhưng chưa thu hẹp được khoảng cách với nhóm Residual CNN / ConvNeXt về độ sắc nét biên (`HD95 6.71–8.38 mm` so với `4.36–4.58 mm`).
4. **Đánh đổi Tham số – Tốc độ – Độ chính xác:** `ResEnc-UNet L` (`141.07M`) mạnh nhất tổng thể; `MedNeXt-L k3` (`61.78M`) đạt Median Dice cao nhất với ít tham số hơn 2.3 lần nhưng thời gian train chậm nhất; `SwinUNETR V2` (`72.77M`, `~299 s/epoch`) là điểm cân bằng tốt nhất ở nhánh Transformer lai.
