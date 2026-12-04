# Quy Trình Chuẩn Benchmark 3D Segmentation Theo Khung `nnU-Net v2`

Tài liệu này mô tả đầy đủ quy trình 6 bước chuẩn hóa theo mã nguồn chính thức [`MIC-DKFZ/nnUNet`](https://github.com/MIC-DKFZ/nnUNet) (`nnUNetTrainer.py`, `nnUNetTrainer_warmup.py`, `primus_trainers.py`, `run_training.py`) và hai bài báo nền tảng **nnU-Net Revisited (MICCAI 2024)** & **Primus (TMLR 2026)**, áp dụng cho bộ dữ liệu `Dataset501_BreastDCE_ISPY2` (I-SPY2 Breast DCE-MRI, 5 pha).

> **Nguyên tắc vàng:** Để so sánh công bằng giữa các kiến trúc (CNN, Residual CNN, Mamba, Transformer), toàn bộ mô hình phải dùng chung **Dữ liệu đã preprocess, Split, Data Loader, Full Online Data Augmentation, Loss và Engine Validation**. Chỉ thay đổi **Kiến trúc mạng** (và bộ Optimizer/LR Schedule riêng nếu kiến trúc đó bắt buộc theo paper gốc, như `AdamW + Warmup` cho Transformer `Primus`).

---

## 1. Sơ đồ tổng thể 6 bước

```mermaid
flowchart TD
    S1["Bước 1: Dataset Conversion (nnUNet_raw)<br/>5 pha DCE-MRI (0000..0004) + Nhãn 0/1"] --> S2["Bước 2: Fingerprinting & Preprocessing (CHẠY 1 LẦN)<br/>Sinh nnUNetPlans.json / nnUNetResEncUNetLPlans.json<br/>Tái sử dụng chung data_identifier: nnUNetPlans_3d_fullres (.b2nd)"]
    S2 --> S3["Bước 3: Cố định 5-Fold Split (CHẠY 1 LẦN)<br/>splits_final.json: Fold 0 = 785 train / 197 val"]
    S3 --> S4["Bước 4: Training (nnUNetv2_train)<br/>GIỐNG HỆT: 200 epochs x 250 steps, 33% fg, Full 8 phép Online DA, DC+CE<br/>THAY THẾ: Trainer (-tr) & Plans (-p) theo từng kiến trúc"]
    S4 --> S5["Bước 5: Validation (perform_actual_validation)<br/>GIỐNG HỆT: checkpoint_final.pth, 3D sliding-window + Gaussian + mirror TTA"]
    S5 --> S6["Bước 6: Paper Metrics & Thống kê<br/>Mean Dice, Median Dice, HD95, ASSD + Wilcoxon + 95% Bootstrap CI"]
```

---

## 2. Chi tiết từng bước: Cái gì GIỐNG HỆT vs Cái gì THAY THẾ

### Bước 1: Chuẩn hóa dữ liệu thô (`nnUNet_raw`) — **GIỐNG HỆT 100%**
- Thư mục: `nnUNet_raw/Dataset501_BreastDCE_ISPY2/`
- Mỗi ca bệnh gồm 5 file đầu vào (`_0000.nii.gz` đến `_0004.nii.gz`, tương ứng 5 pha DCE-MRI) và 1 file nhãn nhị phân (`0`: nền, `1`: khối u).
- Thông tin mô tả nằm trong `dataset.json`.

---

### Bước 2: Fingerprinting, Planning & Preprocessing — **GIỐNG HỆT BỘ `.b2nd` (CHẠY 1 LẦN)**
- Lệnh gốc: `nnUNetv2_plan_and_preprocess -d 501 -c 3d_fullres` (hoặc `-pl nnUNetPlannerResEncL` để sinh thêm plans cho `ResEnc-L`).
- `nnU-Net` tự trích xuất *Data Fingerprint* (median shape, phân bố spacing, phân bố cường độ) và tạo file kế hoạch trong `nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2/`:

| Thông số Plans | `nnUNetPlans.json` (Default) | `nnUNetResEncUNetLPlans.json` (ResEnc-L) |
| :--- | :--- | :--- |
| `data_identifier` | **`nnUNetPlans_3d_fullres`** | **`nnUNetPlans_3d_fullres`** *(tái sử dụng chung 100%)* |
| `spacing` | `[1.0, 1.0, 1.0]` | `[1.0, 1.0, 1.0]` |
| `normalization_schemes` | `ZScoreNormalization` (cả 5 kênh) | `ZScoreNormalization` (cả 5 kênh) |
| `resampling_fn_data / seg` | `resample_data_or_seg_to_shape` | `resample_data_or_seg_to_shape` |
| `patch_size` | `[192, 192, 64]` | `[192, 192, 64]` |
| `batch_size` | `2` | `2` |

> **Lưu ý quan trọng:** Vì cả 2 file plans đều trỏ về cùng `data_identifier = "nnUNetPlans_3d_fullres"`, toàn bộ ~64GB file `.b2nd` đã tiền xử lý **chỉ cần tạo 1 lần duy nhất** và dùng lại cho tất cả mọi mô hình. Khi cần thêm plans mới (`nnUNetPlans.json`), chỉ chạy `nnUNetv2_plan_experiment` (~15 giây), **không bao giờ preprocess lại dữ liệu**.

---

### Bước 3: Cố định tập Train / Validation (`splits_final.json`) — **GIỐNG HỆT 100%**
- File: `nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2/splits_final.json`
- Fold 0 cố định: **785 ca train / 197 ca validation**.
- **Quy tắc bắt buộc:** Tuyệt đối không sinh lại `splits_final.json`; mọi script trước khi train đều phải sao lưu/kiểm tra file này để đảm bảo 100% mô hình chạy trên cùng tập dữ liệu.

---

### Bước 4: Huấn luyện (`nnUNetv2_train`) — **Phần dùng chung vs Phần thay thế**

#### A. Những thành phần GIỐNG HỆT 100% giữa mọi mô hình (`nnUNetTrainer`)
1. **DataLoader & Sampling (`get_dataloaders`, `nnUNetDataLoader`)**:
   - `250` iterations / epoch.
   - `oversample_foreground_percent = 0.33` (33.3% patch bắt buộc chứa vùng u).
   - Cắt vùng đệm tạm `initial_patch_size` lớn hơn `patch_size` trên CPU để khi xoay/scale 3D không bị mất góc đen, sau đó crop đúng kích thước `patch_size` đưa vào GPU.
2. **Full 8 phép Online Data Augmentation (`get_training_transforms` qua `NonDetMultiThreadedAugmenter`)**:
   - `SpatialTransform`: `p_rotation=0.2`, `p_scaling=0.2` (`(0.7, 1.4)`), `p_elastic_deform=0`.
   - `GaussianNoiseTransform`: `variance=(0, 0.1)`, `p=0.1`.
   - `GaussianBlurTransform`: `blur_sigma=(0.5, 1.0)`, `p=0.2`.
   - `MultiplicativeBrightnessTransform`: `(0.75, 1.25)`, `p=0.15`.
   - `ContrastTransform`: `(0.75, 1.25)`, `p=0.15`.
   - `SimulateLowResolutionTransform`: `scale=(0.5, 1.0)`, `p=0.25`.
   - `GammaTransform` (đảo dấu): `(0.7, 1.5)`, `p=0.1`.
   - `GammaTransform` (bình thường): `(0.7, 1.5)`, `p=0.3`.
   - `MirrorTransform` (3D flip theo `mirror_axes`).
3. **Hàm mất mát & Precision**: `DC_and_CE_loss` (Dice + Cross-Entropy) kết hợp AMP mixed precision.
4. **Ngân sách huấn luyện chuẩn hóa**: `num_epochs = 200` (chuẩn hóa từ 1000 epochs của nnU-Net gốc để so sánh công bằng).
5. **Cấu hình an toàn trên `node1` (PyTorch 2.6 + RTX 4090)**:
   - `export nnUNet_compile=False`, `export OMP_NUM_THREADS=1`, `export nnUNet_n_proc_DA=4` (hoặc `8`).
   - `torch.backends.cudnn.enabled = False`, `benchmark = False`, `allow_tf32 = True`.
   - Nếu chạy `NonDetMultiThreadedAugmenter` gặp lỗi `pin_memory` (`CUDA error: invalid argument` ở thread nền trên `node1`), tắt `pin_memory=False` trong `get_dataloaders()` (không ảnh hưởng DA hay mô hình).

#### B. Những thành phần THAY THẾ theo từng kiến trúc (`-tr` và `-p`)

| Mô hình | Plans (`-p`) | Trainer (`-tr`) | Kiến trúc mạng | Optimizer & LR Schedule | Deep Supervision & Grad Clip |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Standard 3D nnU-Net** | `nnUNetPlans` (`192×192×64`, `bs=2`) | `nnUNetTrainer_200epochs` | `PlainConvUNet` | `SGD(lr=1e-2, mom=0.99, wd=3e-5, nesterov=True)` + `PolyLR` | DS: `True`, Clip: `12` |
| **ResEnc-UNet L** | `nnUNetResEncUNetLPlans` (`192×192×64`, `bs=2`) | `nnUNetTrainer_200epochs` | `ResidualEncoderUNet` | `SGD(lr=1e-2, mom=0.99, wd=3e-5, nesterov=True)` + `PolyLR` | DS: `True`, Clip: `12` |
| **U-Mamba Bot** | `nnUNetPlans` (`192×192×64`, `bs=2`) | `nnUNetTrainerUMambaBot_200epochs` *(nguyên bản `bowang-lab/U-Mamba`, bắt buộc CUDA `mamba_ssm`)* | `UMambaBot` (`UNetResEncoder` + `MambaLayer` + `UNetResDecoder`, `41.45M` CNN + `Mamba` bottleneck) | `SGD(lr=1e-2, mom=0.99, wd=3e-5, nesterov=True)` + `PolyLR` | DS: `True` (5 scales), Clip: `12` |
| **PrimusV2-S** | `nnUNetPlans` (`192×192×64`, `bs=2`) | `nnUNet_PrimusV2S_Trainer_200epochs` *(kế thừa `nnUNet_PrimusV2S_Trainer`)* | `PrimusV2S` (MRD + Transformer) | `AdamW(lr=3e-4, wd=5e-2, betas=(0.9, 0.98))` + `Lin_incr_LRScheduler` (`10` epochs = 5%) + `PolyLRScheduler_offset` | DS: `False`, Clip: `1` |
| **MedNeXt-L k3** | `nnUNetPlans` (`192×192×64`, `bs=2`) | `nnUNetTrainer_MedNeXt_L_k3_200epochs` *(nguyên bản `MIC-DKFZ/MedNeXt`)* | `MedNeXt-L` (`61.78M`, `exp_r=[3,4,8..8,4,3]`) | `AdamW(lr=1e-3, wd=3e-5, eps=1e-4)` + `PolyLRScheduler` | DS: `True` (5 scales), Clip: `12` |
| **SwinUNETR V2** | `nnUNetPlans` (`192×192×64`, `bs=2`) | `nnUNetTrainer_SwinUNETR_V2_200epochs` *(nguyên bản MONAI `use_v2=True`)* | `SwinUNETR` (`73.71M`, `mergingv2`, `feature_size=48`) | `AdamW(lr=5e-4, wd=3e-5, eps=1e-4)` + `PolyLRScheduler` *(theo nnU-Net Revisited & Primus A.2 #5)* | DS: `False`, Clip: `12` |
| **SegMamba** | `nnUNetPlans` (`192×192×64`, `bs=2`) | `nnUNetTrainer_SegMamba_200epochs` *(nguyên bản `ge-xing/SegMamba` + `TriOrientatedMamba v3`)* | `SegMamba` (`GSC + ToM v3 + UnetrUpBlock`) | `SGD(lr=1e-2, momentum=0.99, nesterov=True, wd=3e-5)` + `PolyLRScheduler` *(mặc định `nnUNetTrainer`, khớp `3_train.py` & Sec. 3.2)* | DS: `False`, Clip: `12` |

> **Ghi chú về `SegMamba` (`192×192×64`, `bs=2`):**
> Với `192×192×64`, số token ở cả 4 tầng (`294,912`, `36,864`, `4,608`, `576`) vẫn chia hết hoàn toàn cho `num_slices_list = [64, 32, 16, 8]` trong `MambaEncoder` (nhưng chiều thứ nhất sau `stem` là `96` thay vì `64` nên nhánh *Inter-slice* chia 1.5 lát cắt mỗi nhóm thay vì 1 lát cắt như `128³`). Để tối ưu trên 24GB VRAM mà không sửa mã nguồn gốc `segmamba.py`, `nnUNetTrainer_SegMamba_200epochs` hỗ trợ biến môi trường `SEGMAMBA_USE_CHECKPOINT=0` *(mặc định: tắt gradient checkpointing để đạt tốc độ cao nhất)* hoặc `=1` *(bật activation checkpointing ngoại vi ở các tầng nặng nếu cần hạ đỉnh VRAM)*.

---

### Bước 5: Validation chuẩn (`perform_actual_validation`) — **GIỐNG HỆT 100%**
- Trong `run_training.py`, sau khi `nnunet_trainer.run_training()` kết thúc epoch 200, hệ thống tự động gọi `nnunet_trainer.perform_actual_validation()`.
- **Checkpoint mặc định:** **`checkpoint_final.pth`** (trạng thái cuối epoch 200; chỉ dùng `checkpoint_best` nếu truyền thêm `--val_best`).
- **Cơ chế suy luận:** 3D Sliding-window trên toàn bộ `197` ca validation Fold 0 với Gaussian weighting và mirror TTA, xuất mask dự đoán `.nii.gz` và `summary.json` vào thư mục `validation/`.
- **Không dùng ensemble / postprocessing chọn lọc** khi so sánh từng kiến trúc đơn lẻ (đúng chuẩn bảng benchmark trong *nnU-Net Revisited* và *Primus* Table 7).

---

### Bước 6: Trích xuất 4 Paper Metrics & Kiểm định thống kê — **GIỐNG HỆT 100%**
- Chạy `scripts/compute_paper_metrics.py` trên thư mục kết quả `fold_0` để tính thống nhất 4 chỉ số trên toàn bộ 197 ca validation:
  1. **Mean Dice** (`± std`)
  2. **Median Dice**
  3. **HD95 (mm)**
  4. **ASSD (mm)**
- Khi hoàn tất toàn bộ các mô hình, chạy kiểm định **Wilcoxon signed-rank test** (so sánh từng cặp trên per-case CSV của 197 ca), **95% Bootstrap Confidence Interval**, kèm bảng **VRAM đỉnh & GPU hours**.

---

## 3. Checklist chuẩn chỉnh trên máy trường `node1` (Tổng hợp từ toàn bộ tài liệu `.md` dự án)

Áp dụng thống nhất cho `PrimusV2-S` và 4 trainer `nnUNetv2` tiếp theo (`MedNeXt-L k3`, `U-Mamba Bot`, `SegMamba`, `SwinUNETR v2`), tuân thủ `AGENTS.md`, `UNIVERSITY_SERVER_GUIDE.md`, `3D_UNET_BEST_PRACTICES.md` và `BLOSC2_BUFFER_INCIDENT_REPORT.md`:

### A. Trước khi chạy (Pre-flight)
1. **Không dùng `git` và không dùng Jupyter (`.ipynb`) trên `node1`**: đồng bộ script từ `main` qua `curl -fsSL` hoặc `scp`, chỉ chạy file `.sh/.py` trong `tmux`, kích hoạt `source ~/breast_env/bin/activate` (không dùng `conda`).
2. **Kiểm tra tài nguyên**:
   - `nvidia-smi`: chỉ chạy trên card trống (`MEM_USED < 2500 MiB`), chỉ định rõ `CUDA_VISIBLE_DEVICES`.
   - `df -h .` & `free -h`: đảm bảo ổ đĩa dư buffer an toàn, không nhân bản 64GB `.b2nd`, tuyệt đối không chạy lệnh dọn ổ (`rm`/`clean`/`purge`) ngoài thư mục dự án, không cài đặt auto-shutdown (`Zero auto-shutdown`).
3. **Bảo toàn dữ liệu & Split**: xác nhận đúng `nnUNetPlans_3d_fullres` (`.b2nd`) và `splits_final.json` (`785 train / 197 val`).

### B. Bên trong mọi `nnUNetTrainer` & script chạy trên `node1`
1. **Chống lỗi cuDNN & JIT trên PyTorch 2.6 + RTX 4090**:
   - Bash: `export nnUNet_compile=False`, `export TORCH_CUDNN_V8_API_ENABLED=0`.
   - Python (ở cấp module và các hook `__init__`, `initialize`, `on_train_start`, `on_train_epoch_start`, `train_step`, `validation_step`):
     `torch.backends.cudnn.enabled = False`, `benchmark = False`, `allow_tf32 = True`.
2. **Tránh bẫy reflection `KeyError: 'args'` của `nnUNetTrainer`**:
   - Khai báo tường minh chữ ký `__init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device=...)`, **không dùng `*args, **kwargs`**.
3. **An toàn Worker CPU & CUDA Thread (`NonDetMultiThreadedAugmenter`)**:
   - `export OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `export nnUNet_n_proc_DA=4`.
   - Tắt `pin_memory=False` trong `NonDetMultiThreadedAugmenter` để tránh `RuntimeError: CUDA error: invalid argument` ở `Thread-2` trên `node1`.
4. **An toàn C-Blosc2 (`.b2nd`)**:
   - `export BLOSC_PREFETCH=0` và `blosc2.set_nthreads(1)` trong worker.
   - Giải nén `.b2nd` **tuần tự từng pha** (hỗ trợ cả `load_case()` 3 hoặc 4 phần tử, có fallback `[:, ..., z]`) ngay trên `self.dataset_class` (kèm gọi `infer_dataset_class`) để bảo vệ **cả `get_dataloaders()` lẫn `perform_actual_validation()`**, kèm `try...except` tự loại ca lỗi thầm lặng nếu có.
5. **Chống mất tiến độ khi `node1` sập (Checkpoint & Auto-Resume)**:
   - Đặt **`self.save_every = 10`** (hoặc `5` cho model nặng như `MedNeXt-L`) trong `__init__` thay cho mặc định `50` của `nnU-Net` (ghi đè `checkpoint_latest.pth` tại chỗ, tốn `0 MB` ổ đĩa thêm).
   - Script `.sh` luôn kiểm tra `[ -f "$RESULTS_DIR/checkpoint_latest.pth" ] || [ -f "$RESULTS_DIR/checkpoint_best.pth" ]` để tự động nối cờ `--c` cho `nnUNetv2_train`.

---

## 4. Đồng Bộ Code & Kéo Kết Quả Chuẩn Hóa (Luôn Dùng 1 Mẫu Lệnh Cố Định)

Tất cả các mô hình chuẩn `nnU-Net v2` đều xuất chung cấu trúc thư mục `~/nnUNet_results/Dataset501_BreastDCE_ISPY2/<Trainer>__<Plans>__3d_fullres/fold_0/` và `scripts/compute_paper_metrics.py` tự động đóng gói sẵn `metrics_bundle.tar.gz` (gồm báo cáo, log, đồ thị và `validation/summary.json`, không chứa mask `.nii.gz`).

> **Quy tắc bắt buộc khi gửi lệnh & kéo/đẩy file:**
> 1. Trên Windows PowerShell luôn đứng tại `D:\breastcancer_segmentation` (`cd D:\breastcancer_segmentation`).
> 2. Với `node1`, luôn dùng alias **`dung@node1`** (tuyệt đối không dùng IP nội bộ `172.29.3.16` hay các lệnh `scp` tự chế khác nhau).
> 3. Không bao giờ ghi đè kết quả cũ: `pull_nnunet_results.ps1` lưu vào `results\<source>_<model>_nnunet`, nếu đã có dữ liệu sẽ tự tạo thư mục mới gắn timestamp `_YYYYMMDD_HHmmss`.

- **Đẩy toàn bộ mã nguồn mới trong `scripts/` (~913 KB) lên `dung@node1` (nhập mật khẩu 1 lần):**
  ```powershell
  cd D:\breastcancer_segmentation
  .\scripts\sync_to_node1.ps1
  ```
- **Kéo kết quả (`summary`, `paper_metrics_summary.txt`, `progress.png`, `training_log`, kèm `checkpoint_*.pth`, bỏ qua `.nii.gz` trong `validation/`):**
  ```powershell
  cd D:\breastcancer_segmentation
  .\scripts\pull_nnunet_results.ps1 <model> <node1|vm2> -IncludeCheckpoints
  ```
  *(Trong đó `<model>` là: `primus`, `swin`, `mednext`, `segmamba`, `umamba`, `standard`, `resenc`, `vanilla`; bỏ `-IncludeCheckpoints` nếu chỉ cần xem log & metrics nhẹ.)*

---

## 5. Trạng Thái Thực Thi & Hàng Đợi Hiện Tại (Cập nhật `04/12/2026`)

> **Mục tiêu đợt chạy chuẩn hóa `nnUNetv2` (5 pha DCE-MRI, Fold 0: 785 train / 197 val, 200 epochs × 250 iter):** Đưa toàn bộ 7 kiến trúc SOTA về chung 1 pipeline `nnU-Net v2` (`patch_size = [192, 192, 64]`, `batch_size = 2`, Full 8 phép Online DA, `DC_and_CE_loss`, `perform_actual_validation()` Gaussian + mirror TTA) để so sánh công bằng tuyệt đối.

### A. Bảng trạng thái 2 máy (`node1` & `VM2`) — Tính đến `13:15 +07 ngày 04/12/2026`

| Mô hình | Máy chạy | Trainer (`nnUNetv2`) | Trạng thái (`04/12/2026`) | Kết quả / Tiến độ ghi nhận |
| :--- | :--- | :--- | :--- | :--- |
| **Standard 3D nnU-Net v2** | GCP / Server | `nnUNetTrainer_200epochs` | **HOÀN TẤT** (`04/11/2026`) | **Mean Dice `0.7432 ± 0.1709`**, Median **`0.7940`**, HD95 `7.28 mm`, ASSD `1.50 mm` |
| **ResEnc-UNet L** | `node1` / Kaggle | `nnUNetTrainer_200epochs` | **HOÀN TẤT** (`04/11` & `03/12`) | `checkpoint_final` (`04/11`): **Mean `0.7793 ± 0.1644`**, Median `0.8207`, HD95 **`4.36 mm`**, ASSD **`0.93 mm`** \| `checkpoint_best` (`03/12`): Mean `0.7636 ± 0.1822`, Median `0.8211`, HD95 `4.89 mm`, ASSD `1.03 mm` |
| **PrimusV2-S** | `node1` (RTX 4090) | `nnUNet_PrimusV2S_Trainer_200epochs` | **HOÀN TẤT** (`02/12/2026`) | **Mean Dice `0.7281 ± 0.1519`**, Median **`0.7665`**, HD95 `6.00 mm`, ASSD `1.53 mm` (`results/node1_primus_nnunet/`) |
| **U-Mamba Bot 3D** | `node1` (RTX 4090) | `nnUNetTrainerUMambaBot_200epochs` | **HOÀN TẤT** (`03/12/2026`) | **Mean Dice `0.7451 ± 0.1776`**, Median **`0.7988`**, HD95 `6.71 mm`, ASSD `1.50 mm` (`results/node1_umamba_nnunet/`) |
| **MedNeXt-L k3** | `VM2` (GCP L4) | `nnUNetTrainer_MedNeXt_L_k3_200epochs` | **HOÀN TẤT** (`04/12/2026`) | **Mean Dice `0.7781 ± 0.1569`**, Median **`0.8245`** (#1), HD95 `4.58 mm`, ASSD `1.05 mm` (`results/vm2_mednext_nnunet/`; `VM2` đã `TERMINATED`) |
| **SegMamba** | `node1` (RTX 4090) | `nnUNetTrainer_SegMamba_200epochs` | **HOÀN TẤT** (`04/12/2026`) | **Mean Dice `0.7526 ± 0.1694`**, Median **`0.7967`**, HD95 `8.38 mm`, ASSD `1.60 mm` (`results/node1_segmamba_nnunet/`) |
| **SwinUNETR V2** | `node1` (RTX 4090) | `nnUNetTrainer_SwinUNETR_V2_200epochs` | **ĐANG CHẠY** (`04/12/2026`) | Khởi chạy `12:19:37 +07` (`AdamW lr=5e-4`, `DS=False`, Full 8 DA); `Epoch 0 = 299.92 s`, `Epoch 1 = 298.65 s`, `Epoch 2 = 298.66 s` (`Pseudo dice 0.6344`), `Epoch 3` bắt đầu `12:34:45 +07` → ETA **~05:20 – 05:30 sáng Thứ Bảy `05/12/2026`** |

### B. Thao tác kế tiếp khi `SwinUNETR V2` hoàn tất (`~05:30 sáng 05/12/2026`)

1. **Kéo kết quả `SwinUNETR V2` từ `node1` về Windows:**
   ```powershell
   cd D:\breastcancer_segmentation
   .\scripts\pull_nnunet_results.ps1 swin node1 -IncludeCheckpoints
   ```
2. **Tổng hợp bảng cuối cùng 7/7 SOTA & kiểm định thống kê cặp (`197/197` ca):**
   - Dùng `validation/summary.json` của toàn bộ các mô hình để tính Paired Wilcoxon signed-rank test và Bootstrap 95% CI cho khóa luận / bài báo.

---

## 6. Báo Cáo Review Mã Nguồn 7 Baseline SOTA 5 Pha (`nnUNetv2`, Patch Tối Ưu `192×192×64`)

Toàn bộ 7 baseline SOTA 5 pha đều được đối chiếu trực tiếp với mã nguồn công bố gốc (MIC-DKFZ, MONAI, Bo Wang Lab, Ge-Xing) và đồng bộ trên cùng `data_identifier = nnUNetPlans_3d_fullres`, `splits_final.json` (785 train / 197 val), `patch_size = [192, 192, 64]`, `batch_size = 2`, `200 epochs × 250 iter`, Full 8 phép Online DA và `perform_actual_validation()` trên `checkpoint_final.pth`.

### A. Tổng hợp kiểm định mã nguồn 7 mô hình

| Mô hình | File Trainer / Plans / Runner | Nguồn kiến trúc gốc | Đánh giá & Ghi chú kỹ thuật (cập nhật `04/12/2026`) |
| :--- | :--- | :--- | :--- |
| **1. Standard 3D nnU-Net v2** | `scripts/run_standard_nnunet_fold0.sh` (`nnUNetTrainer_200epochs` + `nnUNetPlans`) | `MIC-DKFZ/nnUNet` (`PlainConvUNet`) | **Chuẩn gốc 100%** (`SGD lr=1e-2`, `PolyLR`, `DS=True`, đã hoàn tất `04/11/2026`: Mean Dice **`0.7432`**, Median **`0.7940`**). *Lưu ý:* Runner cũ viết cho GCP nên chưa tắt `cuDNN` cho `node1` (không ảnh hưởng vì đã chạy xong). |
| **2. ResEnc-UNet L** | `scripts/run_resenc_fold0.sh` + `scripts/nnUNetResEncUNetLPlans.json` | `MIC-DKFZ/nnUNet` (`ResidualEncoderUNet`, `n_stages=7`, `blocks=[1,3,4,6,6,6,6]`) | **Chuẩn gốc 100%** (`SGD lr=1e-2`, `PolyLR`, `DS=True`, đã hoàn tất `checkpoint_final` `04/11/2026`: Mean Dice **`0.7793`**, Median **`0.8207`**; và đánh giá lại `checkpoint_best` trên Kaggle `03/12/2026`: Mean `0.7636`, Median `0.8211`). `nnUNetResEncUNetLPlans.json` thực tế dùng đúng `patch_size=[192,192,64]`, `batch_size=2`. |
| **3. SwinUNETR V2** | `scripts/add_trainer_swinunetr_v2_200epochs.py` + `scripts/run_swinunetr_v2_nnunet_gcp.sh` | `MONAI` (`monai.networks.nets.SwinUNETR`, `feature_size=48`, `downsample='mergingv2'`, `use_v2=True`, `use_checkpoint=True`) | **Chuẩn *nnU-Net Revisited* & *Primus Appendix A.2 #5***. Cả 3 chiều `192, 192, 64` chia hết cho `2^5 = 32`. `AdamW(lr=5e-4, wd=3e-5, eps=1e-4)` + `PolyLR`, `DS=False`, `save_every=5`. Đang chạy trên `node1` RTX 4090 từ `12:19:37 +07` ngày `04/12/2026` (~`299 s/epoch`). |
| **4. MedNeXt-L k3** | `scripts/add_trainer_mednext_v2_200epochs.py` + `scripts/nnunet_mednext/` + `scripts/run_mednext_nnunet_gcp.sh` | `MIC-DKFZ/MedNeXt` (`create_mednext_v1(model_id='L', kernel_size=3)`, `exp_r=[3,4,8,8,8,8,8,4,3]`, `checkpoint_style='outside_block'`) | **Chuẩn gốc 100%** (`61.78M` params). `AdamW(lr=1e-3, wd=3e-5, eps=1e-4)` + `PolyLR`, `DS=True` (5 scales `[1.0..0.0625]`, gán `mod.do_ds = enabled`), `save_every=5`. Đã hoàn tất trên `VM2` (`04/12/2026`): Mean Dice **`0.7781`**, Median **`0.8245`**. |
| **5. PrimusV2-S** | `scripts/add_trainer_primus_200epochs.py` + `scripts/run_primus_v2_nnunet_server.sh` | `MIC-DKFZ/nnUNet` (`nnUNet_PrimusV2S_Trainer` trong `nnunetv2.training.nnUNetTrainer.primus.primus_trainers`) | **Kế thừa chính chủ 100%** (`AdamW lr=3e-4, wd=5e-2, betas=(0.9,0.98)` + warmup 10 epochs + `PolyLRScheduler_offset`, `DS=False`, `grad_clip=1`; đã hoàn tất `02/12/2026`: Mean Dice **`0.7281`**, Median **`0.7665`**). *Lưu ý:* File này viết trước khi tách `nnunet_safeguards.py` nên khóa cứng `cudnn.enabled=False` cho `node1`. |
| **6. U-Mamba Bot 3D** | `scripts/add_trainer_umamba_200epochs.py` + `scripts/official_umamba/{UMambaBot_3d.py,compat.py}` + `scripts/run_umamba_nnunet_server.sh` | `bowang-lab/U-Mamba` (`UMambaBot` + `MambaLayer` dùng CUDA `mamba_ssm.Mamba` thật, `@autocast(enabled=False)` ép FP32 chống NaN) | **Chuẩn gốc 100%**. `compat.py` chỉ đọc `network_arch_init_kwargs` của `nnUNetv2 >= 2.4` để khởi tạo `UMambaBot` + `InitWeights_He(1e-2)`. Giữ nguyên `SGD(lr=1e-2)` + `PolyLR` + `DS=True`, có shim `ensure_mamba_ssm_importable()` cho `transformers 5.x`. Đã hoàn tất `03/12/2026`: Mean Dice **`0.7451`**, Median **`0.7988`**. |
| **7. SegMamba** | `scripts/add_trainer_segmamba_200epochs.py` + `scripts/official_segmamba/{segmamba.py,mamba_v3.py}` + `scripts/run_segmamba_nnunet_server.sh` | `ge-xing/SegMamba` (`GSC + MambaEncoder + UnetrBasicBlock + UnetrUpBlock`, `depths=[2,2,2,2]`, `feat_size=[48,96,192,384]`, `num_slices_list=[64,32,16,8]`) | **Chuẩn gốc 100%** (`segmamba.py` nguyên bản, `TriOrientatedMamba` quét đủ 3 hướng *Forward / Backward / Inter-slice*, `SGD(lr=1e-2)` + `PolyLR` theo paper `arXiv:2401.13560v4`, `DS=False`). Đã hoàn tất `04/12/2026` không lỗi OOM: Mean Dice **`0.7526`**, Median **`0.7967`**. |

### B. Kiểm định module bảo vệ dùng chung (`scripts/nnunet_safeguards.py`)
1. **`enforce_cudnn_policy()`:** Tự động bật `cudnn.enabled = True, benchmark = True` khi `GCP_CLOUD_INSTANCE=1` (trên GCP L4) và khóa `cudnn.enabled = False, benchmark = False` trên `node1` (RTX 4090 + PyTorch 2.6), luôn giữ `allow_tf32 = True`.
2. **`make_safe_dataset_cls()` & `safe_unpack_blosc2()`:** Giải nén `.b2nd` tuần tự từng kênh (có fallback theo lát cắt `z`) và tự loại bỏ ca hỏng thầm lặng nếu phát sinh, bảo vệ cả lúc train lẫn `perform_actual_validation()`.
3. **`build_safe_dataloaders()`:** Tạm thời bọc `NonDetMultiThreadedAugmenter` (`pin_memory=False`) và `nnUNetDataLoader` (`blosc2.set_nthreads(1)` + retry 20 lần), khôi phục nguyên trạng class gốc trong khối `finally` nên không làm thay đổi logic hay chất lượng của 8 phép Online DA (`nnUNet_n_proc_DA=4` giữ GPU load 100% thực tế trên L4).

---

## 7. Bảng Kết Quả Benchmark SOTA 5 Pha Chuẩn `nnUNetv2` (Cập nhật `04/12/2026`)

> **Điều kiện đánh giá thống nhất:** Tập **ISPY2 5 pha DCE-MRI**, **Fold 0 (`197 / 197` ca validation)**, chuẩn hóa cường độ theo `nnUNetPlans_3d_fullres`, kích thước patch **`[192, 192, 64]`** (`bs = 2`), **200 epochs × 250 iterations**, đầy đủ **8 phép Online Data Augmentation** và suy luận **`perform_actual_validation()`** (Gaussian sliding window 50% overlap + 8-flip mirror TTA).

### A. Bảng xếp hạng hiện tại (6/7 mô hình đã hoàn tất tính đến `04/12/2026`)

| Hạng (Mean Dice) | Kiến trúc (Mã nguồn gốc) | Ngày hoàn tất | Optimizer & LR | Mean Dice ± SD | Median Dice | Median HD95 | Median ASSD | Thư mục kết quả |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **#1** | **ResEnc-UNet L** (`MIC-DKFZ/nnUNet`) — `checkpoint_final` | `04/11/2026` | `SGD (1e-2)` + `PolyLR`, DS | **`0.7793 ± 0.1644`** | `0.8207` | **`4.36 mm`** | **`0.93 mm`** | [3D_UNET_BEST_PRACTICES.md](file:///d:/breastcancer_segmentation/3D_UNET_BEST_PRACTICES.md#L203-L207) |
| *(#1b)* | *ResEnc-UNet L — `checkpoint_best` (đánh giá lại trên Kaggle)* | `03/12/2026` | *Như trên (`--val`)* | `0.7636 ± 0.1822` | `0.8211` | `4.89 mm` | `1.03 mm` | [paper_metrics_summary.txt](file:///d:/breastcancer_segmentation/results/kaggle_resenc_l_5p/resenc_l_5p_eval/paper_metrics_summary.txt) |
| **#2** | **MedNeXt-L k3** (`MIC-DKFZ/MedNeXt`, `61.78M` params) | `04/12/2026` | `AdamW (1e-3)` + `PolyLR`, DS | **`0.7781 ± 0.1569`** | **`0.8245`** | `4.58 mm` | `1.05 mm` | [paper_metrics_summary.txt](file:///d:/breastcancer_segmentation/results/vm2_mednext_nnunet/paper_metrics_summary.txt) |
| **#3** | **SegMamba** (`ge-xing/SegMamba` + `ToM v3`) | `04/12/2026` | `SGD (1e-2)` + `PolyLR`, no-DS | `0.7526 ± 0.1694` | `0.7967` | `8.38 mm` | `1.60 mm` | [paper_metrics_summary.txt](file:///d:/breastcancer_segmentation/results/node1_segmamba_nnunet/paper_metrics_summary.txt) |
| **#4** | **U-Mamba Bot 3D** (`bowang-lab/U-Mamba`) | `03/12/2026` | `SGD (1e-2)` + `PolyLR`, DS | `0.7451 ± 0.1776` | `0.7988` | `6.71 mm` | `1.50 mm` | [paper_metrics_summary.txt](file:///d:/breastcancer_segmentation/results/node1_umamba_nnunet/paper_metrics_summary.txt) |
| **#5** | **Standard 3D nnU-Net** (`PlainConvUNet`, DS) | `04/11/2026` | `SGD (1e-2)` + `PolyLR`, DS | `0.7432 ± 0.1709` | `0.7940` | `7.28 mm` | `1.50 mm` | [standard_nnunet_fold0_evaluation_summary.txt](file:///d:/breastcancer_segmentation/checkpoints/standard_nnunet_fold0_evaluation_summary.txt) |
| **#6** | **PrimusV2-S** (`MIC-DKFZ/nnUNet`, Pure Transformer) | `02/12/2026` | `AdamW (3e-4)` + Warmup/Poly | `0.7281 ± 0.1519` | `0.7665` | `6.00 mm` | `1.53 mm` | [paper_metrics_summary.txt](file:///d:/breastcancer_segmentation/results/node1_primus_nnunet/paper_metrics_summary.txt) |
| **⏳ #7** | **SwinUNETR V2** (`MONAI`, `use_v2=True`) | *ETA `05/12/2026`* | `AdamW (5e-4)` + `PolyLR`, no-DS | *Đang chạy Epoch 3/200* | — | — | — | `node1` (`~05:20 – 05:30 +07`) |
| *(Ref)* | *Vanilla 3D U-Net (không Deep Supervision)* | `04/11/2026` | `SGD (1e-2)` + `PolyLR`, no-DS | `0.7129 ± 0.1862` | `0.7668` | `9.43 mm` | `1.99 mm` | [3D_UNET_BEST_PRACTICES.md](file:///d:/breastcancer_segmentation/3D_UNET_BEST_PRACTICES.md#L203-L207) |

### B. Phân tích & đối chiếu với các lần chạy standalone trước đây (ghi nhận ngày `04/12/2026`)

1. **Nhóm dẫn đầu rõ rệt (`~0.778–0.779` Mean Dice, `~0.821–0.825` Median Dice):**
   - **MedNeXt-L k3 (`nnUNetv2`, `04/12/2026`)** đạt **Median Dice cao nhất toàn bảng (`0.8245`)**, **Mean Dice `0.7781`** (`0` ca `< 0.01`, thắng bản standalone `node1_mednext_5p_opt_latest` trên **`124/197` ca**), tiệm cận sát `ResEnc-UNet L` (`checkpoint_final`: Mean `0.7793`, HD95 `4.36 mm`, ASSD `0.93 mm`). Hai kiến trúc CNN/ConvNeXt này bỏ xa nhóm còn lại `+0.025` đến `+0.050` Mean Dice.
2. **Nhóm Mamba lai (`SegMamba` & `U-Mamba Bot 3D`) vượt `Standard 3D nnU-Net`:**
   - **SegMamba (`nnUNetv2` + `ToM v3`, `04/12/2026`):** Khi chạy đúng kiến trúc gốc với đầy đủ 3 hướng quét *Tri-Orientated Mamba* (`ToM v3`) + `SGD (1e-2)` + Full 8 DA + `[192,192,64]`, Mean Dice tăng từ **`0.7413`** (bản standalone `17/11/2026` bị thiếu nhánh *Inter-slice* trong [segmamba_paper_metrics.txt](file:///d:/breastcancer_segmentation/checkpoints/segmamba_paper_metrics.txt)) lên **`0.7526`** (`+0.0113`, thắng `114/197` ca), Median ASSD giảm từ `1.76 mm` xuống `1.60 mm`, `Mean Recall` đạt `0.7994`, `Mean Precision` đạt `0.7562` và **`0` ca `< 0.01`**; đồng thời vượt `Standard 3D nnU-Net` (`0.7432`).
   - **U-Mamba Bot 3D (`nnUNetv2`, `03/12/2026`):** Dùng đúng 6-stage `bowang-lab/U-Mamba` + `@autocast(enabled=False)` FP32 trong `MambaLayer` + `SGD (1e-2)` đạt Mean Dice **`0.7451`**, Median **`0.7988`**, HD95 **`6.71 mm`**, ASSD **`1.50 mm`**, `Mean Recall 0.7906`, `Mean Precision 0.7518` (chỉ còn `1` ca `< 0.01`: `ISPY2-962472 = 0.0007`), nhỉnh hơn `Standard 3D nnU-Net` (`0.7432`) trên cả Mean, Median và HD95.
3. **Pure Transformer (`PrimusV2-S`, `02/12/2026`):**
   - Trong cùng ngân sách **200 epochs** trên `785` ca ISPY2, kiến trúc Transformer thuần thiếu inductive bias cục bộ đạt Mean Dice `0.7281`, Median `0.7665` (cao hơn `Vanilla 3D U-Net` không DS nhưng thấp hơn nhóm CNN và Mamba lai), phù hợp nhận định từ bài báo gốc *Primus* rằng ViT cần thời gian hội tụ dài hơn (`1000 epochs` chuẩn nnU-Net).





