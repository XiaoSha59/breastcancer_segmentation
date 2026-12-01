# 📋 VALIDATION_AND_RUN_PLAN.md — Tổng Hợp Hiện Trạng & Kế Hoạch Chạy Tiếp (Cập nhật 30/11/2026)

> **Mục tiêu:** Đồng bộ toàn bộ benchmark I-SPY2 Fold 0 (`785 train / 197 val`, patient-level) về quy chuẩn **`checkpoint_latest.pth` / `checkpoint_final.pth`** (chuẩn `nnU-Net v2` & *nnU-Net Revisited*), đảm bảo đúng trục `(X, Y, Z)` và hoàn tất các kiến trúc còn lại (`PrimusV2-S`, `SegMamba`).

---

## 1. Quy chuẩn Thực nghiệm & Đánh giá đã chốt
- **Phân chia dữ liệu:** Cố định `splits_final.json` (Fold 0: **785 train / 197 val**, patient-level, 982 ca I-SPY2 từ BreastDCEDL). Tuyệt đối không sinh lại split.
- **Định dạng dữ liệu:** `.b2nd` trong `nnUNetPlans_3d_fullres` với thứ tự trục `(C, X, Y, Z)` (median `256 × 256 × 80`, spacing `1.0 × 1.0 × 1.0 mm`).
- **Chính sách Checkpoint:** Thống nhất dùng **checkpoint epoch cuối** (`checkpoint_final.pth` với `nnUNetv2`, và `checkpoint_latest.pth` ở epoch 199 với các script PyTorch/MONAI custom) để loại bỏ selection bias khi đánh giá trên Internal Validation Fold 0.
- **Bộ Metric (cấp volume 3D):** Mean & Median Dice, IoU, Recall, Precision, Median HD95 (mm), Median ASSD (mm) qua `compute_paper_metrics.py`, kèm kiểm định Wilcoxon signed-rank, 95% bootstrap CI và phân tầng kích thước khối u khi tổng hợp bài báo.

---

## 2. Bảng Tổng Hợp Toàn Bộ Model (Từ Đầu Đến 30/11/2026)

### A. Nhánh 5 Pha (`[I0, Ie, Il, Ie − I0, Il − I0]`)

| Model | Patch lúc train | Checkpoint evaluate | Mean Dice | Median Dice | HD95 | Trạng thái |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **ResEnc-UNet L** (`nnU-Net v2`) | `192×192×64` | `checkpoint_final.pth` | **0.7793** | **0.8207** | **4.36 mm** | ✅ Hoàn tất |
| **Standard 3D nnU-Net** | `192×192×64` | `checkpoint_final.pth` | **0.7432** | **0.7940** | **7.28 mm** | ✅ Hoàn tất |
| **Vanilla 3D U-Net** (No DS) | `192×192×64` | `checkpoint_final.pth` | **0.7129** | **0.7668** | **9.43 mm** | ✅ Hoàn tất |
| **SwinUNETR v1** | `96×96×96` | `checkpoint_best.pth` | **0.7250** | **0.7777** | **13.60 mm** | ✅ Xong (VM1 cũ, ko giữ `latest`) |
| **SwinUNETR v2** (bản `96³`) | `96×96×96` | `checkpoint_best.pth` (có `latest` ở `node1`) | **0.7232** | **0.7661** | **20.42 mm** | ✅ Xong bản cũ `96³` |
| **SwinUNETR v2 (`opt`)** | **`192×192×64`** | Cần chạy **`checkpoint_latest.pth`** | -- | -- | -- | ⚠️ Kaggle T4 OOM (14.5 GB) → Chạy trên `node1` (24 GB) |
| **MedNeXt-L k3** (bản cũ) | `128×128×64` | `checkpoint_best.pth` | **0.7347** | **0.7924** | **6.40 mm** | ✅ Bản cũ (thay bằng bản `opt`) |
| **MedNeXt-L k3 (`opt`)** | **`192×192×64`** | Tự động `checkpoint_latest.pth` | -- | -- | -- | 🔄 Đang train trên **`node1`** (~trưa 01/12 xong) |
| **U-Mamba Bot 3D** (bản cũ `PurePyTorchMamba`) | `128×128×64` | `checkpoint_best.pth` | **0.7481** | **0.8040** | **6.32 mm** | ⚠️ Bản cũ thiếu CUDA `mamba_ssm` |
| **U-Mamba Bot 3D (`opt` standalone VM2)** | `192×192×64` | `checkpoint_latest.pth` | **0.7685** | -- | -- | ⚠️ Bản standalone (`umamba_bot_3d.py`, `AdamW 1e-4`), cần chạy lại bằng `nnUNetTrainerUMambaBot_200epochs` (`run_umamba_nnunet_server.sh`) |
| **U-Mamba Bot 3D (Official `nnUNetv2`)** | **`192×192×64`** | `checkpoint_final.pth` | -- | -- | -- | ✅ Sẵn sàng code chuẩn `bowang-lab/U-Mamba` (`scripts/run_umamba_nnunet_server.sh`) |
| **3D SegMamba (bản cũ standalone)** | `64×128×128` ⚠️(đảo X/Z) | `checkpoint_best.pth` | **0.7413** | **0.7910** | **7.57 mm** | ✅ Đã bọc lại chuẩn `ge-xing/SegMamba` (`ToM v3`) trong `nnUNetv2` ở **`192×192×64`** (`scripts/run_segmamba_nnunet_server.sh`) |
| **PrimusV2-S** | **`192×192×64`** | `checkpoint_final.pth` | -- | -- | -- | 🔄 Đang chạy chuẩn `nnUNetv2` trên **`node1`** (`nnUNet_PrimusV2S_Trainer_200epochs`) |

### B. Nhánh 3 Pha Tự Nhiên (`[I0, Ie, Il]`)

| Model | Patch lúc train | Checkpoint evaluate | Mean Dice | Median Dice | HD95 | Trạng thái |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **ResEnc-UNet L (3p)** | `192×192×64` | `checkpoint_final.pth` | **0.7399** | **0.7822** | **7.82 mm** | ✅ Hoàn tất |
| **Standard 3D nnU-Net (3p)** | `192×192×64` | `checkpoint_final.pth` | **0.7247** | **0.7731** | **7.62 mm** | ✅ Hoàn tất |
| **SwinUNETR v1 (3p)** | `96×96×96` | `checkpoint_best.pth` (có `latest` local) | **0.7122** | **0.7695** | **13.75 mm** | ✅ Xong |
| **SwinUNETR v2 (3p)** | `96×96×96` | Đang chạy **`checkpoint_latest.pth`** | -- | -- | -- | 🔄 Đang chạy trên **Kaggle NB2** |
| **MedNeXt-L k3 (3p)** | `128×128×64` | Đang chạy **`checkpoint_latest.pth`** | -- | -- | -- | 🔄 Đang chạy trên **Kaggle NB2** |
| **U-Mamba Bot 3D (3p)** | `128×128×64` | Thử **`checkpoint_latest.pth`** | -- | -- | -- | 🔄 Thử trên **Kaggle NB2** (nếu skip → chạy `node1`) |
| **3D SegMamba (3p)** | `64×128×128` ⚠️(đảo X/Z) | `checkpoint_best.pth` | **0.7302** | **0.7732** | **12.45 mm** | ⚠️ Code đã sửa `[128, 128, 64]`, chưa train lại |
| **PrimusV2-S (3p)** | **`192×192×64`** | `checkpoint_latest.pth` | -- | -- | -- | ⏳ Chưa chạy (kế hoạch **`VM2`**) |

---

## 3. Checklist Việc Cần Làm Theo Thời Gian & Máy Chạy

### Bước 1 — Tối 30/11 (Chờ tự động hoàn tất)
- [ ] Theo dõi **Kaggle NB2** (`salala1706/ispy2-fold-0-eval-3-phase-models-latest`): kéo `summary.json` & `paper_metrics_summary.txt` về khi `COMPLETE`.
- [ ] Giữ nguyên **`MedNeXt-L k3 5p opt`** (`node1`) và **`U-Mamba Bot 3D 5p opt`** (`VM2`) chạy hết 200 epochs (cả 2 đã cấu hình tự evaluate `checkpoint_latest.pth`).

### Bước 2 — Trưa / Chiều 01/12 trên `node1` (sau khi `MedNeXt 5p opt` xong)
1. **Chạy Evaluate `checkpoint_latest.pth` cho `SwinUNETR v2 5p opt` (`192×192×64`, ~15 phút):**
   *(Lưu ý: Trên `node1` không dùng `git`; sửa hoặc `scp` script evaluate mới nếu cần, kích hoạt `source ~/breast_env/bin/activate`)*
   ```bash
   cd ~/breastcancer_segmentation
   source ~/breast_env/bin/activate
   python3 -u scripts/evaluate_swinunetr_v2_fold0.py \
       --prep_dir ~/nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2/nnUNetPlans_3d_fullres \
       --splits_file ~/nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2/splits_final.json \
       --output_dir ~/breastcancer_segmentation/results/Dataset501_BreastDCE_ISPY2/SwinUNETR_v2_opt_200epochs/fold_0 \
       --fold 0 --patch_size 192 192 64 --checkpoint checkpoint_latest.pth
   python3 -u scripts/compute_paper_metrics.py \
       ~/breastcancer_segmentation/results/Dataset501_BreastDCE_ISPY2/SwinUNETR_v2_opt_200epochs/fold_0 \
       "SwinUNETR V2 (5p, Patch 192x192x64, Latest)"
   ```
2. **Nếu Kaggle NB2 bỏ qua `U-Mamba Bot 3D 3p` (do thiếu wheel `mamba-ssm`), chạy luôn trên `node1` (~20 phút):**
   - Dùng `evaluate_umamba_3phases_fold0.py` với `--patch_size 128 128 64 --checkpoint checkpoint_latest.pth`.
3. **(Tùy chọn) Evaluate `checkpoint_latest.pth` cho `SwinUNETR v1 3p` (`96×96×96`, ~15 phút).**
4. **Bấm train `PrimusV2-S 5 pha` (`192×192×64`):**
   ```bash
   tmux new -s primus_5p
   source ~/breast_env/bin/activate
   cd ~/breastcancer_segmentation
   bash scripts/run_primus_v2_server.sh
   ```

### Bước 3 — Tối 01/12 trên `VM2` (sau khi `U-Mamba 5p opt` xong & tự tắt VM)
- [ ] Bật lại `VM2` (`instance-20261129-145919`), kéo kết quả `U-Mamba 5p opt` về máy.
- [ ] `git pull origin main` trên `VM2` và bấm chạy **`PrimusV2-S 3 pha`** (`192×192×64`, tự tắt khi xong):
  ```bash
  tmux new -s primus_3p
  cd ~/breastcancer_segmentation
  git pull --ff-only origin main
  bash scripts/run_primus_v2_3phases_gcp.sh
  ```

### Bước 4 — Sau khi xong `PrimusV2-S` trên `node1` (02/12+)
- [ ] **Ưu tiên cao:** Chạy lại đầy đủ các mô hình SOTA đã chuẩn hóa theo `NNUNET_STANDARD_BENCHMARK_WORKFLOW.md` (`192×192×64`, `bs=2`, `nnUNetv2` Full 8 DA, 200 epochs, `checkpoint_final.pth`):
  - **MedNeXt-L k3 (`61.78M`)**: `scripts/run_mednext_nnunet_gcp.sh` (GCP L4 `VM2`)
  - **SwinUNETR V2 (`73.71M`)**: `scripts/run_swinunetr_v2_nnunet_server.sh`
  - **SegMamba (`ToM v3`)**: `scripts/run_segmamba_nnunet_server.sh`
  - **U-Mamba Bot 3D (`bowang-lab`)**: `scripts/run_umamba_nnunet_server.sh`

### Bước 5 — Chốt bài báo & Bảo mật
- [ ] Gộp toàn bộ `summary.json` (`checkpoint_latest` / `checkpoint_final`) thành bảng chính thức; chạy kiểm định **Wilcoxon signed-rank**, **95% bootstrap CI**, và phân tích lỗi theo kích thước khối u / ca thất bại nặng.
- [ ] Vào **Kaggle → Settings → API** thu hồi/tạo lại Kaggle API token mới.
