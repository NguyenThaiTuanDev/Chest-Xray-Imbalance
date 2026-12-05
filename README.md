
# Chest-Xray-Imbalance

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-orange)
![CUDA](https://img.shields.io/badge/CUDA-11.8-green)
![Backbone](https://img.shields.io/badge/Backbone-DenseNet201-blueviolet)
![Task](https://img.shields.io/badge/Task-Multi--label_Classification-red)
![Experiments](https://img.shields.io/badge/Experiments-280-success)
![Status](https://img.shields.io/badge/Experiments-Completed-success)

## 1. Giới thiệu

Repository lưu trữ mã nguồn, quy trình thực nghiệm và các phương pháp phân tích của khóa luận tốt nghiệp:

**HỌC BIỂU DIỄN ĐẶC TRƯNG THỊ GIÁC TỪ ẢNH X-QUANG VÀ CÁC HÀM MẤT MÁT NHẰM NÂNG CAO HIỆU QUẢ PHÂN LỚP NHÃN HIẾM (DỮ LIỆU MẤT CÂN BẰNG).**

Nghiên cứu tập trung vào bài toán phân lớp đa nhãn trên ảnh X-quang ngực có phân bố nhãn mất cân bằng, trong đó các nhãn bệnh hiếm có số lượng mẫu huấn luyện hạn chế.

Đề tài khảo sát các hàm mất mát phân loại kết hợp với phương pháp học tương phản có giám sát sử dụng cơ chế động lượng (Momentum Supervised Contrastive Learning), nhằm đánh giá chất lượng biểu diễn đặc trưng thị giác và hiệu quả phân lớp đối với các nhóm nhãn có tần suất khác nhau.

### Thông tin khóa luận

| Nội dung | Thông tin |
|---|---|
| Sinh viên thực hiện | Nguyễn Thái Tuấn |
| Giảng viên hướng dẫn | TS. Hồ Quốc Dũng |
| Đơn vị | Đại học Huế |
| Khoa | Kỹ thuật và Công nghệ |
| Bộ môn | Khoa học dữ liệu & Trí tuệ nhân tạo |
| Năm thực hiện | 2026 |

## 2. Mục tiêu nghiên cứu

- Khảo sát ảnh hưởng của BCE, Weighted BCE, Focal Loss và Asymmetric Loss đối với dữ liệu ảnh X-quang mất cân bằng.
- Nghiên cứu khả năng học biểu diễn đặc trưng thị giác của DenseNet201.
- Đánh giá ảnh hưởng của Momentum Supervised Contrastive Learning đến không gian đặc trưng.
- So sánh hiệu quả phân lớp giữa các nhóm nhãn Head, Medium và Tail.
- Phân tích khả năng phân tách đặc trưng bằng Cosine Similarity và Cosine Gap.
- Trực quan hóa biểu diễn đặc trưng bằng PCA và UMAP.
- Giải thích dự đoán của mô hình bằng Grad-CAM.
- Phân tích mối liên hệ giữa chất lượng biểu diễn đặc trưng và hiệu quả phân lớp nhãn hiếm.

## 3. Tổng quan thực nghiệm

| Thành phần | Quy mô |
|---|---:|
| Bộ dữ liệu | 2 |
| Tổng số ảnh | 27.125 |
| Số nhãn trên mỗi bộ dữ liệu | 14 |
| Giai đoạn thực nghiệm | 2 |
| Nhóm hàm mất mát | 4 |
| Preset đầy đủ | 14 |
| Preset phân tích chính | 11 |
| Random seed | 5 |
| Checkpoint | 280 |
| Checkpoint đã đánh giá | 280 |
| File embedding | 220 |
| Vector đặc trưng | 483.670 |
| Số chiều đặc trưng | 1920 |
| Hình so sánh Grad-CAM | 292 |
| Heatmap Grad-CAM | 584 |
| Bảng CSV phân tích cuối | 32 |
| Biểu đồ phân tích cuối | 48 |

Toàn bộ checkpoint đã được đánh giá theo quy trình Evaluation chuẩn hóa. Các kết quả được tổng hợp và phân tích trên cùng tập dữ liệu, preset và random seed tương ứng.

## 4. Phương pháp nghiên cứu

### 4.1. Kiến trúc Backbone

DenseNet201 được sử dụng làm mạng trích xuất đặc trưng thị giác.

Ảnh đầu vào được xử lý và đưa qua Backbone để thu được biểu diễn đặc trưng 1920 chiều. Đầu phân loại dự đoán 14 nhãn bệnh lý trên mỗi bộ dữ liệu.

Bài toán được xây dựng theo hướng phân lớp đa nhãn, sử dụng hàm Sigmoid độc lập cho từng nhãn đầu ra.

### 4.2. Stage 1 — Classification Loss

Stage 1 khảo sát hiệu quả của các hàm mất mát phân loại trên DenseNet201.

| Hàm mất mát | Ký hiệu |
|---|---|
| Binary Cross-Entropy | BCE |
| Weighted Binary Cross-Entropy | WBCE |
| Focal Loss | Focal |
| Asymmetric Loss | ASL |

Hàm mục tiêu:

$$
\mathcal{L}_{Stage1}=\mathcal{L}_{cls}
$$

Stage 1 đóng vai trò đối chứng để đánh giá ảnh hưởng của các hàm mất mát và phương pháp học tương phản trong Stage 2.

### 4.3. Stage 2 — Momentum Supervised Contrastive Learning

Stage 2 kết hợp hàm mất mát phân loại với hàm mất mát tương phản đa nhãn sử dụng cơ chế động lượng.

Các thành phần chính:

- Query Encoder.
- Momentum Key Encoder.
- Classification Head.
- Projection Head.
- Exponential Moving Average (EMA).
- Feature Queue.
- Label Queue.
- Multi-label Contrastive Loss.

Trọng số Momentum Key Encoder được cập nhật theo cơ chế EMA:

$$
\theta_k \leftarrow m\theta_k+(1-m)\theta_q
$$

Hàm mục tiêu tổng hợp:

$$
\mathcal{L}_{Stage2}
=
\mathcal{L}_{cls}
+
\beta\mathcal{L}_{con}
$$

Trong đó:

- $\mathcal{L}_{cls}$ là hàm mất mát phân loại.
- $\mathcal{L}_{con}$ là hàm mất mát tương phản.
- $\beta$ là hệ số cân bằng giữa hai thành phần mất mát.
- $m$ là hệ số động lượng.
- $\theta_q$ và $\theta_k$ là tham số của Query Encoder và Key Encoder.

Stage 2 được xây dựng nhằm khảo sát khả năng cải thiện chất lượng biểu diễn đặc trưng thông qua học tương phản, đồng thời duy trì nhiệm vụ phân lớp đa nhãn.

### 4.4. Quy trình nghiên cứu tổng thể

```mermaid
flowchart TD
    A["VinDr-CXR và VinDr-PCXR"] --> B["Tiền xử lý dữ liệu"]
    B --> C["Train / Validation / Test"]

    C --> D["Stage 1: Classification Loss"]
    C --> E["Stage 2: Momentum SupCon"]

    D --> F["DenseNet201"]
    E --> G["Query Encoder và Momentum Encoder"]

    F --> H["Checkpoint Stage 1"]
    G --> I["Checkpoint Stage 2"]

    H --> J["Evaluation"]
    I --> J

    H --> K["Feature Extraction"]
    I --> K

    H --> L["Grad-CAM"]
    I --> L

    J --> M["Classification Analysis"]
    K --> N["Cosine Gap / PCA / UMAP"]
    L --> O["Explainability Analysis"]

    M --> P["Đánh giá Head / Medium / Tail"]
    N --> P
    O --> P

    P --> Q["Kiểm định thống kê và phân tích tương quan"]
    Q --> R["Kết quả và thảo luận"]
```

## 5. Bộ dữ liệu

### 5.1. VinDr-CXR

Bộ dữ liệu ảnh X-quang ngực với các nhãn bất thường lồng ngực.

Nguồn dữ liệu chính thức:

https://physionet.org/content/vindr-cxr/

### 5.2. VinDr-PCXR

Bộ dữ liệu ảnh X-quang ngực nhi khoa với các nhãn bệnh lý và bất thường lồng ngực ở trẻ em.

Nguồn dữ liệu chính thức:

https://physionet.org/content/vindr-pcxr/

### 5.3. Thống kê dữ liệu thực nghiệm

| Bộ dữ liệu | Train | Validation | Test | Tổng | Số nhãn |
|---|---:|---:|---:|---:|---:|
| VinDr-CXR | 13.500 | 1.500 | 3.000 | 18.000 | 14 |
| VinDr-PCXR | 6.955 | 773 | 1.397 | 9.125 | 14 |
| Tổng cộng | 20.455 | 2.273 | 4.397 | 27.125 | — |

Các tập Train, Validation và Test được giữ cố định trong toàn bộ quá trình thực nghiệm.

Dữ liệu ảnh X-quang không được phân phối trực tiếp trong repository. Người sử dụng cần tải dữ liệu từ nguồn chính thức và tuân thủ các điều khoản sử dụng tương ứng.

## 6. Phân tầng nhãn Head–Medium–Tail

Các nhãn được phân thành ba nhóm dựa trên số lượng mẫu dương tính trong tập Train.

| Nhóm | Điều kiện | Ý nghĩa |
|---|---|---|
| Head | N ≥ 500 | Nhãn phổ biến |
| Medium | 100 ≤ N < 500 | Nhãn có tần suất trung bình |
| Tail | N < 100 | Nhãn hiếm |

### Phân bố nhóm nhãn

| Bộ dữ liệu | Head | Medium | Tail | Tổng |
|---|---:|---:|---:|---:|
| VinDr-CXR | 5 | 7 | 2 | 14 |
| VinDr-PCXR | 1 | 4 | 9 | 14 |

Việc xác định nhóm nhãn chỉ sử dụng thống kê từ tập Train, không sử dụng thông tin của Validation hoặc Test.

## 7. Thiết kế thực nghiệm

### 7.1. Các cấu hình hàm mất mát

| Nhóm Loss | Preset |
|---|---|
| BCE | `bce` |
| WBCE | `wbce_w0`, `wbce_w1`, `wbce_w2`, `wbce_w3` |
| Focal | `focal_f0`, `focal_f1`, `focal_f2`, `focal_f3`, `focal_f4` |
| ASL | `asl_a0`, `asl_a1`, `asl_a2`, `asl_a3` |

Tổng cộng 14 preset được sử dụng trong quá trình huấn luyện và đánh giá.

### 7.2. Random seed

```text
7, 42, 132, 2024, 3407
```

Mỗi cấu hình được thực nghiệm trên năm random seed nhằm đánh giá độ ổn định của kết quả.

### 7.3. Quy mô thực nghiệm đầy đủ

```text
2 Dataset × 2 Stage × 14 Preset × 5 Seed
= 280 checkpoint
```

| Dataset | Stage 1 | Stage 2 | Tổng |
|---|---:|---:|---:|
| VinDr-CXR | 70 | 70 | 140 |
| VinDr-PCXR | 70 | 70 | 140 |
| Tổng | 140 | 140 | 280 |

### 7.4. Phạm vi phân tích chính

Ba preset đối chứng tương đương BCE theo thiết kế:

```text
wbce_w0
focal_f0
asl_a0
```

Các cấu hình này được giữ trong Evaluation đầy đủ nhưng không đưa vào phân tích so sánh chính.

Danh sách 11 preset chính:

```text
bce

wbce_w1
wbce_w2
wbce_w3

focal_f1
focal_f2
focal_f3
focal_f4

asl_a1
asl_a2
asl_a3
```

Quy mô phân tích chính:

```text
2 Dataset × 2 Stage × 11 Preset × 5 Seed
= 220 cấu hình
```

Tương ứng 110 cặp so sánh Stage 1 và Stage 2 theo cùng Dataset, Preset và Seed.

## 8. Cấu trúc repository

```text
Chest-Xray-Imbalance/
│
├── data/
│   └── processed/
│       ├── VinDr-CXR/
│       └── VinDr-PCXR/
│
├── notebooks/
│   ├── preprocessing_data_labels.ipynb
│   ├── analysis.ipynb
│   ├── feature_representation.ipynb
│   └── Grad_CAM.ipynb
│
├── src/
│   ├── data/
│   │   ├── dataset.py
│   │   ├── transforms.py
│   │   └── contrastive_dataset.py
│   │
│   ├── losses/
│   │   ├── losses.py
│   │   └── contrastive_loss.py
│   │
│   └── models/
│       └── builder.py
│
├── outputs/
│   ├── stage1/
│   ├── stage2/
│   ├── feature_representation/
│   ├── feature_analysis_verified/
│   ├── analysis/
│   └── analysis_final/
│
├── train_loss.py
├── train_supcon.py
├── evaluate_loss.py
├── evaluate_supcon.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

### Chức năng các thành phần

| Thành phần | Chức năng |
|---|---|
| `src/data/dataset.py` | Đọc dữ liệu ảnh và nhãn |
| `src/data/transforms.py` | Tiền xử lý và tăng cường dữ liệu |
| `src/data/contrastive_dataset.py` | Tạo các view phục vụ học tương phản |
| `src/losses/losses.py` | BCE, WBCE, Focal Loss và ASL |
| `src/losses/contrastive_loss.py` | Multi-label Momentum Contrastive Loss |
| `src/models/builder.py` | Xây dựng kiến trúc mô hình |
| `train_loss.py` | Huấn luyện Stage 1 |
| `train_supcon.py` | Huấn luyện Stage 2 |
| `evaluate_loss.py` | Đánh giá checkpoint Stage 1 |
| `evaluate_supcon.py` | Đánh giá checkpoint Stage 2 |
| `notebooks/` | Phân tích và trực quan hóa |
| `outputs/` | Checkpoint, embedding và kết quả thực nghiệm |

Các thư mục dữ liệu và kết quả thực nghiệm có dung lượng lớn được loại trừ khỏi Git bằng `.gitignore`.

## 9. Cài đặt môi trường

### 9.1. Clone repository

```bash
git clone https://github.com/NguyenThaiTuanDev/Chest-Xray-Imbalance.git

cd Chest-Xray-Imbalance
```

### 9.2. Tạo môi trường Conda

```bash
conda create -n chestxray python=3.11 -y

conda activate chestxray
```

### 9.3. Cài đặt PyTorch

Đối với CUDA 11.8:

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
```

Đối với CPU:

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
```

### 9.4. Cài đặt thư viện

```bash
python -m pip install -r requirements.txt
```

### 9.5. Kiểm tra môi trường

```bash
python --version

python -m pip check

python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

### 9.6. Đăng ký Jupyter Kernel

```bash
python -m ipykernel install --user --name chestxray --display-name "Python (chestxray)"
```

### 9.7. Môi trường tham chiếu

| Thành phần | Phiên bản |
|---|---|
| Python | 3.11.18 |
| PyTorch | 2.7.1+cu118 |
| Torchvision | 0.22.1+cu118 |
| CUDA Runtime | 11.8 |
| Albumentations | 2.0.8 |
| NumPy | 2.4.6 |
| Pandas | 3.1.1 |
| Scikit-learn | 1.9.1 |
| SciPy | 1.17.1 |
| Matplotlib | 3.11.2 |
| UMAP-learn | 0.6.0 |

Đây là môi trường tham chiếu được ghi nhận trên máy local và đã vượt qua các bước kiểm tra import, dependency và CLI.

## 10. Tiền xử lý dữ liệu

Notebook tiền xử lý:

```text
notebooks/preprocessing_data_labels.ipynb
```

Cấu trúc dữ liệu dự kiến:

```text
data/processed/
│
├── VinDr-CXR/
│   ├── train/
│   ├── test/
│   └── labels/
│       ├── train_split.csv
│       ├── val_split.csv
│       └── test_labels.csv
│
└── VinDr-PCXR/
    ├── train/
    ├── test/
    └── labels/
        ├── train_split.csv
        ├── val_split.csv
        └── test_labels.csv
```

Khi sử dụng checkpoint đã huấn luyện, cần giữ nguyên dữ liệu và các tập phân chia ban đầu.

Không thực hiện chia lại dữ liệu nếu mục tiêu là tái lập kết quả thực nghiệm hiện có.

## 11. Huấn luyện mô hình

### 11.1. Stage 1 — Classification Loss

```bash
python train_loss.py --help
```

Ví dụ huấn luyện trên VinDr-CXR:

```bash
python train_loss.py --dataset VinDr-CXR --seed 3407 --preset all --data-dir data/processed/VinDr-CXR --epochs 15 --batch-size 16 --device cuda
```

### 11.2. Stage 2 — Momentum SupCon

```bash
python train_supcon.py --help
```

Ví dụ:

```bash
python train_supcon.py --dataset VinDr-CXR --seed 3407 --preset all --data-dir data/processed/VinDr-CXR --epochs 15 --batch-size 16 --device cuda
```

Thay `VinDr-CXR` bằng `VinDr-PCXR` để thực nghiệm trên bộ dữ liệu nhi khoa.

Có thể thay `--preset all` bằng tên một preset cụ thể.

### 11.3. Cấu hình tham chiếu

| Tham số | Giá trị |
|---|---:|
| Backbone | DenseNet201 |
| Image Size | 512 × 512 |
| Feature Dimension | 1920 |
| Projection Dimension | 128 |
| Queue Size | 1024 |
| Momentum | 0.999 |
| Temperature | 0.07 |
| Contrastive Weight | 0.1 |
| Learning Rate | 1e-4 |
| Weight Decay | 1e-4 |
| Epochs | 15 |
| Batch Size tham chiếu | 16 |

Các lệnh và tham số trên mô tả pipeline huấn luyện đã chuẩn hóa.

Cấu hình huấn luyện lịch sử có thể khác về batch size, gradient accumulation hoặc thiết bị. Khi tái lập checkpoint cũ cần sử dụng thông tin thực nghiệm ban đầu tương ứng.

## 12. Tổ chức checkpoint

```text
outputs/
├── stage1/
│   └── checkpoints/
│       ├── VinDr-CXR/
│       │   ├── seed7/
│       │   ├── seed42/
│       │   ├── seed132/
│       │   ├── seed2024/
│       │   └── seed3407/
│       └── VinDr-PCXR/
│
└── stage2/
    └── checkpoints/
        ├── VinDr-CXR/
        └── VinDr-PCXR/
```

Ví dụ checkpoint:

```text
Stage 1:
best_bce_seed3407.pth
best_focal_f3_seed3407.pth
best_asl_a3_seed3407.pth

Stage 2:
best_bce_supcon_seed3407.pth
best_focal_f3_supcon_seed3407.pth
best_asl_a3_supcon_seed3407.pth
```

Checkpoint không được lưu trực tiếp trên GitHub.

Chỉ sử dụng checkpoint từ các nguồn đáng tin cậy.

## 13. Đánh giá mô hình

### 13.1. Quy trình Evaluation chuẩn hóa

1. Nạp checkpoint đã huấn luyện.
2. Áp dụng cùng quy trình tiền xử lý ảnh.
3. Thực hiện inference trên Validation bằng FP32.
4. Xác định threshold cho từng nhãn từ Validation.
5. Cố định threshold.
6. Thực hiện inference trên Test.
7. Tính các chỉ số đánh giá.
8. Xuất kết quả theo cấu hình và theo từng nhãn.

Không sử dụng nhãn Test để tối ưu threshold.

### 13.2. Evaluation Stage 1

```bash
python evaluate_loss.py --data-root data/processed --checkpoints-root outputs/stage1/checkpoints --output-dir outputs/stage1/csv --datasets VinDr-CXR VinDr-PCXR --seeds 7 42 132 2024 3407 --device cuda --batch-size 16 --num-workers 0 --expected-models 14 --strict-coverage --output-prefix eval_ --flow both
```

### 13.3. Evaluation Stage 2

```bash
python evaluate_supcon.py --data-root data/processed --checkpoints-root outputs/stage2/checkpoints --output-dir outputs/stage2/csv --datasets VinDr-CXR VinDr-PCXR --seeds 7 42 132 2024 3407 --device cuda --batch-size 16 --num-workers 0 --expected-models 14 --strict-coverage --output-prefix eval_ --flow both --allow-incomplete --trusted-checkpoints
```

Tham số `--allow-incomplete` được sử dụng với checkpoint lịch sử thiếu metadata xác nhận quá trình huấn luyện đã hoàn thành.

Tham số này không đồng nghĩa với việc xác nhận checkpoint đã được huấn luyện đủ số epoch.

Chỉ sử dụng `--trusted-checkpoints` với checkpoint đáng tin cậy.

### 13.4. Chỉ số đánh giá

- Mean Average Precision (mAP).
- Macro AUROC.
- Macro Precision.
- Macro Recall.
- Macro F1-score.
- Micro F1-score.
- Balanced Accuracy.
- Per-class Average Precision.
- Hiệu quả theo nhóm Head–Medium–Tail.
- Mean và Standard Deviation qua năm seed.

Các nhãn không đủ điều kiện tính metric được xử lý riêng. Không tự động thay các metric không xác định bằng 0.

### 13.5. File kết quả Evaluation

Mỗi Stage xuất năm file CSV:

```text
eval_all_runs.csv
eval_per_class.csv
eval_per_class_mean_std.csv
eval_summary_mean_std.csv
eval_thresholds_validation.csv
```

| File | Stage 1 | Stage 2 |
|---|---:|---:|
| `eval_all_runs.csv` | 140 | 140 |
| `eval_per_class.csv` | 1.960 | 1.960 |
| `eval_per_class_mean_std.csv` | 392 | 392 |
| `eval_summary_mean_std.csv` | 28 | 28 |
| `eval_thresholds_validation.csv` | 1.960 | 1.960 |

Thư mục đầu ra:

```text
outputs/stage1/csv/
outputs/stage2/csv/
```

## 14. Kết quả phân lớp

Các kết quả dưới đây được tổng hợp trên 11 preset chính và năm random seed.

Tất cả giá trị trong bảng được biểu diễn theo phần trăm. Chênh lệch được tính bằng điểm phần trăm giữa Stage 2 và Stage 1.

### 14.1. VinDr-CXR

| Chỉ số | Stage 1 (%) | Stage 2 (%) | Δ (đpt) |
|---|---:|---:|---:|
| mAP | 38,51 | 37,45 | -1,06 |
| Macro AUROC | 86,76 | 87,52 | +0,77 |
| Macro F1 | 31,05 | 33,24 | +2,19 |
| Micro F1 | 37,66 | 39,24 | +1,58 |
| Macro Precision | 53,65 | 47,93 | -5,72 |
| Macro Recall | 26,01 | 29,70 | +3,69 |
| Balanced Accuracy | 62,26 | 63,87 | +1,61 |

Momentum SupCon ghi nhận mức tăng trung bình của Macro AUROC, Macro F1, Micro F1, Macro Recall và Balanced Accuracy.

Tuy nhiên, mAP và Macro Precision giảm so với Stage 1.

### 14.2. VinDr-PCXR

| Chỉ số | Stage 1 (%) | Stage 2 (%) | Δ (đpt) |
|---|---:|---:|---:|
| mAP | 18,46 | 17,51 | -0,95 |
| Macro AUROC | 77,22 | 76,22 | -1,00 |
| Macro F1 | 15,64 | 15,98 | +0,34 |
| Micro F1 | 11,44 | 12,23 | +0,79 |
| Macro Precision | 13,04 | 13,96 | +0,92 |
| Macro Recall | 45,02 | 44,34 | -0,68 |
| Balanced Accuracy | 63,58 | 64,06 | +0,48 |

Momentum SupCon ghi nhận mức tăng nhẹ của các chỉ số F1, Macro Precision và Balanced Accuracy.

Kết quả không đồng nhất giữa các metric, đặc biệt mAP, Macro AUROC và Macro Recall có xu hướng giảm.

### 14.3. Các cấu hình có mAP trung bình cao nhất

| Dataset | Stage | Preset | mAP Mean ± Std (%) |
|---|---|---|---:|
| VinDr-CXR | Stage 1 | `focal_f3` | 39,309 ± 1,678 |
| VinDr-CXR | Stage 2 | `wbce_w1_supcon` | 40,894 ± 1,042 |
| VinDr-PCXR | Stage 1 | `wbce_w1` | 21,344 ± 4,227 |
| VinDr-PCXR | Stage 2 | `asl_a3_supcon` | 20,054 ± 3,245 |

### 14.4. Các cấu hình có Macro F1 trung bình cao nhất

| Dataset | Stage | Preset | Macro F1 Mean ± Std (%) |
|---|---|---|---:|
| VinDr-CXR | Stage 1 | `asl_a1` | 32,227 ± 3,464 |
| VinDr-CXR | Stage 2 | `wbce_w2_supcon` | 35,077 ± 0,823 |
| VinDr-PCXR | Stage 1 | `wbce_w2` | 18,234 ± 4,234 |
| VinDr-PCXR | Stage 2 | `wbce_w3_supcon` | 18,083 ± 2,413 |

Các bảng xếp hạng trên mang tính mô tả kết quả Test, không được xem là quy trình lựa chọn mô hình tối ưu độc lập dựa trên Validation.

## 15. Kết quả theo nhóm Head–Medium–Tail

### 15.1. VinDr-CXR

| Nhóm | mAP S1 (%) | mAP S2 (%) | F1 S1 (%) | F1 S2 (%) |
|---|---:|---:|---:|---:|
| Head | 55,06 | 54,36 | 51,30 | 52,13 |
| Medium | 29,72 | 29,21 | 21,08 | 24,31 |
| Tail | 27,91 | 24,00 | 15,29 | 17,26 |

Stage 2 cải thiện F1 trung bình trên cả ba nhóm nhãn.

Riêng nhóm Tail:

- Macro F1 tăng 1,97 điểm phần trăm.
- mAP giảm 3,91 điểm phần trăm.

### 15.2. VinDr-PCXR

| Nhóm | mAP S1 (%) | mAP S2 (%) | F1 S1 (%) | F1 S2 (%) |
|---|---:|---:|---:|---:|
| Head | 25,86 | 27,53 | 29,80 | 31,09 |
| Medium | 18,59 | 19,11 | 22,06 | 23,01 |
| Tail | 16,87 | 14,23 | 7,68 | 7,34 |

Stage 2 ghi nhận mức tăng mAP và F1 ở nhóm Head và Medium.

Riêng nhóm Tail:

- Macro F1 giảm 0,34 điểm phần trăm.
- mAP giảm 2,64 điểm phần trăm.

### 15.3. Tổng hợp hiệu quả phân lớp nhãn hiếm

| Dataset | ΔTail mAP (đpt) | ΔTail F1 (đpt) |
|---|---:|---:|
| VinDr-CXR | -3,91 | +1,97 |
| VinDr-PCXR | -2,64 | -0,34 |

Kết quả cho thấy Momentum SupCon chưa cải thiện đồng nhất hiệu quả phân lớp nhãn hiếm trên cả hai bộ dữ liệu.

Mức tăng F1 của nhóm Tail trên VinDr-CXR là kết quả tích cực ở mức mô tả, nhưng chưa đủ để khẳng định phương pháp vượt trội về mọi chỉ số đánh giá.

## 16. Phân tích biểu diễn đặc trưng

Notebook:

```text
notebooks/feature_representation.ipynb
```

### 16.1. Quy mô embedding

| Dataset | File NPZ | Số ảnh Test | Số chiều |
|---|---:|---:|---:|
| VinDr-CXR | 110 | 3.000 | 1920 |
| VinDr-PCXR | 110 | 1.397 | 1920 |
| Tổng | 220 | — | — |

Tổng số vector đặc trưng:

```text
VinDr-CXR  : 330.000
VinDr-PCXR : 153.670
Tổng       : 483.670
```

Các embedding được lưu dưới định dạng NPZ để tái sử dụng mà không cần thực hiện inference lại.

### 16.2. Phương pháp phân tích

- Intra-class Cosine Similarity.
- Inter-class Cosine Similarity.
- Cosine Gap.
- Phân tích Head–Medium–Tail.
- Phân tích chênh lệch ghép cặp.
- PCA.
- Cumulative Explained Variance.
- UMAP.
- Boxplot.
- Heatmap theo nhãn và preset.
- Wilcoxon Signed-Rank Test.
- Holm Correction.

### 16.3. Cosine Gap

Cosine Gap được sử dụng để đánh giá khả năng phân tách tương đối của đặc trưng:

$$
G_c=S_{\mathrm{intra},c}-S_{\mathrm{inter},c}
$$

Chênh lệch giữa Stage 2 và Stage 1:

$$
\Delta G_c=G_c^{(2)}-G_c^{(1)}
$$

Giá trị dương thể hiện sự cải thiện tương đối theo phép đo Cosine Gap.

### 16.4. Kết quả Cosine Gap

| Dataset | Nhóm | Stage 1 | Stage 2 | ΔGap |
|---|---|---:|---:|---:|
| CXR | Overall | 0,043820 | 0,087428 | +0,043608 |
| CXR | Head | 0,054706 | 0,097376 | +0,042670 |
| CXR | Medium | 0,033302 | 0,075901 | +0,042599 |
| CXR | Tail | 0,053421 | 0,102903 | +0,049482 |
| PCXR | Overall | 0,036953 | 0,081368 | +0,044415 |
| PCXR | Head | 0,003280 | 0,014804 | +0,011524 |
| PCXR | Medium | 0,002949 | 0,014140 | +0,011191 |
| PCXR | Tail | 0,121798 | 0,249106 | +0,127308 |

Trong 110 cặp cấu hình thực nghiệm:

- 106/110 cặp cải thiện Overall Cosine Gap.
- 104/110 cặp cải thiện Tail Cosine Gap.
- 34/110 cặp cải thiện mAP.
- 70/110 cặp cải thiện Macro F1.
- 72/110 cặp cải thiện Balanced Accuracy.

Momentum SupCon có xu hướng cải thiện khả năng phân tách tương đối của biểu diễn đặc trưng.

Tuy nhiên, mức cải thiện Cosine Gap không chuyển hóa đồng nhất thành mức cải thiện hiệu quả phân lớp.

### 16.5. Độ bao phủ nhãn

| Nội dung | CXR | PCXR |
|---|---:|---:|
| Tổng số nhãn | 14 | 14 |
| Nhãn có AP hợp lệ | 14 | 10 |
| Nhãn có Cosine Gap hợp lệ | 14 | 7 |
| Tổng số nhãn Tail | 2 | 9 |
| Nhãn Tail có AP hợp lệ | 2 | 5 |
| Nhãn Tail có Cosine Gap hợp lệ | 2 | 2 |

Phạm vi nhãn hợp lệ của Classification và Feature Representation không hoàn toàn giống nhau.

Do đó, không thể mặc định kết quả Cosine Gap nhóm Tail đại diện cho toàn bộ nhóm nhãn hiếm trên VinDr-PCXR.

### 16.6. PCA và UMAP

PCA và UMAP được sử dụng để trực quan hóa cấu trúc không gian đặc trưng.

Các biểu đồ được sử dụng để khảo sát:

- Phân bố embedding.
- Khả năng phân tách tương đối giữa các nhãn.
- Sự thay đổi biểu diễn đặc trưng giữa hai Stage.
- Mức độ chồng lấn giữa các nhóm nhãn.

Các phép chiếu được fit độc lập không có cùng hệ tọa độ, vì vậy không sử dụng vị trí tuyệt đối của các điểm để so sánh trực tiếp giữa hai Stage.

### 16.7. Thư mục kết quả

```text
outputs/feature_representation/
outputs/feature_analysis_verified/
```

## 17. Phân tích tương quan Feature–Classification

Phân tích sử dụng các cấu hình ghép cặp theo Dataset, Preset, Seed và phạm vi nhãn hợp lệ tương ứng.

Hệ số tương quan Spearman được sử dụng để đánh giá mối liên hệ giữa sự thay đổi Cosine Gap và sự thay đổi các chỉ số phân lớp.

### Kết quả tương quan Spearman

| Dataset | Nhóm | ΔGap–ΔAP | ΔGap–ΔF1 | ΔGap–ΔAUROC |
|---|---|---:|---:|---:|
| CXR | Overall | -0,003 | -0,095 | +0,332 |
| CXR | Head | +0,409 | +0,214 | +0,529 |
| CXR | Medium | -0,170 | +0,029 | +0,225 |
| CXR | Tail | -0,043 | -0,152 | +0,336 |
| PCXR | Overall | +0,105 | +0,088 | +0,287 |
| PCXR | Head | +0,018 | -0,016 | +0,164 |
| PCXR | Medium | -0,100 | +0,223 | +0,006 |
| PCXR | Tail | -0,010 | +0,024 | +0,025 |

Tương quan giữa ΔCosine Gap và ΔAP của nhóm Tail gần 0 trên cả hai bộ dữ liệu.

Kết quả chưa cho thấy mối liên hệ đơn điệu rõ ràng giữa mức cải thiện khả năng phân tách đặc trưng và mức cải thiện AP của nhóm nhãn hiếm.

Các hệ số tương quan được sử dụng với mục đích mô tả. Các cấu hình có chung preset và seed không được mặc định là những quan sát độc lập hoàn toàn.

## 18. Giải thích mô hình bằng Grad-CAM

Notebook:

```text
notebooks/Grad_CAM.ipynb
```

Grad-CAM được sử dụng để trực quan hóa các vùng ảnh đóng góp vào logit của nhãn mục tiêu.

Hai Stage được so sánh trên cùng ảnh, cùng nhãn, cùng seed và preset tương ứng.

### 18.1. Cấu hình đại diện

```text
Seed: 3407

Presets:
bce
wbce_w1
focal_f3
asl_a3
```

Bốn preset được chọn để đại diện cho bốn nhóm hàm mất mát, không mặc định là các cấu hình tốt nhất trên Test.

### 18.2. Quy mô Grad-CAM

| Thành phần | Số lượng |
|---|---:|
| Hình so sánh ban đầu | 248 |
| Hình bổ sung PCXR | 44 |
| Tổng hình so sánh | 292 |
| Tổng heatmap | 584 |
| Trường hợp ảnh–nhãn | 73 |

Hai nhãn hiếm được bổ sung trên VinDr-PCXR:

- Hyaline membrane disease.
- Situs inversus.

### 18.3. Phân tích xác suất

Chênh lệch xác suất:

$$
\Delta p=p_{\mathrm{Stage2}}-p_{\mathrm{Stage1}}
$$

Phân tích được thực hiện theo:

- Dataset.
- Head–Medium–Tail.
- Preset.
- Nhãn mục tiêu.
- Ground truth.

Chênh lệch xác suất mang tính mô tả và không được sử dụng thay thế cho Accuracy hoặc các metric trên toàn bộ Test.

### 18.4. Phân tích Validation Threshold

Threshold được lấy từ kết quả Evaluation của từng cấu hình và từng nhãn.

Các dự đoán được phân thành:

- True Positive (TP).
- True Negative (TN).
- False Positive (FP).
- False Negative (FN).

Kết quả thay đổi dự đoán:

| Trạng thái | CXR | PCXR | Tổng |
|---|---:|---:|---:|
| Cả hai Stage đúng | 80 | 83 | 163 |
| Cả hai Stage sai | 51 | 35 | 86 |
| Stage 1 sai → Stage 2 đúng | 7 | 16 | 23 |
| Stage 1 đúng → Stage 2 sai | 6 | 14 | 20 |
| Tổng | 144 | 148 | 292 |

Kết quả được tính trên tập mẫu Grad-CAM đã lựa chọn, không đại diện cho hiệu quả phân lớp của toàn bộ Test.

### 18.5. Kết quả đầu ra

```text
outputs/analysis/gradcam_standardized/
outputs/analysis/gradcam_standardized/final/
```

Các bảng phân tích threshold:

```text
gradcam_thresholded_predictions.csv
gradcam_thresholded_pairs.csv
gradcam_confusion_counts.csv
gradcam_prediction_transitions.csv
```

Grad-CAM được sử dụng như công cụ giải thích định tính. Nghiên cứu chưa xác thực khả năng định vị tổn thương bằng annotation định vị chuyên biệt.

## 19. Kiểm định thống kê

Phép kiểm định Wilcoxon Signed-Rank được sử dụng để so sánh các kết quả ghép cặp Stage 1 và Stage 2.

Hiệu chỉnh Holm được sử dụng để kiểm soát sai số do thực hiện nhiều phép kiểm định.

| Nội dung | Kết quả |
|---|---:|
| Random seed trên mỗi preset | 5 |
| Tổng phép kiểm định Classification | 550 |
| p-value nhỏ nhất trước hiệu chỉnh | 0,0625 |
| p-value nhỏ nhất sau Holm | 0,6875 |
| Mức ý nghĩa | 0,05 |
| Số kết quả có ý nghĩa thống kê | 0 |

Chưa đủ bằng chứng thống kê để khẳng định Stage 2 vượt trội hơn Stage 1.

Với năm cặp seed, kiểm định Wilcoxon hai phía chính xác có công suất thống kê hạn chế. Các mức tăng hoặc giảm quan sát được cần được diễn giải cùng độ biến thiên và giới hạn thiết kế thực nghiệm.

## 20. Tổng hợp phân tích cuối cùng

Notebook:

```text
notebooks/analysis.ipynb
```

Notebook sử dụng trực tiếp kết quả CSV Evaluation, Feature Representation và Grad-CAM để thực hiện:

- Kiểm toán dữ liệu thực nghiệm.
- Thống kê phân bố nhãn.
- Phân tích hiệu quả Classification.
- So sánh bốn nhóm Loss.
- So sánh 11 preset chính.
- Phân tích Head–Medium–Tail.
- So sánh ghép cặp Stage 1 và Stage 2.
- Phân tích từng nhãn.
- Kiểm định Wilcoxon và Holm.
- Phân tích tương quan Feature–Classification.
- Phân tích TP/TN/FP/FN trên tập Grad-CAM.
- Xuất bảng biểu phục vụ báo cáo khóa luận.

### Kết quả đầu ra

```text
outputs/analysis_final/
├── tables/
├── figures/
└── statistics/
```

| Loại kết quả | Số lượng |
|---|---:|
| Bảng CSV | 32 |
| Biểu đồ PNG | 48 |
| Tổng | 80 |

Notebook phân tích cuối không yêu cầu huấn luyện lại mô hình hoặc trích xuất lại embedding.

## 21. Hướng dẫn tái lập kết quả

### Bước 1. Chuẩn bị môi trường

Cài đặt Python, PyTorch và các thư viện trong `requirements.txt`.

### Bước 2. Chuẩn bị dữ liệu

Tải dữ liệu từ nguồn chính thức và thực hiện quy trình tiền xử lý tương ứng.

Nếu sử dụng checkpoint cũ, cần giữ nguyên các tập phân chia ban đầu.

### Bước 3. Huấn luyện hoặc chuẩn bị checkpoint

Sử dụng:

```text
train_loss.py
train_supcon.py
```

Nếu đã có đủ checkpoint, có thể bỏ qua quá trình huấn luyện.

### Bước 4. Evaluation

Sử dụng:

```text
evaluate_loss.py
evaluate_supcon.py
```

Kết quả được lưu tại:

```text
outputs/stage1/csv/
outputs/stage2/csv/
```

### Bước 5. Feature Representation

Chạy:

```text
notebooks/feature_representation.ipynb
```

Có thể tái sử dụng 220 embedding đã tạo nếu còn đầy đủ dữ liệu đầu vào.

### Bước 6. Grad-CAM

Chạy:

```text
notebooks/Grad_CAM.ipynb
```

Có thể tái sử dụng hình ảnh và bảng xác suất đã tạo.

### Bước 7. Phân tích cuối

Chạy:

```text
notebooks/analysis.ipynb
```

Các nguồn dữ liệu chính:

```text
outputs/stage1/csv/
outputs/stage2/csv/

outputs/feature_analysis_verified/verified_per_class.csv

outputs/analysis/gradcam_standardized/final/tables/sample_predictions.csv

data/processed/VinDr-CXR/labels/
data/processed/VinDr-PCXR/labels/
```

Kết quả cuối được xuất vào:

```text
outputs/analysis_final/
```

## 22. Kiểm tra source code

Kiểm tra cú pháp:

```bash
python -m compileall src
```

Kiểm tra khả năng khởi tạo các script:

```bash
python train_loss.py --help

python train_supcon.py --help

python evaluate_loss.py --help

python evaluate_supcon.py --help
```

Kiểm tra môi trường:

```bash
python -m pip check
```

Các module chính đã vượt qua kiểm tra compile, import và CLI trên môi trường local.

Các kiểm tra này không thay thế cho kiểm thử huấn luyện end-to-end.

## 23. Các phát hiện chính

### 23.1. Chất lượng biểu diễn đặc trưng

Momentum SupCon có xu hướng cải thiện Cosine Gap trên cả VinDr-CXR và VinDr-PCXR.

Mức tăng được ghi nhận trên 106/110 cặp cấu hình đối với Overall Cosine Gap và 104/110 cặp đối với Tail Cosine Gap.

### 23.2. Hiệu quả phân lớp

Momentum SupCon cải thiện trung bình một số chỉ số phụ thuộc threshold, đặc biệt Macro F1 và Balanced Accuracy.

Tuy nhiên, mAP trung bình giảm trên cả hai bộ dữ liệu.

### 23.3. Hiệu quả phân lớp nhãn hiếm

Trên VinDr-CXR, F1 nhóm Tail tăng 1,97 điểm phần trăm.

Trên VinDr-PCXR, F1 nhóm Tail giảm 0,34 điểm phần trăm.

mAP nhóm Tail giảm trên cả hai bộ dữ liệu.

Do đó, chưa thể khẳng định Momentum SupCon cải thiện đồng nhất hiệu quả phân lớp nhãn hiếm.

### 23.4. Mối liên hệ giữa Feature và Classification

Các hệ số tương quan Spearman giữa ΔCosine Gap và ΔAP nhóm Tail đều gần 0.

Sự cải thiện khả năng phân tách đặc trưng không đảm bảo hiệu quả phân lớp tăng tương ứng.

### 23.5. Ý nghĩa thống kê

Không có kết quả Classification nào đạt mức ý nghĩa thống kê 0,05 sau hiệu chỉnh Holm.

Các kết quả cải thiện được trình bày dưới dạng xu hướng và thống kê mô tả.

## 24. Hạn chế của nghiên cứu

- Một số nhãn hiếm có rất ít mẫu dương tính trên Test.
- Không phải tất cả nhãn đều đủ điều kiện tính AP, AUROC hoặc Cosine Gap.
- Phạm vi nhãn hợp lệ giữa Classification và Feature Representation khác nhau.
- Cải thiện biểu diễn đặc trưng không đảm bảo cải thiện tất cả metric phân lớp.
- Số lượng random seed còn hạn chế đối với kiểm định thống kê.
- PCA và UMAP chủ yếu phục vụ trực quan hóa.
- Các phép chiếu được fit độc lập không có cùng hệ tọa độ.
- Grad-CAM chưa được đánh giá định lượng bằng annotation định vị tổn thương.
- Khả năng mô hình khai thác các đặc trưng không mong muốn cần được kiểm chứng thêm.
- Chưa đánh giá khả năng tổng quát hóa trên bộ dữ liệu độc lập ngoài hai bộ dữ liệu nghiên cứu.
- Metadata huấn luyện lịch sử không đầy đủ để xác nhận số epoch của từng checkpoint.

## 25. Hướng phát triển

- Nghiên cứu phương pháp cân bằng nhãn trong hàm mất mát tương phản.
- Xây dựng chiến lược sampling phù hợp với nhãn hiếm.
- Khảo sát thêm Temperature, Queue Size và Contrastive Weight.
- Tăng số lượng seed thực nghiệm.
- Phân tích độ hiệu chỉnh xác suất dự đoán.
- Đánh giá khả năng tổng quát hóa trên các bộ dữ liệu độc lập.
- Đánh giá định lượng khả năng định vị bằng Grad-CAM.
- Nghiên cứu các kiến trúc Backbone khác.

## 26. Tiến độ thực nghiệm

- [x] Tiền xử lý VinDr-CXR.
- [x] Tiền xử lý VinDr-PCXR.
- [x] Phân tầng Head–Medium–Tail.
- [x] Huấn luyện Stage 1.
- [x] Huấn luyện Stage 2.
- [x] Thu thập 280 checkpoint.
- [x] Evaluation chuẩn hóa 280 checkpoint.
- [x] Kiểm toán và tổng hợp CSV Evaluation.
- [x] Trích xuất 220 embedding.
- [x] Kiểm toán embedding.
- [x] Phân tích Cosine Similarity.
- [x] Phân tích Cosine Gap.
- [x] PCA và Explained Variance.
- [x] UMAP.
- [x] Phân tích Classification.
- [x] Phân tích Head–Medium–Tail.
- [x] Phân tích từng nhãn.
- [x] Kiểm định Wilcoxon.
- [x] Hiệu chỉnh Holm.
- [x] Trực quan hóa Grad-CAM.
- [x] Phân tích xác suất Grad-CAM.
- [x] Áp dụng Validation Threshold.
- [x] Phân tích TP/TN/FP/FN.
- [x] Tương quan Feature–Classification.
- [x] Tổng hợp 32 bảng CSV và 48 biểu đồ.
- [x] Chuẩn hóa source code.
- [x] Kiểm tra compile, import và CLI.
- [x] Tổng hợp kết quả thực nghiệm.
- [ ] Hoàn thiện báo cáo khóa luận.

## 27. Kết luận

Nghiên cứu đã xây dựng quy trình thực nghiệm kết hợp các hàm mất mát phân loại và Momentum Supervised Contrastive Learning trên hai bộ dữ liệu ảnh X-quang ngực mất cân bằng.

Kết quả cho thấy phương pháp học tương phản có xu hướng cải thiện khả năng phân tách tương đối của đặc trưng thị giác và một số chỉ số phân lớp phụ thuộc threshold.

Tuy nhiên, sự cải thiện biểu diễn đặc trưng không chuyển hóa đồng nhất thành hiệu quả phân lớp nhãn hiếm. Kết quả thực nghiệm phụ thuộc vào bộ dữ liệu, hàm mất mát và chỉ số đánh giá được lựa chọn.

Những phát hiện này cung cấp cơ sở để tiếp tục nghiên cứu các phương pháp học biểu diễn có khả năng xử lý trực tiếp sự mất cân bằng nhãn trong dữ liệu ảnh y tế.

## 28. Tài liệu tham khảo

1. Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017). Densely Connected Convolutional Networks. CVPR.

   https://arxiv.org/abs/1608.06993

2. Lin, T. Y., et al. (2017). Focal Loss for Dense Object Detection. ICCV.

   https://arxiv.org/abs/1708.02002

3. Ridnik, T., et al. (2021). Asymmetric Loss for Multi-Label Classification. ICCV.

   https://arxiv.org/abs/2009.14119

4. He, K., Fan, H., Wu, Y., Xie, S., & Girshick, R. (2020). Momentum Contrast for Unsupervised Visual Representation Learning. CVPR.

   https://arxiv.org/abs/1911.05722

5. Khosla, P., et al. (2020). Supervised Contrastive Learning. NeurIPS.

   https://arxiv.org/abs/2004.11362

6. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. ICCV.

   https://arxiv.org/abs/1610.02391

7. McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction.

   https://arxiv.org/abs/1802.03426

8. VinDr-CXR Dataset.

   https://physionet.org/content/vindr-cxr/

9. VinDr-PCXR Dataset.

   https://physionet.org/content/vindr-pcxr/

## 29. Lời cảm ơn

Nghiên cứu được thực hiện trong khuôn khổ khóa luận tốt nghiệp tại Khoa Kỹ thuật và Công nghệ, Đại học Huế.

Xin chân thành cảm ơn TS. Hồ Quốc Dũng đã hướng dẫn, hỗ trợ và đóng góp ý kiến trong suốt quá trình thực hiện nghiên cứu.

Xin cảm ơn nhóm nghiên cứu VinDr đã cung cấp các bộ dữ liệu ảnh X-quang, cùng cộng đồng mã nguồn mở đã phát triển các công cụ phục vụ quá trình thực nghiệm.

## 30. Thông tin sử dụng

Repository được phát triển nhằm phục vụ mục đích nghiên cứu và học thuật.

Các mô hình không được xem là công cụ chẩn đoán lâm sàng và không thay thế cho đánh giá chuyên môn của bác sĩ.

Việc sử dụng dữ liệu phải tuân thủ các điều khoản của nhà cung cấp dữ liệu tương ứng.

---

**Sinh viên thực hiện:** Nguyễn Thái Tuấn

**Giảng viên hướng dẫn:** TS. Hồ Quốc Dũng

**Đơn vị:** Khoa Kỹ thuật và Công nghệ – Đại học Huế

**Bộ môn:** Khoa học dữ liệu

**Năm thực hiện:** 2026

**Repository:** https://github.com/NguyenThaiTuanDev/Chest-Xray-Imbalance
