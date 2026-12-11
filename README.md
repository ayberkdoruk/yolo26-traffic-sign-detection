<div align="center">

# 🚦 YOLO26 Traffic Sign Detection

**Real-time 25-class Turkish traffic sign & signal detection trained with YOLO26s for autonomous driving perception.**

[![Model](https://img.shields.io/badge/Model-YOLO26s-0ea5e9?style=for-the-badge)](weights/best.pt)
[![mAP@50](https://img.shields.io/badge/mAP%4050-98.40%25-22c55e?style=for-the-badge)](results/results.csv)
[![mAP@50-95](https://img.shields.io/badge/mAP%4050--95-95.28%25-16a34a?style=for-the-badge)](results/results.csv)
[![Classes](https://img.shields.io/badge/Classes-25-f59e0b?style=for-the-badge)](#supported-classes-25)
[![License](https://img.shields.io/badge/License-MIT-6366f1?style=for-the-badge)](LICENSE)

[English](#overview) · [🇹🇷 Türkçe](#-türkçe-dokümantasyon)

</div>

---

## Overview

This repository contains a **YOLO26s** object detection model trained to detect **25 Turkish traffic signs, traffic lights, and track markers** for autonomous vehicle perception (developed for **BEUN OVAT** / **Teknofest Robotaksi**).

The model is trained for 100 epochs at `640×640` resolution using mixed precision (`AMP`), achieving **98.40% mAP@50** and **95.28% mAP@50-95** on validation data with high precision across real-world street and competition track environments.

---

## Sample Validation Predictions

<div align="center">
  <img src="results/val_batch0_pred.jpg" alt="Validation Batch 0 Predictions" width="100%">
  <br>
  <sub>Validation predictions on street and Teknofest track scenes (confidence scores 0.9–1.0).</sub>
</div>

---

## Performance Metrics

Metrics recorded across 100 training epochs (full log in [`results/results.csv`](results/results.csv)):

| Metric | Best Value | Epoch | Final (Epoch 100) |
| :--- | :---: | :---: | :---: |
| **mAP@50 (B)** | **98.40%** (`0.98398`) | 44 | 97.03% (`0.97034`) |
| **mAP@50-95 (B)** | **95.28%** (`0.95278`) | 44 | 94.29% (`0.94289`) |
| **Precision (B)** | **99.02%** (`0.99024`) | 91 | 98.82% (`0.98822`) |
| **Recall (B)** | **96.42%** (`0.96420`) | 17 | 94.98% (`0.94976`) |
| **Weights Size** | `20.3 MB` (`weights/best.pt`) | — | — |

### Training Curves & Evaluation Plots

<div align="center">
  <img src="results/results.png" alt="Training and Validation Curves" width="100%">
</div>

<details>
<summary><strong>View Confusion Matrix & Precision-Recall / F1 Curves</strong></summary>

<br>

| Confusion Matrix (Normalized) | F1-Confidence Curve |
| :---: | :---: |
| ![Normalized Confusion Matrix](results/confusion_matrix_normalized.png) | ![F1 Curve](results/BoxF1_curve.png) |

| Precision-Recall Curve | Validation Batch 1 |
| :---: | :---: |
| ![PR Curve](results/BoxPR_curve.png) | ![Validation Batch 1](results/val_batch1_pred.jpg) |

</details>

---

## Supported Classes (25)

| # | Class Name | Description (EN) | Açıklama (TR) |
| :-: | :--- | :--- | :--- |
| 1 | `dur` | Stop | Dur |
| 2 | `durak` | Bus / Station Stop | Durak |
| 3 | `engelli_park` | Disabled Parking | Engelli Park Yeri |
| 4 | `ileri_ve_sag` | Straight and Right | İleri ve Sağa Mecburi Yön |
| 5 | `ileri_ve_sol` | Straight and Left | İleri ve Sola Mecburi Yön |
| 6 | `kavsak` | Roundabout | Ada Etrafında Dönünüz / Kavşak |
| 7 | `kirmizi_isik` | Red Traffic Light | Kırmızı Işık |
| 8 | `park` | Parking | Park Yeri |
| 9 | `parkedilemez` | No Parking | Park Edilemez |
| 10 | `parknot` | No Parking (Variant) | Park Yasak |
| 11 | `sag` | Keep Right / Right | Sağ |
| 12 | `sagadon` | Turn Right | Sağa Mecburi Yön |
| 13 | `sagnot` | No Right Turn | Sağa Dönülmez |
| 14 | `sol` | Keep Left / Left | Sol |
| 15 | `soladon` | Turn Left | Sola Mecburi Yön |
| 16 | `solnot` | No Left Turn | Sola Dönülmez |
| 17 | `tasitgiremez` | No Entry for Vehicles | Taşıt Giremez |
| 18 | `yayagecidi` | Pedestrian Crossing | Yaya Geçidi |
| 19 | `yesil_isik` | Green Traffic Light | Yeşil Işık |
| 20 | `zduba` | Traffic Cone / Bollard | Duba |
| 21 | `zikiyon` | Two-Way Traffic | İki Yönlü Trafik |
| 22 | `zileri` | Straight Ahead | İleri Mecburi Yön |
| 23 | `zilerivemelih` | Track Custom Direction Sign | Pist Özel Yön Tabelası |
| 24 | `zsagcapraz` | Right Diagonal | Sağ Çapraz |
| 25 | `ztunel` | Tunnel | Tünel |

---

## Training Configuration

Exact hyperparameters are preserved in [`configs/args.yaml`](configs/args.yaml):

| Parameter | Value |
| :--- | :--- |
| Base Architecture | `yolo26s.pt` (pretrained) |
| Image Size | `640 × 640` |
| Epochs | `100` |
| Batch Size | `48` |
| Mixed Precision (`amp`) | `True` |
| Optimizer / LR | `auto` · `lr0=0.01`, `lrf=0.01`, `weight_decay=0.0005` |
| Augmentations | `mosaic=1.0` (`close_mosaic=10`), `randaugment`, `erasing=0.4`, `fliplr=0.0` |
| Seed / Deterministic | `0` / `True` |

> **Note:** Horizontal flipping (`fliplr`) was intentionally disabled (`0.0`) so directional signs (such as left vs. right turns) keep their true semantic orientation during training.

---

## Quick Start

### 1. Install Dependencies

```bash
git clone https://github.com/ayberkdoruk/yolo26-traffic-sign-detection.git
cd yolo26-traffic-sign-detection
pip install -r requirements.txt
```

### 2. Run Inference (CLI)

```bash
# Single image or folder
python predict.py --source path/to/image.jpg --conf 0.45

# Video file
python predict.py --source path/to/video.mp4 --conf 0.45

# Live webcam
python predict.py --source 0 --show --no-save
```

### 3. Use in Python

```python
from ultralytics import YOLO

model = YOLO("weights/best.pt")
results = model.predict(source="image.jpg", imgsz=640, conf=0.45)

for r in results:
    for box in r.boxes:
        cls_name = model.names[int(box.cls[0])]
        conf = float(box.conf[0])
        print(f"{cls_name}: {conf:.2f}")
```

---

## Repository Structure

```text
yolo26-traffic-sign-detection/
├── configs/
│   └── args.yaml                        # Training hyperparameters
├── results/
│   ├── results.csv                      # 100-epoch metrics log
│   ├── results.png                      # Loss & mAP curves
│   ├── confusion_matrix.png             # Raw confusion matrix
│   ├── confusion_matrix_normalized.png  # Normalized confusion matrix
│   ├── BoxF1_curve.png                  # F1-Confidence curve
│   ├── BoxPR_curve.png                  # Precision-Recall curve
│   ├── BoxP_curve.png                   # Precision-Confidence curve
│   ├── BoxR_curve.png                   # Recall-Confidence curve
│   ├── labels.jpg                       # Label distribution & box geometry
│   └── val_batch{0,1,2}_pred.jpg        # Sample validation predictions
├── weights/
│   └── best.pt                          # Best trained YOLO26s checkpoint (20.3 MB)
├── predict.py                           # CLI inference script
├── requirements.txt                     # Python dependencies
├── LICENSE                              # MIT License
└── README.md
```

---

## 🇹🇷 Türkçe Dokümantasyon

<details>
<summary><strong>Türkçe açıklama ve kullanım rehberi için tıklayın</strong></summary>

<br>

### Proje Özeti

Bu depo, otonom araç algılama sistemleri (**BEUN OVAT** / **Teknofest Robotaksi**) için **YOLO26s** mimarisiyle eğitilmiş **25 sınıflı trafik tabelası ve trafik ışığı algılama modelini** içerir.

Model, `640×640` çözünürlükte, `48` batch boyutu ve `100` epoch ile eğitilmiş; doğrulama veri setinde **%98.40 mAP@50**, **%95.28 mAP@50-95** ve **%99.02** seviyesine ulaşan kesinlik (precision) değerleri elde etmiştir.

Yön bildiren tabelaların (sağa/sola dönülmez, ileri ve sağ/sol vb.) anlamının bozulmaması için eğitim sırasında yatay çevirme (`fliplr=0.0`) bilinçli olarak kapalı tutulmuştur.

### Hızlı Kurulum ve Çalıştırma

```bash
git clone https://github.com/ayberkdoruk/yolo26-traffic-sign-detection.git
cd yolo26-traffic-sign-detection
pip install -r requirements.txt

# Görsel üzerinde test
python predict.py --source ornek.jpg --conf 0.45

# Canlı kamera ile test
python predict.py --source 0 --show --no-save
```

### İlgili Proje

Bu algılama modeli, otonom araç yazılım yığınımın bir parçasıdır: **[robotaksi-autonomy](https://github.com/ayberkdoruk/robotaksi-autonomy)**

</details>
