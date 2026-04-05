# Super AI Season 6 — House Recognition 🏠

**Binary Classification: บ้านเดี่ยว vs คอนโด**  
AiAT Hackathon | Swin-Base + Albumentations + Pseudo-Labeling

---

## 🧠 Pipeline Overview

```
รูปภาพบ้าน
  ↓
Albumentations (LongestMaxSize + PadIfNeeded + ColorJitter)
  ↓
Swin Transformer Base (pretrained ImageNet-22k)
  ↓
Train Single Split 80/20 → Best Model
  ↓
Pseudo-Labeling 2 รอบ (confidence > 92%)
  ↓
Train ALL Data + Pseudo → submission.csv
```

---

## 🔑 เทคนิคสำคัญ

| เทคนิค | รายละเอียด |
|---|---|
| **Swin-Base** | Swin Transformer แทน ResNet — มอง global context ได้ดีกว่า |
| **LongestMaxSize + Pad** | Resize ไม่บิดรูป + pad ขอบดำแทน crop |
| **Albumentations** | ColorJitter, Flip, Rotate augmentation |
| **Pseudo-Labeling** | เพิ่ม test data ที่ model มั่นใจ > 92% เข้า training set |
| **Full Fine-tune** | Unfreeze ทุก layer ตั้งแต่ต้น (100% trainable params) |
| **TTA** | Test-Time Augmentation ตอน predict |

---

## ⚙️ Config หลัก

```python
IMG_SIZE             = 224
BATCH_SIZE           = 32
CONFIDENCE_THRESHOLD = 0.92   # pseudo-label threshold
PSEUDO_ROUNDS        = 2      # จำนวนรอบ pseudo-labeling
MODEL                = 'swin_base_patch4_window7_224'
```

---

## 📁 โครงสร้างไฟล์

```
HouseRecognition/
├── notebooks/
│   └── house_recognition_600372.ipynb   # main pipeline
├── data/
│   └── (วางไฟล์ dataset จาก Kaggle ที่นี่)
│       ├── train/
│       ├── test/
│       ├── train.csv
│       └── sample_submission.csv
├── src/
├── requirements.txt
└── .gitignore
```

---

## 🚀 วิธีรัน

> ต้องการ GPU (แนะนำ A100 บน Google Colab)

```bash
pip install -r requirements.txt
```

1. zip dataset แล้วอัปโหลดขึ้น Google Drive → `My Drive/hackathon/dataset.zip`
2. รัน Cell 1 → 10 ตามลำดับ

---

## 🛠️ Libraries

`torch` · `timm` · `albumentations` · `pandas` · `numpy` · `Pillow` · `opencv-python` · `scikit-learn`

---

*Super AI Engineer Season 6 — House Recognition (Computer Vision Track)*
