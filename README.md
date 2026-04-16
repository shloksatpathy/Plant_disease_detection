# 🌿 Plant Disease Detection with YOLOv8

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![YOLOv8](https://img.shields.io/badge/Model-YOLOv8-purple.svg)](https://docs.ultralytics.com/)

An AI-powered plant disease detection system built on the **YOLOv8** object detection framework. The model is trained on the [PlantVillage dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) to classify plant leaves as **Healthy** or **Diseased**, enabling rapid, non-expert diagnosis of crop health in real time.

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Setup & Installation](#-setup--installation)
- [Training](#-training)
- [Inference](#-inference)
- [Results](#-results)
- [Roadmap](#-roadmap)
- [Contributing](#-contributing)
- [License](#-license)
- [Acknowledgements](#-acknowledgements)

---

## 🔍 Overview

Plant diseases account for significant crop losses worldwide. Early and accurate detection is crucial for minimizing damage and ensuring food security. This project leverages **YOLOv8 Nano** — a state-of-the-art, lightweight object detection model — to identify diseased plant leaves from images.

### Why YOLOv8?

| Feature | Benefit |
|---|---|
| **Real-time inference** | Fast enough for field deployment on mobile devices |
| **Transfer learning** | Pre-trained on COCO; fine-tuned on plant data for high accuracy with limited samples |
| **Lightweight (Nano variant)** | Small model footprint suitable for edge devices and embedded systems |
| **Built-in augmentation** | Ultralytics handles mosaic, mixup, and other augmentations out of the box |

---

## ✨ Features

- **Binary classification** — Detects whether a plant leaf is *Healthy* or *Diseased*.
- **Transfer learning** — Fine-tunes from pre-trained YOLOv8n weights for faster convergence.
- **PlantVillage dataset** — Trained on a well-known, peer-reviewed dataset covering **38 classes** across **14 crop species**.
- **Easy to extend** — Swap `data.yaml` to retrain on your own custom dataset.
- **Windows-friendly** — Multiprocessing is handled safely with `freeze_support()`.

---

## 📊 Dataset

This project uses the **PlantVillage** dataset, which contains over **50,000** expertly curated leaf images across 38 disease/healthy categories for 14 plant species:

<details>
<summary><strong>Supported Plant Species & Conditions (click to expand)</strong></summary>

| # | Plant | Conditions |
|---|---|---|
| 1 | Apple | Apple Scab, Black Rot, Cedar Apple Rust, Healthy |
| 2 | Blueberry | Healthy |
| 3 | Cherry | Powdery Mildew, Healthy |
| 4 | Corn (Maize) | Cercospora Leaf Spot / Gray Leaf Spot, Common Rust, Northern Leaf Blight, Healthy |
| 5 | Grape | Black Rot, Esca (Black Measles), Leaf Blight (Isariopsis), Healthy |
| 6 | Orange | Huanglongbing (Citrus Greening) |
| 7 | Peach | Bacterial Spot, Healthy |
| 8 | Pepper (Bell) | Bacterial Spot, Healthy |
| 9 | Potato | Early Blight, Late Blight, Healthy |
| 10 | Raspberry | Healthy |
| 11 | Soybean | Healthy |
| 12 | Squash | Powdery Mildew |
| 13 | Strawberry | Leaf Scorch, Healthy |
| 14 | Tomato | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy |

</details>

The dataset is available in three variants inside `plantvillage dataset/`:
- **`color/`** — Original RGB images
- **`grayscale/`** — Grayscale converted images
- **`segmented/`** — Background-removed / segmented images

For YOLO training, images and labels are organized under `datasets/`:

```
datasets/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── sample_images/       # A few sample images for quick testing
```

---

## 📁 Project Structure

```
Plant_disease_detection/
│
├── train.py                  # Main training script
├── data.yaml                 # YOLO dataset configuration (paths + class names)
├── yolov8n.pt                # Pre-trained YOLOv8 Nano weights
├── requirements.txt          # Python dependencies
├── LICENSE                   # MIT License
├── README.md                 # This file
├── .gitignore                # Git ignore rules
│
├── datasets/                 # YOLO-formatted dataset
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   ├── labels/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   ├── sample_images/        # Quick-test sample images
│   └── runs/                 # Training output (auto-generated)
│       └── detect/
│
└── plantvillage dataset/     # Raw PlantVillage source images
    ├── color/                # 38 class subdirectories
    ├── grayscale/
    └── segmented/
```

---

## ⚙️ Setup & Installation

### Prerequisites

- **Python 3.8+** (3.10 or later recommended)
- **pip** package manager
- A CUDA-capable **GPU** is recommended for training (CPU works but is significantly slower)

### Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/shloksatpathy/Plant_disease_detection.git
   cd Plant_disease_detection
   ```

2. **Create a virtual environment** *(recommended)*
   ```bash
   python -m venv venv

   # Windows
   venv\Scripts\activate

   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install ultralytics
   ```
   > This installs `ultralytics`, `torch`, `torchvision`, `opencv-python`, and all other required packages automatically.

4. **Prepare the dataset**
   - Download the [PlantVillage dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) and place it in `plantvillage dataset/`.
   - Ensure your YOLO-formatted images and labels are in `datasets/images/` and `datasets/labels/` respectively, split into `train/`, `val/`, and `test/` folders.

---

## 🏋️ Training

To start training, run:

```bash
python train.py
```

### Training Configuration

| Parameter | Value | Description |
|---|---|---|
| **Base Model** | `yolov8n.pt` | YOLOv8 Nano — fastest, lightest variant |
| **Epochs** | 50 | Number of full passes through the training data |
| **Image Size** | 640 × 640 | All images are resized to this resolution |
| **Workers** | 8 | Number of data-loading worker processes |

### Customizing Training

You can modify `train.py` to adjust hyperparameters:

```python
model.train(
    data="data.yaml",
    imgsz=640,
    epochs=100,        # Increase for better convergence
    batch=16,          # Adjust based on your GPU memory
    workers=8,
    lr0=0.01,          # Initial learning rate
    patience=10,       # Early stopping patience
)
```

> **Note for Windows users:** The `if __name__ == "__main__":` guard and `torch.multiprocessing.freeze_support()` are included to safely handle multiprocessing during data loading. Do not remove them.

---

## 🔮 Inference

After training, your best model weights will be saved at `datasets/runs/detect/train/weights/best.pt`. Use them for inference:

```python
from ultralytics import YOLO

# Load your trained model
model = YOLO("datasets/runs/detect/train/weights/best.pt")

# Run inference on an image
results = model("path/to/leaf_image.jpg")

# Display results
results[0].show()
```

### Batch Inference

```python
# Run on a directory of images
results = model("datasets/sample_images/", save=True)
```

### Command-Line Inference

```bash
yolo detect predict model=datasets/runs/detect/train/weights/best.pt source=datasets/sample_images/
```

---

## 📈 Results

Training outputs are automatically saved by Ultralytics to `datasets/runs/detect/train/`. This directory contains:

| Output | Description |
|---|---|
| `weights/best.pt` | Best model weights (highest mAP) |
| `weights/last.pt` | Weights from the final epoch |
| `results.csv` | Per-epoch metrics (loss, precision, recall, mAP) |
| `confusion_matrix.png` | Confusion matrix visualization |
| `results.png` | Training & validation loss/metric curves |
| `val_batch*_pred.jpg` | Validation predictions with bounding boxes |
| `train_batch*.jpg` | Training batch mosaic visualizations |

---

## 🗺️ Roadmap

- [x] Binary classification (Healthy vs. Diseased)
- [ ] Multi-class detection (all 38 PlantVillage categories)
- [ ] Web-based demo interface (Gradio / Streamlit)
- [ ] Mobile deployment via ONNX / TFLite export
- [ ] Integration with drone / field camera systems
- [ ] Severity scoring (mild / moderate / severe)

---

## 🤝 Contributing

Contributions are welcome! Here's how to get started:

1. **Fork** the repository
2. **Create** a feature branch: `git checkout -b feature/my-feature`
3. **Commit** your changes: `git commit -m "Add my feature"`
4. **Push** to the branch: `git push origin feature/my-feature`
5. **Open** a Pull Request

Please ensure your code follows the existing style and include relevant tests or documentation updates where applicable.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

- **[Ultralytics YOLOv8](https://docs.ultralytics.com/)** — State-of-the-art object detection framework.
- **[PlantVillage Dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)** — Open-access dataset of plant leaf images by David Hughes and Marcel Salathé.
- **[PyTorch](https://pytorch.org/)** — Deep learning framework powering model training and inference.
