# Plant Disease Detection with YOLOv8

This repository contains the setup and scripts needed to train a YOLOv8 object detection model for identifying plant diseases. Currently, the model is configured to detect and distinguish between **Healthy** and **Diseased** plants.

## Project Structure

- `train.py`: The main script to initiate the training of the YOLOv8 model.
- `data.yaml`: Configuration file detailing the dataset structure and class definitions.
- `yolov8n.pt`: The initial pre-trained YOLOv8 nano model weights.
- `datasets/` & `plantvillage dataset/`: Directories intended to house your image data and labels.

## Setup & Installation

1. Ensure you have Python installed on your system.
2. Install the required libraries (principally `ultralytics` which includes `torch`):
   ```bash
   pip install ultralytics
   ```

## Dataset Configuration

Ensure your dataset is organized and placed according to the paths specified in `data.yaml`. By default, it expects the following structure relative to the project root:
- Training set: `images/train`
- Validation set: `images/val`
- Test set: `images/test`

The dataset detects 2 classes:
- `0`: Healthy
- `1`: Diseased

*(Note: Ensure you also have corresponding label files in `labels/train`, `labels/val`, etc., as per YOLO format requirements).*

## Training the Model

To start training, simply run the `train.py` script:

```bash
python train.py
```

### Training Configuration
The script is pre-configured with the following hyperparameters:
- **Model:** YOLOv8 Nano (`yolov8n.pt`)
- **Epochs:** 50
- **Image Size:** 640x640
- **Workers:** 8

*(Note for Windows users: The `if __name__ == "__main__":` block and `torch.multiprocessing.freeze_support()` are included to safely handle multiprocessing during data loading).*

## Results

After training begins, Ultralytics YOLO will automatically create a `runs/detect/train` directory. You can find your training logs, performance graphs, and the saved model weights (`best.pt` and `last.pt`) in that folder.
