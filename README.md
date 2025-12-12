# Nuchal Translucency Segmentation (U-Net)

This project implements a U-Net model for segmenting Nuchal Translucency (NT) in ultrasound images. It includes data loading, augmentation, model training, and prediction scripts.

## Project Structure

- `data_loader.py`: Handles data loading, preprocessing (resizing, CLAHE), and augmentation (rotation, flipping).
- `model.py`: Defines the U-Net architecture using TensorFlow/Keras.
- `train.py`: Script to train the model. Includes data splitting and callbacks (EarlyStopping, ModelCheckpoint).
- `predict.py`: Script to run inference on new images and save the resulting masks.
- `metrics.py`: Custom metrics and loss functions (Dice Coefficient, IoU, Combo Loss).

## Dataset

The dataset used for training this model can be found here: [Mendeley Data - Nuchal Translucency Dataset](https://data.mendeley.com/datasets/)

## Usage

### Training

To train the model, use `train.py`. You can specify paths and hyperparameters via command-line arguments.

```bash
python train.py --image_dir "path/to/images" --mask_dir "path/to/masks" --epochs 50 --batch_size 8
```

**Arguments:**
- `--image_dir`: Path to the directory containing ultrasound images.
- `--mask_dir`: Path to the directory containing corresponding masks.
- `--output_model`: Filename for saving the best model (default: `unet_model.h5`).
- `--epochs`: Number of training epochs (default: 200).
- `--batch_size`: Batch size (default: 8).
- `--lr`: Learning rate (default: 1e-4).

### Prediction

To generate masks for new images, use `predict.py`.

```bash
python predict.py --model_path "unet_model.h5" --input_path "path/to/image_or_folder" --output_dir "predictions"
```

**Arguments:**
- `--model_path`: Path to the trained `.h5` model file.
- `--input_path`: Path to a single image file or a folder of images.
- `--output_dir`: Directory where predicted masks will be saved.

## Metrics

The model is evaluated using:
- **Dice Coefficient**: Measures overlap between predicted and ground truth masks.
- **IoU (Intersection over Union)**: Similar to Dice, measures intersection over union.
- **Precision & Recall**: Standard classification metrics.
- **Combo Loss**: A weighted combination of Dice Loss and Binary Cross Entropy.

## Notes

- **Image Size**: All images are resized to 256x256 pixels during preprocessing.
- **Augmentation**: Training data is automatically augmented with rotations and flips to improve robustness.
