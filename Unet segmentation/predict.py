import os
import argparse
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

from data_loader import preprocess_ultrasound_image
from metrics import combo_loss, dice_coefficient, iou_metric, precision, recall

def load_trained_model(model_path):
    """Loads a trained U-Net model with custom objects."""
    custom_objects = {
        'combo_loss': combo_loss,
        'dice_coefficient': dice_coefficient,
        'iou_metric': iou_metric,
        'precision': precision,
        'recall': recall
    }
    return load_model(model_path, custom_objects=custom_objects)

def predict_single_image(model, image_path, target_size=(256, 256)):
    """Runs inference on a single image and returns the mask."""
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return None

    # Load and preprocess
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    processed_image = preprocess_ultrasound_image(image, target_size)
    
    # Add batch and channel dimensions: (1, 256, 256, 1)
    input_image = np.expand_dims(processed_image, axis=0) # Batch dim
    input_image = np.expand_dims(input_image, axis=-1)   # Channel dim

    # Predict
    pred_mask = model.predict(input_image)
    
    # Thresholding
    binary_mask = (pred_mask > 0.5).astype(np.uint8)
    
    return binary_mask[0, :, :, 0] # Remove batch and channel dims

def save_prediction(image_path, mask, output_dir):
    """Saves the original image and predicted mask."""
    filename = os.path.basename(image_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Save just the mask
    mask_filename = f"pred_mask_{filename}"
    cv2.imwrite(os.path.join(output_dir, mask_filename), mask * 255)
    
    # Optional: Save side-by-side plot
    original_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    original_img = cv2.resize(original_img, (256, 256))
    
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Original Image")
    plt.imshow(original_img, cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.title("Predicted Mask")
    plt.imshow(mask, cmap='gray')
    plt.axis('off')
    
    plt.savefig(os.path.join(output_dir, f"plot_{os.path.splitext(filename)[0]}.png"))
    plt.close()
    print(f"Saved results for {filename} to {output_dir}")

def main(model_path, input_path, output_dir):
    print(f"Loading model from {model_path}...")
    model = load_trained_model(model_path)
    
    if os.path.isdir(input_path):
        # Batch prediction
        print(f"Processing directory: {input_path}")
        for filename in os.listdir(input_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                img_path = os.path.join(input_path, filename)
                mask = predict_single_image(model, img_path)
                if mask is not None:
                    save_prediction(img_path, mask, output_dir)
    else:
        # Single file prediction
        print(f"Processing file: {input_path}")
        mask = predict_single_image(model, input_path)
        if mask is not None:
            save_prediction(input_path, mask, output_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="U-Net Inference")
    parser.add_argument("--model_path", type=str, default="unet_model.h5", help="Path to trained model")
    parser.add_argument("--input_path", type=str, required=True, help="Path to input image or directory")
    parser.add_argument("--output_dir", type=str, default="predictions", help="Directory to save predictions")
    
    args = parser.parse_args()
    main(args.model_path, args.input_path, args.output_dir)
