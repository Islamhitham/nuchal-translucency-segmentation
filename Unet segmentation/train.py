import os
import argparse
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from model import unet_model
from data_loader import UltrasoundDataGenerator, get_data_split
from metrics import combo_loss, dice_coefficient, iou_metric, precision, recall

def train(image_dir, mask_dir, output_model_path, epochs=200, batch_size=8, learning_rate=1e-4, input_size=(256, 256, 1)):
    """
    Trains the U-Net model.
    """
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(output_model_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 1. Data Loading and Splitting
    print("Loading and splitting data...")
    try:
        train_files, val_files, test_files = get_data_split(image_dir, mask_dir)
        print(f"Training samples: {len(train_files)}, Validation: {len(val_files)}, Testing: {len(test_files)}")
    except ValueError as e:
        print(f"Error loading data: {e}")
        return

    # 2. Generators
    train_generator = UltrasoundDataGenerator(image_dir, mask_dir, train_files, batch_size=batch_size, augment=True)
    val_generator = UltrasoundDataGenerator(image_dir, mask_dir, val_files, batch_size=batch_size, augment=False)
    
    # 3. Model Initialization
    print("Initializing model...")
    model = unet_model(input_size=input_size)
    
    # 4. Compilation
    model.compile(optimizer=Adam(learning_rate=learning_rate),
                  loss=combo_loss,
                  metrics=[dice_coefficient, iou_metric, precision, recall])
    
    # 5. Callbacks
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1),
        ModelCheckpoint(filepath=output_model_path, save_best_only=True, monitor='val_loss', verbose=1)
    ]

    # 6. Training
    print("Starting training...")
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    
    print(f"Training finished. Model saved to {output_model_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train U-Net Segmentation Model")
    
    # Default paths based on user's environment
    default_image_dir = r"C:\Users\islam hitham\grad project\unet_model\mask_and_images\ultrasound_images"
    default_mask_dir = r"C:\Users\islam hitham\grad project\unet_model\mask_and_images\masks"
    
    parser.add_argument("--image_dir", type=str, default=default_image_dir, help="Path to ultrasound images")
    parser.add_argument("--mask_dir", type=str, default=default_mask_dir, help="Path to masks")
    parser.add_argument("--output_model", type=str, default="unet_model.h5", help="Path to save the trained model")
    parser.add_argument("--epochs", type=int, default=200, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    
    args = parser.parse_args()
    
    train(args.image_dir, args.mask_dir, args.output_model, args.epochs, args.batch_size, args.lr)
