import os
import cv2
import numpy as np
from tensorflow.keras.utils import Sequence
from sklearn.model_selection import train_test_split

def preprocess_ultrasound_image(image, target_size=(256, 256)):
    """Resizes, normalizes, and enhances contrast of the image."""
    resized_image = cv2.resize(image, target_size)
    normalized_image = resized_image / 255.0
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    # Enhance contrast (CLAHE expects uint8)
    contrast_enhanced_image = clahe.apply(np.uint8(normalized_image * 255)) / 255.0
    return contrast_enhanced_image

def preprocess_mask(mask, target_size=(256, 256)):
    """Resizes and binarizes the mask."""
    resized_mask = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)
    normalized_mask = np.where(resized_mask > 0, 1, 0).astype(np.float32)
    return normalized_mask

def rotate_image_and_mask(image, mask, angle):
    """Rotates image and mask by a given angle."""
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated_image = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    rotated_mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
    return rotated_image, rotated_mask

def flip_image_and_mask(image, mask, flip_type):
    """Flips image and mask."""
    if flip_type == 'horizontal':
        image = cv2.flip(image, 1)
        mask = cv2.flip(mask, 1)
    elif flip_type == 'vertical':
        image = cv2.flip(image, 0)
        mask = cv2.flip(mask, 0)
    return image, mask

def mirror_image_and_mask(image, mask, mode='both'):
    """Mirrors image and mask."""
    if mode == 'horizontal':
        image = cv2.flip(image, 1)
        mask = cv2.flip(mask, 1)
    elif mode == 'vertical':
        image = cv2.flip(image, 0)
        mask = cv2.flip(mask, 0)
    elif mode == 'both':
        image = cv2.flip(image, -1)
        mask = cv2.flip(mask, -1)
    return image, mask

class UltrasoundDataGenerator(Sequence):
    def __init__(self, image_dir, mask_dir, file_list, batch_size=8, target_size=(256, 256), 
                 angles=[15, 5, 10, -5, -10, -15], shuffle=True, augment=True, flip=True):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        # Ensure only valid files are in the list
        self.file_list = [f for f in file_list if os.path.exists(os.path.join(mask_dir, f"mask_{os.path.splitext(f)[0]}.png"))]
        self.batch_size = batch_size
        self.target_size = target_size
        self.angles = angles if augment else []
        self.shuffle = shuffle
        self.augment = augment
        self.flip = flip

        self.augmented_file_list = self._create_augmented_list()
        self.on_epoch_end()

    def _create_augmented_list(self):
        """Expands dataset list to include augmented versions of each image."""
        augmented_list = []
        for file in self.file_list:
            augmented_list.append((file, None, None))  # Original
            if self.augment:
                for angle in self.angles:
                    augmented_list.append((file, angle, None))
                if self.flip:
                    augmented_list.append((file, None, 'horizontal'))
                    augmented_list.append((file, None, 'vertical'))
                    augmented_list.append((file, None, 'both'))
        return augmented_list

    def __len__(self):
        """Returns the number of batches per epoch."""
        return max(1, int(np.ceil(len(self.augmented_file_list) / self.batch_size)))

    def __getitem__(self, index):
        """Retrieves a batch of images and masks."""
        batch_items = self.augmented_file_list[index * self.batch_size:(index + 1) * self.batch_size]

        if not batch_items:
            # Handle potential edge cases or empty batches gracefully
            return np.zeros((self.batch_size, *self.target_size, 1)), np.zeros((self.batch_size, *self.target_size, 1))

        images, masks = self.__data_generation(batch_items)
        return images, masks

    def on_epoch_end(self):
        """Shuffles the dataset at the end of each epoch."""
        if self.shuffle:
            np.random.shuffle(self.augmented_file_list)

    def __data_generation(self, batch_items):
        """Loads and processes images and masks."""
        images, masks = [], []

        for img_name, angle, flip_type in batch_items:
            img_path = os.path.join(self.image_dir, img_name)
            mask_name = f"mask_{os.path.splitext(img_name)[0]}.png"
            mask_path = os.path.join(self.mask_dir, mask_name)

            if not os.path.exists(img_path):
                image = np.zeros(self.target_size, dtype=np.uint8)
            else:
                image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if not os.path.exists(mask_path):
                mask = np.zeros(self.target_size, dtype=np.uint8)
            else:
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            processed_image = preprocess_ultrasound_image(image, self.target_size)
            processed_mask = preprocess_mask(mask, self.target_size)

            if angle is not None:
                processed_image, processed_mask = rotate_image_and_mask(processed_image, processed_mask, angle)
            if flip_type is not None:
                processed_image, processed_mask = flip_image_and_mask(processed_image, processed_mask, flip_type)
            if flip_type == 'both':
                processed_image, processed_mask = mirror_image_and_mask(processed_image, processed_mask, 'both')

            images.append(processed_image)
            masks.append(processed_mask)

        images = np.expand_dims(np.array(images, dtype=np.float32), axis=-1)
        masks = np.expand_dims(np.array(masks, dtype=np.float32), axis=-1)
        return images, masks

def get_data_split(image_dir, mask_dir, test_size=0.1, val_size=0.3, random_state=42):
    """
    Splits the data into training, validation, and test sets.
    
    Returns:
        train_files, val_files, test_files
    """
    valid_images = [f for f in os.listdir(image_dir) 
                    if os.path.exists(os.path.join(mask_dir, f"mask_{os.path.splitext(f)[0]}.png"))]
    
    if not valid_images:
        raise ValueError(f"No valid image-mask pairs found in {image_dir} and {mask_dir}")

    train_files, test_files = train_test_split(valid_images, test_size=test_size, random_state=random_state)
    train_files, val_files = train_test_split(train_files, test_size=val_size, random_state=random_state)
    
    return train_files, val_files, test_files
