import matplotlib.pyplot as plt
import numpy as np
import cv2
import albumentations as A
import os


def load_image(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def display_images(original_image, figsize=(6, 6)):
    plt.figure(figsize=figsize)
    plt.imshow(original_image)
    plt.title("Original Image")
    plt.axis("off")
    plt.show()


def resize_image(image, target_size=(256, 256)):
    resized_image = cv2.resize(image, target_size)
    return resized_image


def rotate_image(image, angle):
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated_image = cv2.warpAffine(image, M, (w, h))
    return rotated_image


def flip_image(image, flip_code):
    flipped_image = cv2.flip(image, flip_code)
    return flipped_image


def build_augmentation_pipeline(crop_size):
    pipeline = A.Compose([
        A.RandomCrop(width=crop_size, height=crop_size, p=1.0),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=25, border_mode=cv2.BORDER_REPLICATE, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
        A.GaussNoise(std_range=(0.05, 0.15), p=0.4),
        A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=25,
                              val_shift_limit=15, p=0.4),
        A.RandomShadow(p=0.2),
    ])
    return pipeline


def apply_augmentation(image, pipeline):
    augmented = pipeline(image=image)
    augmented_image = augmented['image']
    return augmented_image


def compare_original_vs_augmented(image, n_augmentations,
                                   crop_size) :
    pipeline = build_augmentation_pipeline(crop_size=crop_size)
    images = [image]
    titles = ["Оригінал"]
 
    for i in range(n_augmentations):
        aug_img = apply_augmentation(image, pipeline=pipeline)
        images.append(aug_img)
        titles.append(f"Аугментація #{i + 1}")


def compare_basic_operations(image):
    h, w = image.shape[:2]
    images = [
        image,
        resize_image(image, (w // 2, h // 2)),
        rotate_image(image, 30),
        flip_image(image, 0),
    ]
    titles = ["Оригінал", "Resize (0.5x)", "Rotate (30°)",
              "Flip (horizontal)", "Grayscale", "Gaussian Blur"]


if __name__ == "__main__":
    IMAGE_PATH = "sample.jpg" # Тут змінити свій пас до фото

    if os.path.exists(IMAGE_PATH):
        original_image = load_image(IMAGE_PATH)
        display_images(original_image, None)
        flipped_image = flip_image(original_image, 1)
        display_images(flipped_image)
        rotated_image = rotate_image(original_image, 30)
        display_images(rotated_image)
        built_pipeline = build_augmentation_pipeline(crop_size=200)
        aplied_image = apply_augmentation(original_image, built_pipeline)
        display_images(aplied_image)
        compare_original_vs_augmented(original_image, n_augmentations=5, crop_size=200)
        compare_basic_operations(original_image)
        
    else:
        print(IMAGE_PATH + " not found.")