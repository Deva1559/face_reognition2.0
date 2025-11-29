# -*- coding: utf-8 -*-
"""
Face Recognition Training Script with Data Augmentation
This script processes the dataset and creates face encodings for each person using DeepFace.
Includes data augmentation to improve accuracy.
"""

import sys
import io

# Fix Windows console encoding issues
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from deepface import DeepFace
import os
import pickle
import cv2
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance

def augment_image(image_path):
    """
    Apply data augmentation to an image to create variations.
    Returns a list of augmented images.
    """
    augmented_images = []
    
    # Load original image
    img = cv2.imread(str(image_path))
    if img is None:
        return augmented_images
    
    # Add original image
    augmented_images.append(img)
    
    # 1. Flip horizontally
    flipped = cv2.flip(img, 1)
    augmented_images.append(flipped)
    
    # 2. Brightness adjustments
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    
    # Brighter
    enhancer = ImageEnhance.Brightness(pil_img)
    bright_img = enhancer.enhance(1.3)
    bright_cv = cv2.cvtColor(np.array(bright_img), cv2.COLOR_RGB2BGR)
    augmented_images.append(bright_cv)
    
    # Darker
    dark_img = enhancer.enhance(0.7)
    dark_cv = cv2.cvtColor(np.array(dark_img), cv2.COLOR_RGB2BGR)
    augmented_images.append(dark_cv)
    
    # 3. Contrast adjustments
    enhancer = ImageEnhance.Contrast(pil_img)
    contrast_img = enhancer.enhance(1.3)
    contrast_cv = cv2.cvtColor(np.array(contrast_img), cv2.COLOR_RGB2BGR)
    augmented_images.append(contrast_cv)
    
    # 4. Slight rotation
    height, width = img.shape[:2]
    center = (width // 2, height // 2)
    
    # Rotate 5 degrees
    matrix = cv2.getRotationMatrix2D(center, 5, 1.0)
    rotated_5 = cv2.warpAffine(img, matrix, (width, height))
    augmented_images.append(rotated_5)
    
    # Rotate -5 degrees
    matrix = cv2.getRotationMatrix2D(center, -5, 1.0)
    rotated_neg5 = cv2.warpAffine(img, matrix, (width, height))
    augmented_images.append(rotated_neg5)
    
    return augmented_images

def train_face_recognition_model():
    """
    Train the face recognition model by encoding faces from the dataset.
    Creates a pickle file with known face encodings and names.
    Uses data augmentation to improve accuracy.
    """
    print("Starting face recognition training with DeepFace and Data Augmentation...")
    print("This will download AI models on first run (may take a few minutes)...\n")
    
    # Initialize lists to store encodings and names
    known_encodings = []
    known_names = []
    
    # Path to dataset
    dataset_path = Path("dataset")
    
    # Get all person folders
    person_folders = [f for f in dataset_path.iterdir() if f.is_dir()]
    
    if not person_folders:
        print("Error: No person folders found in dataset!")
        return
    
    print(f"Found {len(person_folders)} people in dataset")
    
    # Process each person's folder
    for person_folder in person_folders:
        person_name = person_folder.name
        print(f"\nProcessing images for: {person_name}")
        
        # Get all jpg images in the folder
        image_files = list(person_folder.glob("*.jpg"))
        print(f"  Found {len(image_files)} images")
        
        processed_count = 0
        skipped_count = 0
        augmented_count = 0
        
        # Process each image (sample to reduce training time)
        for idx, image_path in enumerate(image_files):
            # Sample every 15th image to reduce training time
            if idx % 15 != 0:
                continue
            
            try:
                # Get augmented versions of the image
                augmented_imgs = augment_image(image_path)
                
                # Process each augmented image
                for aug_img in augmented_imgs:
                    try:
                        # Generate face embedding using DeepFace
                        embedding_objs = DeepFace.represent(
                            img_path=aug_img,
                            model_name="Facenet512",  # Using Facenet512 for better accuracy
                            enforce_detection=False
                        )
                        
                        # DeepFace returns a list of detected faces
                        if len(embedding_objs) > 0:
                            # Use the first face found
                            embedding = embedding_objs[0]["embedding"]
                            known_encodings.append(embedding)
                            known_names.append(person_name)
                            processed_count += 1
                            augmented_count += 1
                        else:
                            skipped_count += 1
                    except:
                        skipped_count += 1
                    
                if processed_count % 10 == 0:
                    print(f"  Processed {processed_count} augmented images...", end='\r')
                    
            except:
                # Skip images where no face is detected
                skipped_count += 1
        
        print(f"  [OK] Completed: {processed_count} images processed (with augmentation), {skipped_count} skipped")
    
    # Save encodings to a pickle file
    print("\nSaving encodings to file...")
    data = {
        "encodings": known_encodings,
        "names": known_names
    }
    
    with open("face_encodings.pkl", "wb") as f:
        pickle.dump(data, f)
    
    print(f"\n{'='*50}")
    print(f"Training Complete!")
    print(f"Total faces encoded: {len(known_encodings)}")
    print(f"Unique people: {len(set(known_names))}")
    print(f"Encodings saved to: face_encodings.pkl")
    print(f"{'='*50}")

if __name__ == "__main__":
    train_face_recognition_model()
