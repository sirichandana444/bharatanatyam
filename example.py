#!/usr/bin/env python3
"""
Example script demonstrating face augmentation capabilities.
This script shows how to use the FaceAugmentation class programmatically.
"""

import os
from face_augmentation import FaceAugmentation

def main():
    # Initialize the face augmentation system
    face_aug = FaceAugmentation()
    
    # Example image path (you'll need to provide your own image)
    input_image_path = "input_face.jpg"  # Replace with your image path
    
    # Check if example image exists
    if not os.path.exists(input_image_path):
        print(f"Please place a face image named '{input_image_path}' in the current directory.")
        print("Or modify the 'input_image_path' variable to point to your image.")
        return
    
    print("Loading image...")
    image = face_aug.load_image(input_image_path)
    
    # Detect face
    face_bbox = face_aug.detect_face(image)
    if face_bbox is None:
        print("No face detected in the image.")
        return
    
    print(f"Face detected at: {face_bbox}")
    
    # Apply different augmentations
    augmentations = [
        ("Background Blur", face_aug.apply_blur_background(image, blur_strength=20)),
        ("Warm Filter", face_aug.apply_face_filter(image, "warm")),
        ("Cool Filter", face_aug.apply_face_filter(image, "cool")),
        ("Vintage Filter", face_aug.apply_face_filter(image, "vintage")),
        ("Enhanced Face", face_aug.apply_face_enhancement(image, brightness=1.2, contrast=1.3, saturation=1.4)),
        ("Glow Effect", face_aug.apply_face_effects(image, "glow")),
        ("Vignette Effect", face_aug.apply_face_effects(image, "vignette")),
        ("Mirrored Face", face_aug.apply_face_transformation(image, "mirror")),
        ("Rotated Face", face_aug.apply_face_transformation(image, "rotate"))
    ]
    
    # Save all augmented images
    for name, augmented_image in augmentations:
        output_path = f"augmented_{name.lower().replace(' ', '_')}.jpg"
        face_aug.save_image(augmented_image, output_path)
        print(f"Saved: {output_path}")
    
    # Display comparison for the first augmentation
    if augmentations:
        name, augmented = augmentations[0]
        face_aug.display_comparison(image, augmented, f"Example: {name}")
    
    print("\nAll augmentations completed! Check the generated files.")

if __name__ == "__main__":
    main()