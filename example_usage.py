#!/usr/bin/env python3
"""
Example usage of the Face Augmentation System
"""

from face_augmentation import FaceAugmentation
import cv2
import numpy as np

def example_basic_usage():
    """Basic usage example with default augmentations."""
    print("=== Basic Face Augmentation Example ===")
    
    # Initialize the face augmentation system
    face_aug = FaceAugmentation()
    
    # Apply default augmentations (smooth_skin, enhance_eyes, warm_filter)
    try:
        result = face_aug.augment_face(
            image_path="input_face.jpg",
            output_path="output_basic.jpg"
        )
        print("✓ Basic augmentation completed! Check output_basic.jpg")
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have an image named 'input_face.jpg' in the current directory")

def example_custom_augmentations():
    """Example with custom augmentation selection."""
    print("\n=== Custom Augmentations Example ===")
    
    face_aug = FaceAugmentation()
    
    # Apply specific augmentations
    custom_augmentations = [
        "smooth_skin",
        "enhance_eyes", 
        "whiten_teeth",
        "makeup",
        "cool_filter"
    ]
    
    try:
        result = face_aug.augment_face(
            image_path="input_face.jpg",
            output_path="output_custom.jpg",
            augmentations=custom_augmentations
        )
        print("✓ Custom augmentation completed! Check output_custom.jpg")
    except Exception as e:
        print(f"Error: {e}")

def example_all_augmentations():
    """Example applying all available augmentations."""
    print("\n=== All Augmentations Example ===")
    
    face_aug = FaceAugmentation()
    
    # Apply all available augmentations
    all_augmentations = [
        "smooth_skin",
        "enhance_eyes",
        "whiten_teeth", 
        "makeup",
        "slim_face",
        "vintage_filter"
    ]
    
    try:
        result = face_aug.augment_face(
            image_path="input_face.jpg",
            output_path="output_all.jpg",
            augmentations=all_augmentations
        )
        print("✓ All augmentations completed! Check output_all.jpg")
    except Exception as e:
        print(f"Error: {e}")

def example_programmatic_usage():
    """Example of using individual methods programmatically."""
    print("\n=== Programmatic Usage Example ===")
    
    face_aug = FaceAugmentation()
    
    try:
        # Load image
        image = cv2.imread("input_face.jpg")
        if image is None:
            print("Could not load input_face.jpg")
            return
        
        # Detect landmarks
        landmarks = face_aug.detect_face_landmarks(image)
        if landmarks is None:
            print("No face detected")
            return
        
        # Apply augmentations step by step
        result = image.copy()
        
        # Step 1: Skin smoothing
        result = face_aug.smooth_skin(result, landmarks, intensity=0.8)
        print("✓ Applied skin smoothing")
        
        # Step 2: Eye enhancement  
        result = face_aug.enhance_eyes(result, landmarks, brightness=1.3, contrast=1.2)
        print("✓ Applied eye enhancement")
        
        # Step 3: Add makeup
        result = face_aug.add_makeup(result, landmarks, 
                                   lipstick_color=(200, 80, 150), 
                                   blush_intensity=0.4)
        print("✓ Applied makeup")
        
        # Step 4: Apply filter
        result = face_aug.add_filter(result, "warm")
        print("✓ Applied warm filter")
        
        # Save result
        cv2.imwrite("output_programmatic.jpg", result)
        print("✓ Programmatic augmentation completed! Check output_programmatic.jpg")
        
    except Exception as e:
        print(f"Error: {e}")

def create_demo_image():
    """Create a simple demo image if no input image is available."""
    print("\n=== Creating Demo Image ===")
    
    # Create a simple colored rectangle as a placeholder
    demo_image = np.ones((400, 400, 3), dtype=np.uint8) * 128
    
    # Add some text
    cv2.putText(demo_image, "Place your face image here", 
                (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(demo_image, "Name it: input_face.jpg", 
                (80, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    cv2.imwrite("demo_placeholder.jpg", demo_image)
    print("✓ Created demo_placeholder.jpg")

if __name__ == "__main__":
    print("Face Augmentation System - Example Usage")
    print("="*50)
    
    # Check if input image exists
    import os
    if not os.path.exists("input_face.jpg"):
        print("No input_face.jpg found. Creating demo placeholder...")
        create_demo_image()
        print("\nTo use the face augmentation:")
        print("1. Replace 'input_face.jpg' with your actual face image")
        print("2. Run this script again\n")
    else:
        # Run examples
        example_basic_usage()
        example_custom_augmentations() 
        example_all_augmentations()
        example_programmatic_usage()
        
        print("\n" + "="*50)
        print("All examples completed!")
        print("Check the generated output images:")
        print("- output_basic.jpg (default augmentations)")
        print("- output_custom.jpg (custom selection)")
        print("- output_all.jpg (all augmentations)")
        print("- output_programmatic.jpg (step-by-step)")