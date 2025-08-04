#!/usr/bin/env python3
"""
Face Augmentation Tool
A comprehensive tool for applying various augmentations to face images.
"""

import argparse
import sys
import os
from face_augmentation import FaceAugmentation

def main():
    parser = argparse.ArgumentParser(description="Face Augmentation Tool")
    parser.add_argument("input_image", help="Path to the input face image")
    parser.add_argument("--output", "-o", default="augmented_face.jpg", 
                       help="Output path for the augmented image (default: augmented_face.jpg)")
    parser.add_argument("--effect", "-e", choices=[
        "blur_background", "filter", "enhancement", "effects", "transformation", "overlay"
    ], default="enhancement", help="Type of augmentation to apply")
    
    # Effect-specific arguments
    parser.add_argument("--filter-type", choices=["warm", "cool", "vintage"], 
                       default="warm", help="Filter type for color filters")
    parser.add_argument("--blur-strength", type=int, default=15, 
                       help="Blur strength for background blur (default: 15)")
    parser.add_argument("--brightness", type=float, default=1.1, 
                       help="Brightness enhancement factor (default: 1.1)")
    parser.add_argument("--contrast", type=float, default=1.2, 
                       help="Contrast enhancement factor (default: 1.2)")
    parser.add_argument("--saturation", type=float, default=1.3, 
                       help="Saturation enhancement factor (default: 1.3)")
    parser.add_argument("--special-effect", choices=["glow", "vignette"], 
                       default="glow", help="Special effect type")
    parser.add_argument("--transformation", choices=["mirror", "rotate"], 
                       default="mirror", help="Transformation type")
    parser.add_argument("--overlay-path", help="Path to overlay image for overlay effect")
    parser.add_argument("--display", action="store_true", 
                       help="Display comparison of original and augmented images")
    
    args = parser.parse_args()
    
    # Check if input image exists
    if not os.path.exists(args.input_image):
        print(f"Error: Input image '{args.input_image}' not found.")
        sys.exit(1)
    
    # Initialize face augmentation
    try:
        face_aug = FaceAugmentation()
        print("Loading image...")
        image = face_aug.load_image(args.input_image)
        
        # Detect face
        face_bbox = face_aug.detect_face(image)
        if face_bbox is None:
            print("Error: No face detected in the image.")
            sys.exit(1)
        
        print(f"Face detected at: {face_bbox}")
        
        # Apply selected augmentation
        print(f"Applying {args.effect}...")
        
        if args.effect == "blur_background":
            augmented = face_aug.apply_blur_background(image, args.blur_strength)
            
        elif args.effect == "filter":
            augmented = face_aug.apply_face_filter(image, args.filter_type)
            
        elif args.effect == "enhancement":
            augmented = face_aug.apply_face_enhancement(
                image, args.brightness, args.contrast, args.saturation
            )
            
        elif args.effect == "effects":
            augmented = face_aug.apply_face_effects(image, args.special_effect)
            
        elif args.effect == "transformation":
            augmented = face_aug.apply_face_transformation(image, args.transformation)
            
        elif args.effect == "overlay":
            if not args.overlay_path:
                print("Error: Overlay path is required for overlay effect.")
                sys.exit(1)
            if not os.path.exists(args.overlay_path):
                print(f"Error: Overlay image '{args.overlay_path}' not found.")
                sys.exit(1)
            augmented = face_aug.apply_face_overlay(image, args.overlay_path)
        
        # Save the result
        face_aug.save_image(augmented, args.output)
        
        # Display comparison if requested
        if args.display:
            face_aug.display_comparison(image, augmented, f"Face Augmentation - {args.effect}")
        
        print("Face augmentation completed successfully!")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()