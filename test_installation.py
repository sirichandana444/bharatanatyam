#!/usr/bin/env python3
"""
Test script to verify that all dependencies are properly installed.
Run this script to check if your installation is working correctly.
"""

def test_imports():
    """Test if all required packages can be imported."""
    try:
        import cv2
        print(f"✓ OpenCV version: {cv2.__version__}")
    except ImportError as e:
        print(f"✗ OpenCV import failed: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✓ NumPy version: {np.__version__}")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        return False
    
    try:
        import mediapipe as mp
        print(f"✓ MediaPipe version: {mp.__version__}")
    except ImportError as e:
        print(f"✗ MediaPipe import failed: {e}")
        return False
    
    try:
        from PIL import Image
        print(f"✓ Pillow (PIL) imported successfully")
    except ImportError as e:
        print(f"✗ Pillow import failed: {e}")
        return False
    
    try:
        import matplotlib.pyplot as plt
        print(f"✓ Matplotlib imported successfully")
    except ImportError as e:
        print(f"✗ Matplotlib import failed: {e}")
        return False
    
    try:
        from skimage import io
        print(f"✓ scikit-image imported successfully")
    except ImportError as e:
        print(f"✗ scikit-image import failed: {e}")
        return False
    
    return True

def test_face_augmentation():
    """Test if the FaceAugmentation class can be imported and initialized."""
    try:
        from face_augmentation import FaceAugmentation
        print("✓ FaceAugmentation class imported successfully")
        
        # Try to initialize
        face_aug = FaceAugmentation()
        print("✓ FaceAugmentation initialized successfully")
        
        return True
    except Exception as e:
        print(f"✗ FaceAugmentation test failed: {e}")
        return False

def main():
    print("Testing Face Augmentation Tool Installation")
    print("=" * 50)
    
    # Test imports
    print("\n1. Testing package imports:")
    imports_ok = test_imports()
    
    # Test face augmentation
    print("\n2. Testing FaceAugmentation class:")
    face_aug_ok = test_face_augmentation()
    
    # Summary
    print("\n" + "=" * 50)
    if imports_ok and face_aug_ok:
        print("✓ All tests passed! Your installation is working correctly.")
        print("\nYou can now use the face augmentation tool:")
        print("- Run 'python main.py --help' to see command line options")
        print("- Run 'python example.py' to see examples (requires an input image)")
        print("- Import FaceAugmentation in your own Python scripts")
    else:
        print("✗ Some tests failed. Please check the error messages above.")
        print("\nTo fix installation issues:")
        print("1. Run: pip install -r requirements.txt")
        print("2. If dlib fails to install, install system dependencies first:")
        print("   - Linux: sudo apt-get install cmake build-essential")
        print("   - macOS: xcode-select --install")
        print("   - Windows: Install Visual Studio Build Tools")

if __name__ == "__main__":
    main()