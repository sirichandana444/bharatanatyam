#!/usr/bin/env python3
"""
Simple Face Swap Example
Shows how to swap a face from an image into a video
"""

from face_swap_video import FaceSwapper
import cv2
import os
import numpy as np # Added missing import for create_demo_files

def simple_face_swap_example():
    """Simple example of face swapping."""
    print("=== Simple Face Swap Example ===")
    print("This will replace faces in your video with the face from your image.")
    print()
    
    # Initialize the face swapper
    face_swapper = FaceSwapper()
    
    # Example usage
    input_video = "my_video.mp4"        # Your input video file
    target_face = "my_face.jpg"         # Your target face image
    output_video = "output_swapped.mp4" # Output file
    
    # Check if files exist
    if not os.path.exists(input_video):
        print(f"❌ Input video not found: {input_video}")
        print("Please place your video file and name it 'my_video.mp4'")
        return False
    
    if not os.path.exists(target_face):
        print(f"❌ Target face image not found: {target_face}")
        print("Please place your face image and name it 'my_face.jpg'")
        return False
    
    print(f"✓ Input video: {input_video}")
    print(f"✓ Target face: {target_face}")
    print(f"✓ Output will be saved as: {output_video}")
    print()
    
    # Process the video
    success = face_swapper.process_video(
        input_video_path=input_video,
        output_video_path=output_video,
        target_face_path=target_face,
        show_progress=True
    )
    
    if success:
        print("🎉 Face swap completed successfully!")
        print(f"Check your output video: {output_video}")
        return True
    else:
        print("❌ Face swap failed!")
        return False

def webcam_face_swap_example():
    """Example of real-time face swapping with webcam."""
    print("\n=== Webcam Face Swap Example ===")
    print("This will use your webcam and replace your face with the target face in real-time.")
    print()
    
    target_face = "my_face.jpg"  # Your target face image
    
    if not os.path.exists(target_face):
        print(f"❌ Target face image not found: {target_face}")
        print("Please place your face image and name it 'my_face.jpg'")
        return False
    
    face_swapper = FaceSwapper()
    
    print(f"✓ Target face: {target_face}")
    print("Starting webcam... Press 'q' to quit")
    print()
    
    # Start webcam face swapping
    face_swapper.process_webcam(
        target_face_path=target_face,
        output_video_path="webcam_output.mp4"  # Optional: save the session
    )
    
    print("Webcam session ended.")
    return True

def create_demo_files():
    """Create demo files for testing."""
    print("\n=== Creating Demo Files ===")
    
    # Create a demo face image (placeholder)
    demo_face = cv2.imread("demo_placeholder.jpg")
    if demo_face is None:
        # Create a simple colored image as placeholder
        demo_face = np.ones((400, 400, 3), dtype=np.uint8) * 128
        cv2.putText(demo_face, "Your Face Here", (100, 200), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    cv2.imwrite("my_face.jpg", demo_face)
    print("✓ Created demo face image: my_face.jpg")
    
    # Instructions for video
    print("📹 For the video:")
    print("   - Record a video of yourself or someone else")
    print("   - Save it as 'my_video.mp4' in this directory")
    print("   - The face in 'my_face.jpg' will replace faces in the video")
    print()

if __name__ == "__main__":
    print("Face Swap System - Simple Usage")
    print("=" * 50)
    
    # Check if demo files exist, create if not
    if not os.path.exists("my_face.jpg") or not os.path.exists("my_video.mp4"):
        create_demo_files()
        print("Demo files created. Please:")
        print("1. Replace 'my_face.jpg' with your actual face image")
        print("2. Add your video as 'my_video.mp4'")
        print("3. Run this script again")
        print()
        
        # Ask if user wants to try webcam demo instead
        try:
            choice = input("Would you like to try the webcam demo instead? (y/n): ").lower()
            if choice == 'y':
                webcam_face_swap_example()
        except KeyboardInterrupt:
            print("\nExiting...")
    else:
        # Run the face swap example
        print("Files found! Starting face swap...")
        success = simple_face_swap_example()
        
        if success:
            print("\n" + "=" * 50)
            print("Face swap completed!")
            print("You can now:")
            print("1. Check the output video: output_swapped.mp4")
            print("2. Try the webcam demo by running this script again")
        
        # Offer webcam demo
        try:
            print("\nWould you like to try the webcam demo? (y/n): ", end="")
            choice = input().lower()
            if choice == 'y':
                webcam_face_swap_example()
        except KeyboardInterrupt:
            print("\nExiting...")