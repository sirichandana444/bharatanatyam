#!/usr/bin/env python3
"""
Video Face Augmentation System
Supports processing video files with face augmentation
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Tuple, List, Optional, Union
import argparse
import os
from pathlib import Path
import time
from face_augmentation import FaceAugmentation

class VideoFaceAugmentation(FaceAugmentation):
    def __init__(self):
        """Initialize the video face augmentation system."""
        super().__init__()
        self.target_face_encoding = None
        self.target_face_landmarks = None
    
    def load_target_face(self, face_image_path: str) -> bool:
        """
        Load a target face image to use as reference for augmentation.
        
        Args:
            face_image_path: Path to the target face image
            
        Returns:
            True if face was loaded successfully, False otherwise
        """
        if not os.path.exists(face_image_path):
            print(f"Target face image not found: {face_image_path}")
            return False
        
        # Load the target face image
        target_image = cv2.imread(face_image_path)
        if target_image is None:
            print(f"Could not load target face image: {face_image_path}")
            return False
        
        # Detect landmarks in the target face
        self.target_face_landmarks = self.detect_face_landmarks(target_image)
        if self.target_face_landmarks is None:
            print(f"No face detected in target image: {face_image_path}")
            return False
        
        print(f"✓ Target face loaded from: {face_image_path}")
        return True
    
    def augment_frame(self, frame: np.ndarray, 
                     augmentations: List[str] = None,
                     use_target_face: bool = False) -> np.ndarray:
        """
        Apply face augmentation to a single video frame.
        
        Args:
            frame: Input video frame
            augmentations: List of augmentations to apply
            use_target_face: Whether to use target face features
            
        Returns:
            Augmented frame
        """
        if augmentations is None:
            augmentations = ["smooth_skin", "enhance_eyes", "warm_filter"]
        
        # Detect faces in the current frame
        landmarks = self.detect_face_landmarks(frame)
        if landmarks is None:
            return frame  # No face detected, return original frame
        
        result = frame.copy()
        
        # Apply augmentations
        for aug in augmentations:
            if aug == "smooth_skin":
                result = self.smooth_skin(result, landmarks)
            elif aug == "enhance_eyes":
                result = self.enhance_eyes(result, landmarks)
            elif aug == "whiten_teeth":
                result = self.whiten_teeth(result, landmarks)
            elif aug == "makeup":
                result = self.add_makeup(result, landmarks)
            elif aug == "slim_face":
                result = self.adjust_face_shape(result, landmarks)
            elif aug in ["warm_filter", "cool_filter", "vintage_filter", "dramatic_filter"]:
                filter_type = aug.replace("_filter", "")
                result = self.add_filter(result, filter_type)
            elif aug == "face_swap" and use_target_face and self.target_face_landmarks:
                result = self.apply_face_features(result, landmarks, self.target_face_landmarks)
        
        return result
    
    def apply_face_features(self, frame: np.ndarray, 
                           frame_landmarks: List[Tuple[int, int]],
                           target_landmarks: List[Tuple[int, int]]) -> np.ndarray:
        """
        Apply features from target face to the frame face.
        This is a simplified face feature transfer.
        """
        result = frame.copy()
        
        # For now, just apply enhanced makeup based on target face proportions
        # This is a simplified version - full face swapping would require more complex algorithms
        result = self.add_makeup(result, frame_landmarks, 
                               lipstick_color=(200, 100, 150),
                               blush_intensity=0.4)
        
        return result
    
    def process_video(self, input_video_path: str, 
                     output_video_path: str,
                     target_face_path: str = None,
                     augmentations: List[str] = None,
                     show_progress: bool = True) -> bool:
        """
        Process a video file and apply face augmentation to all frames.
        
        Args:
            input_video_path: Path to input video file
            output_video_path: Path to save output video
            target_face_path: Optional path to target face image
            augmentations: List of augmentations to apply
            show_progress: Whether to show processing progress
            
        Returns:
            True if processing was successful, False otherwise
        """
        # Validate input video
        if not os.path.exists(input_video_path):
            print(f"Input video not found: {input_video_path}")
            return False
        
        # Load target face if provided
        use_target_face = False
        if target_face_path:
            use_target_face = self.load_target_face(target_face_path)
            if use_target_face and augmentations and "face_swap" not in augmentations:
                augmentations.append("face_swap")
        
        # Open input video
        cap = cv2.VideoCapture(input_video_path)
        if not cap.isOpened():
            print(f"Could not open video: {input_video_path}")
            return False
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Processing video: {input_video_path}")
        print(f"Resolution: {width}x{height}, FPS: {fps}, Frames: {total_frames}")
        
        # Create output video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Apply face augmentation to the frame
                augmented_frame = self.augment_frame(frame, augmentations, use_target_face)
                
                # Write the augmented frame
                out.write(augmented_frame)
                
                frame_count += 1
                
                # Show progress
                if show_progress and frame_count % 30 == 0:  # Update every 30 frames
                    elapsed_time = time.time() - start_time
                    fps_current = frame_count / elapsed_time if elapsed_time > 0 else 0
                    progress = (frame_count / total_frames) * 100
                    print(f"Progress: {progress:.1f}% ({frame_count}/{total_frames}) - {fps_current:.1f} FPS")
        
        except KeyboardInterrupt:
            print("\nProcessing interrupted by user")
            return False
        
        finally:
            # Clean up
            cap.release()
            out.release()
        
        elapsed_time = time.time() - start_time
        avg_fps = frame_count / elapsed_time if elapsed_time > 0 else 0
        
        print(f"\n✓ Video processing completed!")
        print(f"Processed {frame_count} frames in {elapsed_time:.1f}s (avg {avg_fps:.1f} FPS)")
        print(f"Output saved to: {output_video_path}")
        
        return True
    
    def process_webcam(self, target_face_path: str = None,
                      augmentations: List[str] = None,
                      output_video_path: str = None) -> None:
        """
        Process webcam feed in real-time with face augmentation.
        
        Args:
            target_face_path: Optional path to target face image
            augmentations: List of augmentations to apply
            output_video_path: Optional path to save output video
        """
        # Load target face if provided
        use_target_face = False
        if target_face_path:
            use_target_face = self.load_target_face(target_face_path)
            if use_target_face and augmentations and "face_swap" not in augmentations:
                augmentations.append("face_swap")
        
        # Open webcam
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Could not open webcam")
            return
        
        # Set webcam resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Setup video writer if output path provided
        out = None
        if output_video_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_video_path, fourcc, 20.0, (640, 480))
        
        print("Webcam face augmentation started. Press 'q' to quit.")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Apply face augmentation
                augmented_frame = self.augment_frame(frame, augmentations, use_target_face)
                
                # Display the frame
                cv2.imshow('Face Augmentation - Press Q to quit', augmented_frame)
                
                # Save frame if output video specified
                if out:
                    out.write(augmented_frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        except KeyboardInterrupt:
            print("\nWebcam processing interrupted")
        
        finally:
            # Clean up
            cap.release()
            if out:
                out.release()
            cv2.destroyAllWindows()
        
        if output_video_path:
            print(f"Webcam recording saved to: {output_video_path}")

def main():
    """Command line interface for video face augmentation."""
    parser = argparse.ArgumentParser(description="Video Face Augmentation Tool")
    
    # Input/Output arguments
    parser.add_argument("-i", "--input", help="Input video file path")
    parser.add_argument("-o", "--output", help="Output video file path")
    parser.add_argument("-f", "--face", help="Target face image path")
    
    # Mode selection
    parser.add_argument("--webcam", action="store_true", 
                       help="Use webcam input instead of video file")
    
    # Augmentation options
    parser.add_argument("-a", "--augmentations", nargs="+", 
                       choices=["smooth_skin", "enhance_eyes", "whiten_teeth", 
                               "makeup", "slim_face", "warm_filter", "cool_filter", 
                               "vintage_filter", "dramatic_filter", "face_swap"],
                       default=["smooth_skin", "enhance_eyes", "warm_filter"],
                       help="Augmentations to apply")
    
    # Display options
    parser.add_argument("--no-progress", action="store_true",
                       help="Don't show processing progress")
    
    args = parser.parse_args()
    
    # Initialize video face augmentation
    video_face_aug = VideoFaceAugmentation()
    
    try:
        if args.webcam:
            # Webcam mode
            print("Starting webcam face augmentation...")
            video_face_aug.process_webcam(
                target_face_path=args.face,
                augmentations=args.augmentations,
                output_video_path=args.output
            )
        else:
            # Video file mode
            if not args.input:
                print("Error: Input video file is required (use -i option)")
                return 1
            
            if not args.output:
                # Generate output filename
                input_path = Path(args.input)
                args.output = str(input_path.with_stem(f"{input_path.stem}_augmented"))
            
            print("Processing video file...")
            success = video_face_aug.process_video(
                input_video_path=args.input,
                output_video_path=args.output,
                target_face_path=args.face,
                augmentations=args.augmentations,
                show_progress=not args.no_progress
            )
            
            if not success:
                return 1
        
        print("Video face augmentation completed successfully!")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())