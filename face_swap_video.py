#!/usr/bin/env python3
"""
Face Swap Video System
Replaces faces in video with a target face from an image
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Tuple, List, Optional
import argparse
import os
from pathlib import Path
import time
import dlib

class FaceSwapper:
    def __init__(self):
        """Initialize the face swapping system."""
        # Initialize MediaPipe face detection and landmarks
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=0.5
        )
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Store target face data
        self.target_face = None
        self.target_landmarks = None
        self.target_face_aligned = None
        
    def detect_landmarks(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Detect facial landmarks using MediaPipe."""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_image)
        
        if results.multi_face_landmarks:
            landmarks = []
            face_landmarks = results.multi_face_landmarks[0]
            h, w = image.shape[:2]
            
            for landmark in face_landmarks.landmark:
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                landmarks.append([x, y])
            
            return np.array(landmarks)
        return None
    
    def load_target_face(self, face_image_path: str) -> bool:
        """
        Load and prepare the target face for swapping.
        
        Args:
            face_image_path: Path to the target face image
            
        Returns:
            True if successful, False otherwise
        """
        if not os.path.exists(face_image_path):
            print(f"Target face image not found: {face_image_path}")
            return False
        
        # Load the target face image
        self.target_face = cv2.imread(face_image_path)
        if self.target_face is None:
            print(f"Could not load target face image: {face_image_path}")
            return False
        
        # Detect landmarks in target face
        self.target_landmarks = self.detect_landmarks(self.target_face)
        if self.target_landmarks is None:
            print(f"No face detected in target image: {face_image_path}")
            return False
        
        print(f"✓ Target face loaded from: {face_image_path}")
        return True
    
    def get_face_mask(self, image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        """Create a face mask from landmarks."""
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        
        # Use face oval landmarks (approximate face boundary)
        face_oval = [
            10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
            397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
            172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
        ]
        
        if len(landmarks) >= max(face_oval):
            face_points = landmarks[face_oval]
            cv2.fillPoly(mask, [face_points], 255)
        
        return mask
    
    def apply_affine_transform(self, src: np.ndarray, src_tri: np.ndarray, 
                              dst_tri: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
        """Apply affine transformation to align faces."""
        # Get affine transformation matrix
        warp_mat = cv2.getAffineTransform(np.float32(src_tri), np.float32(dst_tri))
        
        # Apply transformation
        dst = cv2.warpAffine(src, warp_mat, (size[0], size[1]), 
                           None, flags=cv2.INTER_LINEAR, 
                           borderMode=cv2.BORDER_REFLECT_101)
        
        return dst
    
    def warp_triangle(self, img1: np.ndarray, img2: np.ndarray, 
                     t1: np.ndarray, t2: np.ndarray) -> None:
        """Warp triangular regions between images."""
        # Find bounding rectangle for each triangle
        r1 = cv2.boundingRect(np.float32([t1]))
        r2 = cv2.boundingRect(np.float32([t2]))
        
        # Offset points by left top corner of the respective rectangles
        t1_rect = []
        t2_rect = []
        
        for i in range(0, 3):
            t1_rect.append(((t1[i][0] - r1[0]), (t1[i][1] - r1[1])))
            t2_rect.append(((t2[i][0] - r2[0]), (t2[i][1] - r2[1])))
        
        # Get mask by filling triangle
        mask = np.zeros((r2[3], r2[2], 3), dtype=np.float32)
        cv2.fillConvexPoly(mask, np.int32(t2_rect), (1.0, 1.0, 1.0), 16, 0)
        
        # Apply warpAffine to small rectangular patches
        img1_rect = img1[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]]
        
        size = (r2[2], r2[3])
        img2_rect = self.apply_affine_transform(img1_rect, t1_rect, t2_rect, size)
        
        img2_rect = img2_rect * mask
        
        # Copy triangular region of the rectangular patch to the output image
        img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] * ((1.0, 1.0, 1.0) - mask)
        img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] + img2_rect
    
    def get_delaunay_triangulation(self, landmarks: np.ndarray, size: Tuple[int, int]) -> List[Tuple[int, int, int]]:
        """Get Delaunay triangulation of facial landmarks."""
        # Create rectangle to bound all points
        rect = (0, 0, size[0], size[1])
        
        # Create an instance of Subdiv2D
        subdiv = cv2.Subdiv2D(rect)
        
        # Insert landmarks into subdiv
        for point in landmarks:
            subdiv.insert((int(point[0]), int(point[1])))
        
        # Get triangulation
        triangle_list = subdiv.getTriangleList()
        
        # Find the indices of triangles
        triangles = []
        for triangle in triangle_list:
            # Get points of triangle
            pt1 = (int(triangle[0]), int(triangle[1]))
            pt2 = (int(triangle[2]), int(triangle[3]))
            pt3 = (int(triangle[4]), int(triangle[5]))
            
            # Find indices of points in landmarks array
            indices = []
            for pt in [pt1, pt2, pt3]:
                for i, landmark in enumerate(landmarks):
                    if abs(landmark[0] - pt[0]) < 1 and abs(landmark[1] - pt[1]) < 1:
                        indices.append(i)
                        break
            
            if len(indices) == 3:
                triangles.append(tuple(indices))
        
        return triangles
    
    def swap_faces(self, frame: np.ndarray) -> np.ndarray:
        """
        Swap face in frame with target face.
        
        Args:
            frame: Input video frame
            
        Returns:
            Frame with swapped face
        """
        if self.target_face is None or self.target_landmarks is None:
            return frame
        
        # Detect face in current frame
        frame_landmarks = self.detect_landmarks(frame)
        if frame_landmarks is None:
            return frame  # No face detected
        
        # Get image dimensions
        h, w = frame.shape[:2]
        target_h, target_w = self.target_face.shape[:2]
        
        # Create output image
        output = frame.copy().astype(np.float32)
        
        # Get Delaunay triangulation for target face
        triangles = self.get_delaunay_triangulation(self.target_landmarks, (target_w, target_h))
        
        # Warp each triangle from target face to frame face
        for triangle in triangles:
            if len(triangle) == 3:
                # Get triangle points
                t1 = [self.target_landmarks[triangle[0]], 
                      self.target_landmarks[triangle[1]], 
                      self.target_landmarks[triangle[2]]]
                t2 = [frame_landmarks[triangle[0]], 
                      frame_landmarks[triangle[1]], 
                      frame_landmarks[triangle[2]]]
                
                # Warp triangle
                self.warp_triangle(self.target_face.astype(np.float32), output, t1, t2)
        
        # Create seamless clone mask
        mask = self.get_face_mask(frame, frame_landmarks)
        
        # Seamless cloning for better blending
        output = output.astype(np.uint8)
        
        # Find center of face for seamless cloning
        center = np.mean(frame_landmarks, axis=0).astype(int)
        center = tuple(center)
        
        try:
            # Apply seamless cloning
            result = cv2.seamlessClone(output, frame, mask, center, cv2.NORMAL_CLONE)
        except:
            # Fallback to simple blending if seamless clone fails
            mask_3d = np.stack([mask] * 3, axis=2) / 255.0
            result = (output * mask_3d + frame * (1 - mask_3d)).astype(np.uint8)
        
        return result
    
    def process_video(self, input_video_path: str, output_video_path: str, 
                     target_face_path: str, show_progress: bool = True) -> bool:
        """
        Process video and swap faces.
        
        Args:
            input_video_path: Path to input video
            output_video_path: Path to output video
            target_face_path: Path to target face image
            show_progress: Whether to show progress
            
        Returns:
            True if successful, False otherwise
        """
        # Load target face
        if not self.load_target_face(target_face_path):
            return False
        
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
                
                # Swap faces in the frame
                swapped_frame = self.swap_faces(frame)
                
                # Write the frame
                out.write(swapped_frame)
                
                frame_count += 1
                
                # Show progress
                if show_progress and frame_count % 30 == 0:
                    elapsed_time = time.time() - start_time
                    fps_current = frame_count / elapsed_time if elapsed_time > 0 else 0
                    progress = (frame_count / total_frames) * 100
                    print(f"Progress: {progress:.1f}% ({frame_count}/{total_frames}) - {fps_current:.1f} FPS")
        
        except KeyboardInterrupt:
            print("\nProcessing interrupted by user")
            return False
        
        finally:
            cap.release()
            out.release()
        
        elapsed_time = time.time() - start_time
        avg_fps = frame_count / elapsed_time if elapsed_time > 0 else 0
        
        print(f"\n✓ Face swap completed!")
        print(f"Processed {frame_count} frames in {elapsed_time:.1f}s (avg {avg_fps:.1f} FPS)")
        print(f"Output saved to: {output_video_path}")
        
        return True
    
    def process_webcam(self, target_face_path: str, output_video_path: str = None) -> None:
        """
        Process webcam with real-time face swapping.
        
        Args:
            target_face_path: Path to target face image
            output_video_path: Optional path to save output video
        """
        # Load target face
        if not self.load_target_face(target_face_path):
            return
        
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
        
        print("Real-time face swapping started. Press 'q' to quit.")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Flip frame for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Swap faces
                swapped_frame = self.swap_faces(frame)
                
                # Display
                cv2.imshow('Face Swap - Press Q to quit', swapped_frame)
                
                # Save frame if output video specified
                if out:
                    out.write(swapped_frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        except KeyboardInterrupt:
            print("\nWebcam processing interrupted")
        
        finally:
            cap.release()
            if out:
                out.release()
            cv2.destroyAllWindows()
        
        if output_video_path:
            print(f"Webcam recording saved to: {output_video_path}")

def main():
    """Command line interface for face swapping."""
    parser = argparse.ArgumentParser(description="Face Swap Video Tool")
    
    # Required arguments
    parser.add_argument("-i", "--input", required=True, 
                       help="Input video file path")
    parser.add_argument("-f", "--face", required=True,
                       help="Target face image path to swap into video")
    parser.add_argument("-o", "--output", 
                       help="Output video file path (default: input_faceswapped.mp4)")
    
    # Optional arguments
    parser.add_argument("--webcam", action="store_true", 
                       help="Use webcam instead of video file")
    parser.add_argument("--no-progress", action="store_true",
                       help="Don't show processing progress")
    parser.add_argument("--preview", action="store_true",
                       help="Show preview of face swap on first frame")
    
    args = parser.parse_args()
    
    # Generate output filename if not provided
    if not args.output:
        if args.webcam:
            args.output = "webcam_faceswap.mp4"
        else:
            input_path = Path(args.input)
            args.output = str(input_path.with_stem(f"{input_path.stem}_faceswapped"))
    
    # Initialize face swapper
    face_swapper = FaceSwapper()
    
    try:
        if args.webcam:
            print("Starting webcam face swapping...")
            face_swapper.process_webcam(args.face, args.output)
        else:
            # Preview mode
            if args.preview:
                print("Generating preview...")
                # Load target face
                if face_swapper.load_target_face(args.face):
                    # Process first frame
                    cap = cv2.VideoCapture(args.input)
                    if cap.isOpened():
                        ret, frame = cap.read()
                        if ret:
                            swapped = face_swapper.swap_faces(frame)
                            
                            # Resize for display
                            height = 600
                            if frame.shape[0] > height:
                                scale = height / frame.shape[0]
                                new_width = int(frame.shape[1] * scale)
                                frame = cv2.resize(frame, (new_width, height))
                                swapped = cv2.resize(swapped, (new_width, height))
                            
                            # Show comparison
                            comparison = np.hstack([frame, swapped])
                            cv2.imshow("Original vs Face Swapped (Press any key to continue)", comparison)
                            cv2.waitKey(0)
                            cv2.destroyAllWindows()
                        cap.release()
            
            # Process video
            print("Processing video file...")
            success = face_swapper.process_video(
                args.input, args.output, args.face, 
                show_progress=not args.no_progress
            )
            
            if not success:
                return 1
        
        print("Face swapping completed successfully!")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())