import cv2
import numpy as np
import mediapipe as mp
from typing import Tuple, List, Optional
import argparse
import os
from scipy.ndimage import gaussian_filter

class FaceAugmentation:
    def __init__(self):
        """Initialize the face augmentation system with MediaPipe face detection and landmarks."""
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Initialize face detection and mesh
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=0.5
        )
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    
    def detect_face_landmarks(self, image: np.ndarray) -> Optional[List[Tuple[int, int]]]:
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
                landmarks.append((x, y))
            
            return landmarks
        return None
    
    def smooth_skin(self, image: np.ndarray, landmarks: List[Tuple[int, int]], 
                   intensity: float = 0.7) -> np.ndarray:
        """Apply skin smoothing effect."""
        # Create a mask for the face region
        face_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        
        # Define face contour indices (approximate face boundary)
        face_contour_indices = list(range(0, 17)) + list(range(172, 136, -1))
        if len(landmarks) > max(face_contour_indices):
            face_points = np.array([landmarks[i] for i in face_contour_indices])
            cv2.fillPoly(face_mask, [face_points], 255)
        
        # Apply bilateral filter for skin smoothing
        smoothed = cv2.bilateralFilter(image, 15, 80, 80)
        
        # Blend the smoothed image with the original using the face mask
        face_mask_3d = np.stack([face_mask] * 3, axis=2) / 255.0
        result = image * (1 - face_mask_3d * intensity) + smoothed * face_mask_3d * intensity
        
        return result.astype(np.uint8)
    
    def enhance_eyes(self, image: np.ndarray, landmarks: List[Tuple[int, int]], 
                    brightness: float = 1.2, contrast: float = 1.1) -> np.ndarray:
        """Enhance eye brightness and contrast."""
        result = image.copy()
        
        # Eye landmark indices (approximate)
        left_eye_indices = list(range(362, 382)) + list(range(384, 386))
        right_eye_indices = list(range(33, 53)) + list(range(133, 144))
        
        for eye_indices in [left_eye_indices, right_eye_indices]:
            if len(landmarks) > max(eye_indices, default=0):
                # Get eye region
                eye_points = np.array([landmarks[i] for i in eye_indices if i < len(landmarks)])
                if len(eye_points) > 0:
                    # Create eye mask
                    eye_mask = np.zeros(image.shape[:2], dtype=np.uint8)
                    cv2.fillPoly(eye_mask, [eye_points], 255)
                    
                    # Enhance the eye region
                    eye_region = image[eye_mask > 0]
                    if len(eye_region) > 0:
                        enhanced = np.clip(eye_region * brightness * contrast, 0, 255)
                        result[eye_mask > 0] = enhanced
        
        return result
    
    def whiten_teeth(self, image: np.ndarray, landmarks: List[Tuple[int, int]], 
                    intensity: float = 0.3) -> np.ndarray:
        """Apply teeth whitening effect."""
        result = image.copy()
        
        # Mouth landmark indices (approximate)
        mouth_indices = list(range(61, 68)) + list(range(291, 298))
        
        if len(landmarks) > max(mouth_indices, default=0):
            mouth_points = np.array([landmarks[i] for i in mouth_indices if i < len(landmarks)])
            if len(mouth_points) > 0:
                # Create mouth mask
                mouth_mask = np.zeros(image.shape[:2], dtype=np.uint8)
                cv2.fillPoly(mouth_mask, [mouth_points], 255)
                
                # Convert to HSV for selective whitening
                hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV)
                
                # Increase value (brightness) in mouth region
                mouth_region = mouth_mask > 0
                hsv[mouth_region, 2] = np.clip(
                    hsv[mouth_region, 2] * (1 + intensity), 0, 255
                )
                
                result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
        return result
    
    def add_makeup(self, image: np.ndarray, landmarks: List[Tuple[int, int]], 
                  lipstick_color: Tuple[int, int, int] = (180, 60, 120),
                  blush_intensity: float = 0.3) -> np.ndarray:
        """Apply virtual makeup (lipstick and blush)."""
        result = image.copy()
        
        # Apply lipstick
        lip_indices = list(range(61, 81)) + list(range(291, 311))
        if len(landmarks) > max(lip_indices, default=0):
            lip_points = np.array([landmarks[i] for i in lip_indices if i < len(landmarks)])
            if len(lip_points) > 0:
                lip_mask = np.zeros(image.shape[:2], dtype=np.uint8)
                cv2.fillPoly(lip_mask, [lip_points], 255)
                
                # Apply lipstick color
                lip_region = lip_mask > 0
                result[lip_region] = cv2.addWeighted(
                    result[lip_region], 0.7,
                    np.full_like(result[lip_region], lipstick_color), 0.3, 0
                )
        
        # Apply blush to cheeks
        cheek_indices = [116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 142, 36, 205, 206, 207, 213, 192, 147, 123, 116, 117, 118, 119, 214]
        if len(landmarks) > max(cheek_indices, default=0):
            for side_offset in [0, 100]:  # Left and right cheek
                cheek_points = []
                for idx in cheek_indices:
                    if idx + side_offset < len(landmarks):
                        cheek_points.append(landmarks[idx + side_offset])
                
                if len(cheek_points) > 3:
                    cheek_points = np.array(cheek_points)
                    cheek_mask = np.zeros(image.shape[:2], dtype=np.uint8)
                    cv2.fillPoly(cheek_mask, [cheek_points], 255)
                    
                    # Apply blush effect
                    blush_color = (150, 100, 150)  # Pink blush
                    cheek_region = cheek_mask > 0
                    result[cheek_region] = cv2.addWeighted(
                        result[cheek_region], 1 - blush_intensity,
                        np.full_like(result[cheek_region], blush_color), blush_intensity, 0
                    )
        
        return result
    
    def adjust_face_shape(self, image: np.ndarray, landmarks: List[Tuple[int, int]], 
                         slim_factor: float = 0.95) -> np.ndarray:
        """Apply subtle face slimming effect."""
        if not landmarks or len(landmarks) < 468:
            return image
        
        h, w = image.shape[:2]
        result = image.copy()
        
        # Create a distortion map for face slimming
        map_x = np.arange(w, dtype=np.float32)
        map_y = np.arange(h, dtype=np.float32)
        map_x, map_y = np.meshgrid(map_x, map_y)
        
        # Get face center
        face_center_x = np.mean([pt[0] for pt in landmarks])
        face_center_y = np.mean([pt[1] for pt in landmarks])
        
        # Apply radial distortion for slimming effect
        dx = map_x - face_center_x
        dy = map_y - face_center_y
        distance = np.sqrt(dx**2 + dy**2)
        
        # Create slimming effect
        max_distance = min(w, h) * 0.3
        factor = np.where(distance < max_distance, 
                         slim_factor + (1 - slim_factor) * (distance / max_distance), 1.0)
        
        map_x = face_center_x + dx * factor
        map_y = face_center_y + dy * factor
        
        # Apply the transformation
        result = cv2.remap(result, map_x, map_y, cv2.INTER_LINEAR)
        
        return result
    
    def add_filter(self, image: np.ndarray, filter_type: str = "warm") -> np.ndarray:
        """Apply color filters to the image."""
        result = image.copy().astype(np.float32)
        
        if filter_type == "warm":
            # Warm filter - increase red and yellow tones
            result[:, :, 0] *= 1.1  # Blue
            result[:, :, 1] *= 1.05  # Green
            result[:, :, 2] *= 1.2   # Red
        elif filter_type == "cool":
            # Cool filter - increase blue tones
            result[:, :, 0] *= 1.2   # Blue
            result[:, :, 1] *= 1.05  # Green
            result[:, :, 2] *= 0.95  # Red
        elif filter_type == "vintage":
            # Vintage filter - sepia-like effect
            result[:, :, 0] *= 0.8
            result[:, :, 1] *= 0.9
            result[:, :, 2] *= 1.1
        elif filter_type == "dramatic":
            # Dramatic filter - increase contrast
            result = cv2.convertScaleAbs(result, alpha=1.3, beta=-30)
            return result
        
        return np.clip(result, 0, 255).astype(np.uint8)
    
    def augment_face(self, image_path: str, output_path: str = None, 
                    augmentations: List[str] = None) -> np.ndarray:
        """
        Apply selected face augmentations to an input image.
        
        Args:
            image_path: Path to input image
            output_path: Path to save augmented image (optional)
            augmentations: List of augmentations to apply
        
        Returns:
            Augmented image as numpy array
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        # Detect face landmarks
        landmarks = self.detect_face_landmarks(image)
        if landmarks is None:
            print("No face detected in the image")
            return image
        
        result = image.copy()
        
        # Apply default augmentations if none specified
        if augmentations is None:
            augmentations = ["smooth_skin", "enhance_eyes", "warm_filter"]
        
        # Apply selected augmentations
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
        
        # Save result if output path provided
        if output_path:
            cv2.imwrite(output_path, result)
            print(f"Augmented image saved to {output_path}")
        
        return result

def main():
    """Command line interface for face augmentation."""
    parser = argparse.ArgumentParser(description="Face Augmentation Tool")
    parser.add_argument("input_image", help="Path to input image")
    parser.add_argument("-o", "--output", help="Path to output image")
    parser.add_argument("-a", "--augmentations", nargs="+", 
                       choices=["smooth_skin", "enhance_eyes", "whiten_teeth", 
                               "makeup", "slim_face", "warm_filter", "cool_filter", 
                               "vintage_filter", "dramatic_filter"],
                       default=["smooth_skin", "enhance_eyes", "warm_filter"],
                       help="Augmentations to apply")
    parser.add_argument("--preview", action="store_true", 
                       help="Show preview window")
    
    args = parser.parse_args()
    
    # Initialize face augmentation
    face_aug = FaceAugmentation()
    
    try:
        # Apply augmentations
        result = face_aug.augment_face(
            args.input_image, 
            args.output, 
            args.augmentations
        )
        
        # Show preview if requested
        if args.preview:
            # Load original for comparison
            original = cv2.imread(args.input_image)
            
            # Resize images for display if too large
            height = 600
            if original.shape[0] > height:
                scale = height / original.shape[0]
                new_width = int(original.shape[1] * scale)
                original = cv2.resize(original, (new_width, height))
                result = cv2.resize(result, (new_width, height))
            
            # Create side-by-side comparison
            comparison = np.hstack([original, result])
            
            cv2.imshow("Original vs Augmented", comparison)
            print("Press any key to close preview...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
        print("Face augmentation completed successfully!")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())