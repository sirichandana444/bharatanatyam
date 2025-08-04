import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ImageFilter, ImageEnhance
import matplotlib.pyplot as plt
from typing import Tuple, Optional, List
import os

class FaceAugmentation:
    def __init__(self):
        """Initialize the face augmentation system with MediaPipe face detection."""
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.5
        )
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    
    def load_image(self, image_path: str) -> np.ndarray:
        """Load an image from file path."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    def detect_face(self, image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Detect face in the image and return bounding box."""
        results = self.face_detection.process(image)
        
        if results.detections:
            detection = results.detections[0]
            bbox = detection.location_data.relative_bounding_box
            h, w, _ = image.shape
            
            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            width = int(bbox.width * w)
            height = int(bbox.height * h)
            
            return (x, y, width, height)
        return None
    
    def get_face_landmarks(self, image: np.ndarray) -> Optional[List[Tuple[int, int]]]:
        """Get facial landmarks using MediaPipe."""
        results = self.face_mesh.process(image)
        
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0]
            h, w, _ = image.shape
            landmark_points = []
            
            for landmark in landmarks.landmark:
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                landmark_points.append((x, y))
            
            return landmark_points
        return None
    
    def apply_blur_background(self, image: np.ndarray, blur_strength: int = 15) -> np.ndarray:
        """Apply blur effect to the background while keeping the face sharp."""
        face_bbox = self.detect_face(image)
        if face_bbox is None:
            return image
        
        x, y, w, h = face_bbox
        
        # Create a mask for the face
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.rectangle(mask, (x, y), (x + w, y + h), 255, -1)
        
        # Apply blur to the entire image
        blurred = cv2.GaussianBlur(image, (blur_strength, blur_strength), 0)
        
        # Combine original face with blurred background
        result = image.copy()
        result[mask == 0] = blurred[mask == 0]
        
        return result
    
    def apply_face_filter(self, image: np.ndarray, filter_type: str = "warm") -> np.ndarray:
        """Apply color filters to the face."""
        face_bbox = self.detect_face(image)
        if face_bbox is None:
            return image
        
        x, y, w, h = face_bbox
        
        # Create a mask for the face
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.rectangle(mask, (x, y), (x + w, y + h), 255, -1)
        
        # Apply different filters
        if filter_type == "warm":
            # Warm filter (orange/yellow tint)
            filter_matrix = np.array([[1.2, 0.0, 0.0],
                                    [0.0, 1.1, 0.0],
                                    [0.0, 0.0, 0.8]])
        elif filter_type == "cool":
            # Cool filter (blue tint)
            filter_matrix = np.array([[0.8, 0.0, 0.0],
                                    [0.0, 0.9, 0.0],
                                    [0.0, 0.0, 1.2]])
        elif filter_type == "vintage":
            # Vintage filter (sepia-like)
            filter_matrix = np.array([[0.393, 0.769, 0.189],
                                    [0.349, 0.686, 0.168],
                                    [0.272, 0.534, 0.131]])
        else:
            return image
        
        # Apply filter to face region
        face_region = image[y:y+h, x:x+w]
        filtered_face = cv2.transform(face_region, filter_matrix)
        filtered_face = np.clip(filtered_face, 0, 255).astype(np.uint8)
        
        result = image.copy()
        result[y:y+h, x:x+w] = filtered_face
        
        return result
    
    def apply_face_enhancement(self, image: np.ndarray, brightness: float = 1.1, 
                             contrast: float = 1.2, saturation: float = 1.3) -> np.ndarray:
        """Enhance face features (brightness, contrast, saturation)."""
        face_bbox = self.detect_face(image)
        if face_bbox is None:
            return image
        
        x, y, w, h = face_bbox
        
        # Convert to PIL Image for enhancement
        pil_image = Image.fromarray(image)
        face_region = pil_image.crop((x, y, x + w, y + h))
        
        # Apply enhancements
        enhancer = ImageEnhance.Brightness(face_region)
        face_region = enhancer.enhance(brightness)
        
        enhancer = ImageEnhance.Contrast(face_region)
        face_region = enhancer.enhance(contrast)
        
        enhancer = ImageEnhance.Color(face_region)
        face_region = enhancer.enhance(saturation)
        
        # Convert back to numpy array
        enhanced_face = np.array(face_region)
        
        result = image.copy()
        result[y:y+h, x:x+w] = enhanced_face
        
        return result
    
    def apply_face_effects(self, image: np.ndarray, effect: str = "glow") -> np.ndarray:
        """Apply special effects to the face."""
        face_bbox = self.detect_face(image)
        if face_bbox is None:
            return image
        
        x, y, w, h = face_bbox
        
        if effect == "glow":
            # Create a glow effect around the face
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            cv2.ellipse(mask, (x + w//2, y + h//2), (w//2 + 20, h//2 + 20), 0, 0, 360, 255, -1)
            
            # Create glow effect
            glow = cv2.GaussianBlur(image, (31, 31), 0)
            glow = cv2.addWeighted(glow, 0.3, image, 0.7, 0)
            
            result = image.copy()
            result[mask > 0] = glow[mask > 0]
            
        elif effect == "vignette":
            # Apply vignette effect
            h_img, w_img = image.shape[:2]
            center_x, center_y = x + w//2, y + h//2
            
            # Create vignette mask
            Y, X = np.ogrid[:h_img, :w_img]
            dist_from_center = np.sqrt((X - center_x)**2 + (Y - center_y)**2)
            max_dist = np.sqrt(center_x**2 + center_y**2)
            vignette = 1 - (dist_from_center / max_dist) * 0.5
            vignette = np.clip(vignette, 0.3, 1.0)
            
            result = image.copy()
            for i in range(3):
                result[:, :, i] = image[:, :, i] * vignette
                
        else:
            return image
        
        return result
    
    def apply_face_transformation(self, image: np.ndarray, transformation: str = "mirror") -> np.ndarray:
        """Apply geometric transformations to the face."""
        face_bbox = self.detect_face(image)
        if face_bbox is None:
            return image
        
        x, y, w, h = face_bbox
        
        if transformation == "mirror":
            # Mirror the face horizontally
            face_region = image[y:y+h, x:x+w]
            mirrored_face = cv2.flip(face_region, 1)
            
            result = image.copy()
            result[y:y+h, x:x+w] = mirrored_face
            
        elif transformation == "rotate":
            # Rotate the face slightly
            face_region = image[y:y+h, x:x+w]
            center = (w//2, h//2)
            rotation_matrix = cv2.getRotationMatrix2D(center, 15, 1.0)
            rotated_face = cv2.warpAffine(face_region, rotation_matrix, (w, h))
            
            result = image.copy()
            result[y:y+h, x:x+w] = rotated_face
            
        else:
            return image
        
        return result
    
    def apply_face_overlay(self, image: np.ndarray, overlay_path: str) -> np.ndarray:
        """Apply an overlay image to the face."""
        face_bbox = self.detect_face(image)
        if face_bbox is None:
            return image
        
        x, y, w, h = face_bbox
        
        # Load overlay image
        overlay = cv2.imread(overlay_path, cv2.IMREAD_UNCHANGED)
        if overlay is None:
            return image
        
        # Resize overlay to match face size
        overlay = cv2.resize(overlay, (w, h))
        
        # If overlay has alpha channel, use it for blending
        if overlay.shape[2] == 4:
            alpha = overlay[:, :, 3] / 255.0
            alpha = np.expand_dims(alpha, axis=2)
            
            result = image.copy()
            for i in range(3):
                result[y:y+h, x:x+w, i] = (1 - alpha[:, :, 0]) * image[y:y+h, x:x+w, i] + \
                                         alpha[:, :, 0] * overlay[:, :, i]
        else:
            # Simple overlay without alpha
            result = image.copy()
            result[y:y+h, x:x+w] = overlay
        
        return result
    
    def save_image(self, image: np.ndarray, output_path: str):
        """Save the augmented image."""
        # Convert back to BGR for OpenCV
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, image_bgr)
        print(f"Augmented image saved to: {output_path}")
    
    def display_comparison(self, original: np.ndarray, augmented: np.ndarray, title: str = "Face Augmentation"):
        """Display original and augmented images side by side."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        
        axes[0].imshow(original)
        axes[0].set_title("Original")
        axes[0].axis('off')
        
        axes[1].imshow(augmented)
        axes[1].set_title("Augmented")
        axes[1].axis('off')
        
        plt.suptitle(title)
        plt.tight_layout()
        plt.show()