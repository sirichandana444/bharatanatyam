# Face Augmentation Tool

A comprehensive Python tool for applying various augmentations to face images using computer vision and machine learning techniques.

## Features

- **Face Detection**: Automatic face detection using MediaPipe
- **Background Blur**: Blur the background while keeping the face sharp
- **Color Filters**: Apply warm, cool, and vintage color filters
- **Face Enhancement**: Adjust brightness, contrast, and saturation
- **Special Effects**: Apply glow and vignette effects
- **Geometric Transformations**: Mirror and rotate faces
- **Overlay Support**: Apply custom overlay images to faces

## Installation

1. **Clone or download this repository**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation**:
   ```bash
   python -c "import cv2, mediapipe, numpy; print('All dependencies installed successfully!')"
   ```

## Usage

### Command Line Interface

The tool provides a command-line interface for easy use:

```bash
# Basic usage with default enhancement
python main.py your_face_image.jpg

# Apply background blur
python main.py your_face_image.jpg --effect blur_background --blur-strength 20

# Apply warm color filter
python main.py your_face_image.jpg --effect filter --filter-type warm

# Apply face enhancement with custom parameters
python main.py your_face_image.jpg --effect enhancement --brightness 1.2 --contrast 1.3 --saturation 1.4

# Apply glow effect
python main.py your_face_image.jpg --effect effects --special-effect glow

# Mirror the face
python main.py your_face_image.jpg --effect transformation --transformation mirror

# Display comparison
python main.py your_face_image.jpg --effect enhancement --display
```

### Command Line Options

- `input_image`: Path to the input face image (required)
- `--output, -o`: Output path for the augmented image (default: `augmented_face.jpg`)
- `--effect, -e`: Type of augmentation to apply:
  - `blur_background`: Blur the background
  - `filter`: Apply color filters
  - `enhancement`: Enhance face features
  - `effects`: Apply special effects
  - `transformation`: Apply geometric transformations
  - `overlay`: Apply overlay image
- `--filter-type`: Filter type for color filters (`warm`, `cool`, `vintage`)
- `--blur-strength`: Blur strength for background blur (default: 15)
- `--brightness`: Brightness enhancement factor (default: 1.1)
- `--contrast`: Contrast enhancement factor (default: 1.2)
- `--saturation`: Saturation enhancement factor (default: 1.3)
- `--special-effect`: Special effect type (`glow`, `vignette`)
- `--transformation`: Transformation type (`mirror`, `rotate`)
- `--overlay-path`: Path to overlay image for overlay effect
- `--display`: Display comparison of original and augmented images

### Programmatic Usage

You can also use the `FaceAugmentation` class directly in your Python code:

```python
from face_augmentation import FaceAugmentation

# Initialize the system
face_aug = FaceAugmentation()

# Load an image
image = face_aug.load_image("your_face_image.jpg")

# Apply different augmentations
blurred = face_aug.apply_blur_background(image, blur_strength=20)
warm_filtered = face_aug.apply_face_filter(image, "warm")
enhanced = face_aug.apply_face_enhancement(image, brightness=1.2, contrast=1.3, saturation=1.4)
glow_effect = face_aug.apply_face_effects(image, "glow")
mirrored = face_aug.apply_face_transformation(image, "mirror")

# Save results
face_aug.save_image(blurred, "blurred_face.jpg")
face_aug.save_image(warm_filtered, "warm_filtered_face.jpg")
face_aug.save_image(enhanced, "enhanced_face.jpg")
face_aug.save_image(glow_effect, "glow_face.jpg")
face_aug.save_image(mirrored, "mirrored_face.jpg")

# Display comparison
face_aug.display_comparison(image, enhanced, "Face Enhancement")
```

### Example Script

Run the example script to see all augmentations applied to a sample image:

```bash
python example.py
```

**Note**: You'll need to provide your own face image named `input_face.jpg` in the current directory, or modify the script to point to your image.

## Supported Image Formats

The tool supports common image formats including:
- JPEG (.jpg, .jpeg)
- PNG (.png)
- BMP (.bmp)
- TIFF (.tiff)

## Requirements

- Python 3.7+
- OpenCV 4.8+
- MediaPipe 0.10+
- NumPy 1.24+
- Pillow 10.0+
- Matplotlib 3.7+
- scikit-image 0.21+

## Troubleshooting

### Common Issues

1. **"No face detected" error**:
   - Ensure the image contains a clear, front-facing face
   - Try with a higher resolution image
   - Make sure the face is well-lit and not heavily obscured

2. **Installation issues with dlib**:
   - On Windows: Install Visual Studio Build Tools
   - On Linux: Install `cmake` and `build-essential`
   - On macOS: Install Xcode Command Line Tools

3. **Memory issues with large images**:
   - Resize your input image to a reasonable size (e.g., 1920x1080 or smaller)
   - The tool works best with images where the face is clearly visible

### Performance Tips

- Use images with clear, well-lit faces for best results
- For batch processing, consider resizing images to reduce memory usage
- The tool is optimized for single face detection; for multiple faces, only the first detected face will be processed

## License

This project is open source and available under the MIT License.

## Contributing

Feel free to contribute by:
- Reporting bugs
- Suggesting new features
- Submitting pull requests
- Improving documentation

## Acknowledgments

- MediaPipe for face detection and landmark detection
- OpenCV for computer vision operations
- The open-source community for various image processing techniques