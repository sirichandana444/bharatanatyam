# Face Swap Video System

A powerful face swapping system that replaces faces in videos with a target face from an image. Perfect for creating deepfakes, face replacement videos, and augmented reality applications.

## 🚀 Features

- **Video Face Swapping**: Replace faces in any video with your target face
- **Real-time Webcam**: Live face swapping through your webcam
- **High Quality Results**: Uses MediaPipe landmarks and Delaunay triangulation for seamless face blending
- **Multiple Formats**: Supports various video formats (MP4, AVI, MOV, etc.)
- **Progress Tracking**: Real-time processing progress with FPS monitoring
- **Preview Mode**: See results before processing the entire video

## 📋 Requirements

- Python 3.7+
- OpenCV
- MediaPipe
- NumPy
- SciPy
- dlib

## 🛠️ Installation

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **For dlib installation issues (if any):**
```bash
# On Ubuntu/Debian:
sudo apt-get install cmake
sudo apt-get install libopenblas-dev liblapack-dev
sudo apt-get install libx11-dev libgtk-3-dev

# On macOS:
brew install cmake
brew install openblas

# Then install dlib:
pip install dlib
```

## 🎯 Quick Start

### Method 1: Simple Face Swap (Recommended for beginners)

1. **Prepare your files:**
   - Place your target face image as `my_face.jpg`
   - Place your input video as `my_video.mp4`

2. **Run the simple example:**
```bash
python simple_face_swap_example.py
```

### Method 2: Command Line Interface

**Basic face swap:**
```bash
python face_swap_video.py -i input_video.mp4 -f target_face.jpg -o output_video.mp4
```

**With preview:**
```bash
python face_swap_video.py -i input_video.mp4 -f target_face.jpg --preview
```

**Real-time webcam:**
```bash
python face_swap_video.py --webcam -f target_face.jpg -o webcam_output.mp4
```

## 📖 Detailed Usage

### Command Line Arguments

```
Required:
  -i, --input    Input video file path
  -f, --face     Target face image path to swap into video

Optional:
  -o, --output   Output video file path (default: input_faceswapped.mp4)
  --webcam       Use webcam instead of video file
  --preview      Show preview of face swap on first frame
  --no-progress  Don't show processing progress
```

### Examples

**1. Basic Face Swap:**
```bash
# Replace faces in "party_video.mp4" with the face from "my_face.jpg"
python face_swap_video.py -i party_video.mp4 -f my_face.jpg
```

**2. Custom Output Name:**
```bash
python face_swap_video.py -i input.mp4 -f target.jpg -o my_output.mp4
```

**3. Preview First:**
```bash
# See how the face swap looks on the first frame before processing
python face_swap_video.py -i video.mp4 -f face.jpg --preview
```

**4. Real-time Webcam:**
```bash
# Use your webcam with real-time face swapping
python face_swap_video.py --webcam -f celebrity_face.jpg
```

## 🎨 Programmatic Usage

```python
from face_swap_video import FaceSwapper

# Initialize the face swapper
face_swapper = FaceSwapper()

# Process a video
success = face_swapper.process_video(
    input_video_path="my_video.mp4",
    output_video_path="output.mp4", 
    target_face_path="my_face.jpg",
    show_progress=True
)

if success:
    print("Face swap completed!")
```

## 📁 File Structure

```
face-swap-system/
├── face_swap_video.py           # Main face swapping system
├── simple_face_swap_example.py  # Simple usage example
├── face_augmentation.py         # Face enhancement features
├── video_face_augmentation.py   # Video processing with augmentation
├── example_usage.py             # General usage examples
├── requirements.txt             # Python dependencies
├── README.md                    # This file
└── faceaugumentation           # Original file (empty)
```

## 🎯 How It Works

1. **Face Detection**: Uses MediaPipe to detect facial landmarks in both target image and video frames
2. **Triangulation**: Creates Delaunay triangulation of facial landmarks for precise mapping
3. **Warping**: Warps triangular regions from target face to match the geometry of detected faces
4. **Blending**: Uses seamless cloning and masking for natural-looking results
5. **Output**: Saves processed frames to create the final swapped video

## 🔧 Troubleshooting

### Common Issues:

**1. "No face detected" error:**
- Ensure the face in your target image is clearly visible and well-lit
- Try using a higher resolution image
- Make sure the face is facing forward

**2. Poor quality results:**
- Use high-resolution target face images
- Ensure good lighting in both target image and video
- Try different target face angles

**3. Slow processing:**
- Reduce video resolution if needed
- Use shorter video clips for testing
- Consider using fewer video frames

**4. Installation errors:**
- Make sure you have Python 3.7+
- Install cmake before installing dlib
- On Windows, consider using conda instead of pip

### Performance Tips:

- **Target Face Quality**: Use high-resolution, well-lit images with clear facial features
- **Video Quality**: Higher resolution videos give better results but take longer to process
- **Processing Speed**: Expect 1-5 FPS processing speed depending on your hardware

## 🚨 Important Notes

- **Ethical Use**: This tool should be used responsibly and ethically
- **Consent**: Always have permission from people whose faces you're using
- **Legal**: Be aware of local laws regarding deepfakes and manipulated media
- **Quality**: Results depend heavily on the quality of input images and videos

## 🔄 Advanced Features

The system also includes additional face augmentation features in `face_augmentation.py`:

- Skin smoothing
- Eye enhancement
- Teeth whitening
- Virtual makeup application
- Face slimming
- Color filters

## 📱 Example Workflow

1. **Prepare inputs:**
   ```
   my_face.jpg     ← Your target face (high quality, well-lit)
   my_video.mp4    ← Video where you want to replace faces
   ```

2. **Run face swap:**
   ```bash
   python simple_face_swap_example.py
   ```

3. **Check output:**
   ```
   output_swapped.mp4  ← Your face-swapped video!
   ```

## 🤝 Contributing

Feel free to contribute improvements, bug fixes, or new features!

## ⚖️ Disclaimer

This software is for educational and research purposes. Users are responsible for ensuring ethical and legal use of face swapping technology. Always respect privacy and obtain proper consent before processing someone's image or video.