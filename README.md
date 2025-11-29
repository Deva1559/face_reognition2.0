# Face Recognition System - Sunni Project

A real-time face recognition system that identifies three people (Abishek, Deva, and Vinoth) using computer vision.

## Features

- ✅ Train on custom dataset with multiple images per person
- ✅ Real-time face detection and recognition via webcam
- ✅ Confidence scoring for predictions
- ✅ Visual feedback with bounding boxes and labels
- ✅ Optimized for performance

## Dataset Structure

```
dataset/
├── abishek/     # Images of Abishek
├── Deva/        # Images of Deva
└── vinoth/      # Images of Vinoth
```

## Installation

1. **Install Python dependencies:**

```bash
pip install -r requirements.txt
```

Note: The `face_recognition` library requires `dlib`, which may need additional setup:

- **Windows**: Install Visual Studio Build Tools or use pre-built wheels
- **Linux/Mac**: Should work out of the box with pip

## Usage

### Step 1: Train the Model

Run the training script to process the dataset and create face encodings:

```bash
python train_model.py
```

This will:

- Process images from each person's folder
- Extract face encodings using deep learning
- Save the encodings to `face_encodings.pkl`

**Training takes a few minutes** depending on your CPU speed.

### Step 2: Run Face Recognition

Start the real-time face recognition:

```bash
python detect_faces.py
```

This will:

- Open your webcam
- Detect faces in real-time
- Identify known people from the dataset
- Display names and confidence scores
- Show "Unknown" for unrecognized faces

**Press 'q' to quit** the application.

## How It Works

1. **Training Phase** (`train_model.py`):

   - Loads images from the dataset
   - Detects faces in each image
   - Generates 128-dimensional face encodings using deep learning
   - Stores encodings with associated names

2. **Recognition Phase** (`detect_faces.py`):
   - Captures video from webcam
   - Detects faces in each frame
   - Compares detected faces with known encodings
   - Displays the best match with confidence score

## Technical Details

- **Face Detection**: HOG (Histogram of Oriented Gradients) algorithm
- **Face Recognition**: Deep learning-based face embeddings
- **Distance Metric**: Euclidean distance between face encodings
- **Threshold**: 0.5 (adjustable for sensitivity)

## Customization

### Adjust Recognition Sensitivity

In `detect_faces.py`, modify the tolerance parameter:

```python
matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.5)
```

- Lower value (e.g., 0.4): More strict, fewer false positives
- Higher value (e.g., 0.6): More lenient, may increase false positives

### Change Sampling Rate

In `train_model.py`, adjust the sampling to process more/fewer images:

```python
if idx % 5 != 0:  # Change 5 to another number
    continue
```

## Troubleshooting

**Issue**: `face_encodings.pkl not found`

- **Solution**: Run `train_model.py` first

**Issue**: Webcam not opening

- **Solution**: Check if another application is using the webcam
- Try changing camera index in `detect_faces.py`: `cv2.VideoCapture(1)`

**Issue**: Poor recognition accuracy

- **Solution**:
  - Ensure good lighting when using the webcam
  - Add more diverse training images
  - Adjust the tolerance parameter

**Issue**: Slow performance

- **Solution**: Already optimized with frame skipping and image resizing
- Consider using GPU acceleration (requires additional setup)

## Requirements

- Python 3.7+
- Webcam
- opencv-python
- face_recognition
- numpy

## License

This project is created for educational purposes.
