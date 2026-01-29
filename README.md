# Face Authentication Attendance System

Face recognition-based attendance system with real camera input, lighting adaptation, and spoof prevention.

## Installation

```bash
pip install opencv-python opencv-contrib-python numpy
python face_system.py
```

## Features

- Real-time camera face detection
- Face registration and recognition
- Attendance logging (CSV)
- Lighting condition handling (CLAHE)
- Spoof prevention (blink detection)

---

## Documentation

### Model and Approach Used

**Face Detection:** Haar Cascade Classifier
- Pre-trained XML model: `haarcascade_frontalface_default.xml`
- Fast, works on CPU, good for real-time applications

**Face Recognition:** LBPH (Local Binary Pattern Histogram)
- Texture-based algorithm that creates histograms of local binary patterns
- Works well with small training sets (5-10 images per person)
- Robust to monotonic grayscale changes

**Lighting Handling:** CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Divides image into 8x8 tiles
- Applies histogram equalization locally
- Prevents over-amplification with clip limit of 2.0

**Spoof Prevention:** Blink Detection
- Uses eye cascade classifier to detect open eyes
- Requires 2 blinks within 10 seconds
- Detects eye closure (blink) as absence of eye detection

### Training Process

1. **Data Collection:**
   - Capture 10 face images per user via webcam
   - User presses SPACE to capture each sample
   - Face is extracted, resized to 160x160, and histogram equalized

2. **Preprocessing:**
   - Apply CLAHE for lighting normalization
   - Convert to grayscale
   - Detect face using Haar Cascade
   - Extract face region with padding
   - Resize to 160x160 pixels
   - Apply histogram equalization

3. **Model Training:**
   - LBPH recognizer trained on collected face images
   - Each person assigned a unique label (0, 1, 2...)
   - Model learns texture patterns unique to each face

4. **Recognition:**
   - Same preprocessing applied to input frame
   - LBPH predicts label and confidence (distance)
   - Lower distance = better match
   - Threshold: 100 (reject if distance > 100)

### Accuracy Expectations

| Condition | Accuracy |
|-----------|----------|
| Good lighting, frontal face | 85-95% |
| Moderate lighting variation | 75-85% |
| Side angle (up to 20°) | 65-80% |
| Poor lighting | 50-70% |
| With glasses (consistent) | 80-90% |

**Factors affecting accuracy:**
- Number of training samples (more = better)
- Lighting consistency between registration and recognition
- Face angle and distance from camera
- Facial expression changes

### Known Failure Cases

1. **Identical Twins:** Cannot distinguish between identical twins

2. **Major Appearance Changes:**
   - Growing/shaving beard
   - Significant weight change
   - Different hairstyle covering face
   - *Solution:* Re-register the user

3. **Lighting Extremes:**
   - Strong backlighting (silhouette)
   - Very dark environments
   - Harsh shadows on face

4. **Accessories:**
   - Face masks → Will fail
   - Sunglasses → Will fail
   - Regular glasses → May reduce accuracy if not worn during registration

5. **Spoof Prevention Limitations:**
   - High-quality video replay with blinking may pass
   - 3D masks not detected
   - *Note:* This is basic prevention, not enterprise-grade

6. **Camera Issues:**
   - Motion blur from fast movement
   - Low resolution cameras (<480p)
   - Out of focus

7. **Distance:**
   - Too far (>2m): Face too small
   - Too close (<0.3m): Face may be cut off

---

## File Structure

```
Face/
├── face_system.py    # Main application
├── config.py         # Settings
├── requirements.txt  # Dependencies
├── README.md         # Documentation
└── data/             # Generated at runtime
    ├── face_encodings.pkl
    └── attendance.csv
```

## Usage

```
1. Register Face    - Add new user (capture 10 samples)
2. Mark Attendance  - Verify with blink detection, then recognize
3. Live Demo        - Real-time face recognition display
4. View Attendance  - Show attendance records
```
