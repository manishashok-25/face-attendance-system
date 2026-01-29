import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
ENCODINGS_FILE = os.path.join(DATA_DIR, "face_encodings.pkl")
ATTENDANCE_FILE = os.path.join(DATA_DIR, "attendance.csv")

os.makedirs(DATA_DIR, exist_ok=True)

CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

RECOGNITION_THRESHOLD = 100
REQUIRED_BLINKS = 2
LIVENESS_TIMEOUT = 10

CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_SIZE = (8, 8)
