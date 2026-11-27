"""
Configuration settings for AI Attendance System
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Paths
DATA_DIR = BASE_DIR / "data"
STUDENTS_DIR = DATA_DIR / "students"
ENCODINGS_DIR = DATA_DIR / "encodings"
ENCODINGS_PATH = ENCODINGS_DIR / "face_encodings.pkl"

DATABASE_DIR = BASE_DIR / "database"
DB_PATH = DATABASE_DIR / "attendance.db"
SCHEMA_PATH = DATABASE_DIR / "schema.sql"

LOGS_DIR = BASE_DIR / "logs"

# Recognition Parameters
# Face distance threshold (lower is stricter, 0.45 - 0.52 is ideal for 128-D dlib embeddings)
TOLERANCE = 0.50

# Downscaling factor for live camera frame processing (0.25 = 1/4th size for fast CPU inference)
FRAME_SCALE = 0.25

# Detection model: 'hog' (faster on CPU) or 'cnn' (more accurate, requires GPU or high compute)
DETECTION_MODEL = "hog"

# Camera Settings
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Auto-attendance cooldown (in seconds) - prevents multiple logs in same session
COOLDOWN_SECONDS = 3600

