"""
Real-time Face Detection and Recognition Engine.
Performs face localization, embedding matching, cooldown management,
and real-time visual HUD annotation with adaptive scaling.
"""

import time
from typing import List, Tuple, Dict, Any, Optional
import cv2
import numpy as np

try:
    import face_recognition
except ImportError:
    face_recognition = None

from src.config import TOLERANCE, FRAME_SCALE, DETECTION_MODEL, COOLDOWN_SECONDS
from src.encoder import FaceEncoder
from src.db_manager import DatabaseManager


class AttendanceDetector:
    def __init__(
        self,
        tolerance: float = TOLERANCE,
        frame_scale: Optional[float] = FRAME_SCALE,
        detection_model: str = DETECTION_MODEL,
        cooldown_seconds: int = COOLDOWN_SECONDS
    ):
        self.tolerance = tolerance
        self.frame_scale = frame_scale
        self.detection_model = detection_model
        self.cooldown_seconds = cooldown_seconds

        self.encoder = FaceEncoder()
        self.db = DatabaseManager()

        # In-memory cooldown cache: {roll_no: last_marked_timestamp}
        self.session_cache: Dict[str, float] = {}

        # Load known faces
        self.reload_known_faces()

    def reload_known_faces(self) -> None:
        """Reload encodings from cache or database."""
        self.known_encodings, self.known_roll_nos, self.known_names = self.encoder.load_encodings()
        print(f"[Detector] Loaded {len(self.known_roll_nos)} registered students into memory.")

    def process_frame(
        self,
        frame: np.ndarray,
        mark_db: bool = True
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Process a single OpenCV BGR video frame:
        1. Adaptively scale & convert to RGB.
        2. Detect face locations & extract encodings.
        3. Match against known student profiles.
        4. Log attendance to SQLite if new detection.
        5. Draw colored bounding boxes and labels.
        """
        if face_recognition is None:
            raise RuntimeError("face_recognition is not available.")

        h, w = frame.shape[:2]

        # Adaptive scaling: keep resolution around 480-640px for optimal speed and accuracy
        if self.frame_scale is None or self.frame_scale <= 0:
            scale = 480.0 / max(h, w) if max(h, w) > 480 else 1.0
        else:
            # If input image is already small (e.g. <= 500px), do not downscale below face threshold
            scale = self.frame_scale if max(h, w) >= 800 else (0.5 if max(h, w) >= 500 else 1.0)

        if scale != 1.0:
            small_frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
        else:
            small_frame = frame

        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Detect face locations & encodings
        face_locations = face_recognition.face_locations(rgb_small_frame, model=self.detection_model)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        detections = []
        current_time = time.time()
        inv_scale = 1.0 / scale

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            # Scale coordinates back up to original frame
            top = int(round(top * inv_scale))
            right = int(round(right * inv_scale))
            bottom = int(round(bottom * inv_scale))
            left = int(round(left * inv_scale))

            name = "Unknown"
            roll_no = "N/A"
            confidence = 0.0
            is_matched = False

            if self.known_encodings:
                # Calculate Euclidean distances to all known profiles
                distances = face_recognition.face_distance(self.known_encodings, face_encoding)
                best_match_idx = int(np.argmin(distances))
                best_distance = float(distances[best_match_idx])

                if best_distance <= self.tolerance:
                    is_matched = True
                    roll_no = self.known_roll_nos[best_match_idx]
                    name = self.known_names[best_match_idx]
                    # Convert distance to confidence percentage (0 distance = 100%, tolerance = 50%)
                    confidence = round(max(0.0, (1.0 - (best_distance / (self.tolerance * 2.0)))) * 100, 1)

                    # Cooldown check
                    last_logged = self.session_cache.get(roll_no, 0.0)
                    if mark_db and (current_time - last_logged > self.cooldown_seconds):
                        success, msg = self.db.mark_attendance(roll_no, name, confidence)
                        if success:
                            self.session_cache[roll_no] = current_time
                            print(f"[Attendance Logged] {name} ({roll_no}) - Conf: {confidence}%")

            # Visual styling
            # Green (BGR: 0, 200, 0) for recognized, Red (BGR: 0, 0, 220) for unknown
            box_color = (0, 200, 0) if is_matched else (0, 0, 220)

            # Draw rounded rectangle bounding box
            cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)

            # Label banner
            label_text = f"{name} ({confidence}%)" if is_matched else "Unknown Face"
            label_size, _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(
                frame,
                (left, bottom),
                (left + label_size[0] + 10, bottom + label_size[1] + 14),
                box_color,
                cv2.FILLED
            )
            cv2.putText(
                frame,
                label_text,
                (left + 5, bottom + label_size[1] + 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            detections.append({
                "roll_no": roll_no,
                "name": name,
                "confidence": confidence,
                "is_matched": is_matched,
                "bbox": (top, right, bottom, left)
            })

        return frame, detections
