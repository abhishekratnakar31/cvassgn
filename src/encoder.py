"""
Face encoding module: scans student images, extracts 128-D facial embeddings,
registers metadata in the SQLite DB, and caches embeddings to a pickle file.
"""

import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Any
import numpy as np

try:
    import face_recognition
except ImportError:
    face_recognition = None

from src.config import STUDENTS_DIR, ENCODINGS_PATH, DETECTION_MODEL
from src.db_manager import DatabaseManager


class FaceEncoder:
    def __init__(self, students_dir: Path = STUDENTS_DIR, encodings_path: Path = ENCODINGS_PATH):
        self.students_dir = Path(students_dir)
        self.encodings_path = Path(encodings_path)
        self.encodings_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = DatabaseManager()

    def encode_all_students(self) -> Dict[str, Any]:
        """
        Scans all student folders in data/students.
        Folder convention: {RollNo}_{StudentName} (e.g., 'CS101_Alice_Smith')
        Or single image: {RollNo}_{StudentName}.jpg
        """
        if face_recognition is None:
            raise RuntimeError("face_recognition library is not yet installed.")

        known_encodings: List[np.ndarray] = []
        known_roll_nos: List[str] = []
        known_names: List[str] = []
        student_metadata: List[Dict[str, Any]] = []

        print(f"[Encoder] Scanning students directory: {self.students_dir}")
        self.students_dir.mkdir(parents=True, exist_ok=True)

        # Check for subdirectories (one folder per student with multiple shots)
        student_folders = [f for f in self.students_dir.iterdir() if f.is_dir()]

        # Also support loose images in students_dir
        loose_images = [f for f in self.students_dir.iterdir() if f.is_file() and f.suffix.lower() in [".jpg", ".jpeg", ".png"]]

        total_registered = 0

        # Process student folders
        for folder in student_folders:
            parts = folder.name.split("_", 1)
            roll_no = parts[0].strip()
            name = parts[1].replace("_", " ").strip() if len(parts) > 1 else roll_no

            embeddings_for_student: List[np.ndarray] = []
            sample_photo = None

            image_files = [f for f in folder.iterdir() if f.suffix.lower() in [".jpg", ".jpeg", ".png"]]
            for img_path in image_files:
                img = face_recognition.load_image_file(str(img_path))
                boxes = face_recognition.face_locations(img, model=DETECTION_MODEL)
                if not boxes:
                    print(f"  [Warning] No face found in {img_path.name}")
                    continue

                encs = face_recognition.face_encodings(img, boxes)
                if encs:
                    embeddings_for_student.append(encs[0])
                    if sample_photo is None:
                        sample_photo = str(img_path)

            if embeddings_for_student:
                # Average embedding representation for better robustness
                mean_embedding = np.mean(embeddings_for_student, axis=0)
                mean_embedding = mean_embedding / np.linalg.norm(mean_embedding)

                known_encodings.append(mean_embedding)
                known_roll_nos.append(roll_no)
                known_names.append(name)
                total_registered += 1

                # Sync to SQLite
                self.db.register_student(
                    roll_no=roll_no,
                    name=name,
                    department="Computer Science",
                    semester=5,
                    photo_path=sample_photo
                )
                print(f"  ✓ Enrolled: {name} ({roll_no}) with {len(embeddings_for_student)} photos")

        # Process loose images if any
        for img_file in loose_images:
            parts = img_file.stem.split("_", 1)
            roll_no = parts[0].strip()
            name = parts[1].replace("_", " ").strip() if len(parts) > 1 else roll_no

            # Skip if already enrolled via folder
            if roll_no in known_roll_nos:
                continue

            img = face_recognition.load_image_file(str(img_file))
            boxes = face_recognition.face_locations(img, model=DETECTION_MODEL)
            if not boxes:
                print(f"  [Warning] No face detected in {img_file.name}")
                continue

            encs = face_recognition.face_encodings(img, boxes)
            if encs:
                norm_enc = encs[0] / np.linalg.norm(encs[0])
                known_encodings.append(norm_enc)
                known_roll_nos.append(roll_no)
                known_names.append(name)
                total_registered += 1

                self.db.register_student(
                    roll_no=roll_no,
                    name=name,
                    department="Computer Science",
                    semester=5,
                    photo_path=str(img_file)
                )
                print(f"  ✓ Enrolled: {name} ({roll_no}) from image")

        data = {
            "encodings": known_encodings,
            "roll_nos": known_roll_nos,
            "names": known_names,
            "total": total_registered
        }

        with open(self.encodings_path, "wb") as f:
            pickle.dump(data, f)

        print(f"[Encoder] Successfully cached {total_registered} student embeddings to {self.encodings_path}")
        return data

    def load_encodings(self) -> Tuple[List[np.ndarray], List[str], List[str]]:
        """Load precomputed embeddings from cache."""
        if not self.encodings_path.exists():
            return [], [], []

        with open(self.encodings_path, "rb") as f:
            data = pickle.load(f)

        return (
            data.get("encodings", []),
            data.get("roll_nos", []),
            data.get("names", [])
        )

