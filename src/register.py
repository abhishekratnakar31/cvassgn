"""
Student Enrollment / Registration Module.
Allows registering students either via live webcam snapshots or by uploading photos.
"""

import os
import sys
import shutil
from pathlib import Path
from typing import Optional
import cv2

from src.config import STUDENTS_DIR
from src.encoder import FaceEncoder


def register_student_webcam(
    roll_no: str,
    name: str,
    num_samples: int = 3,
    camera_index: int = 0
) -> bool:
    """
    Capture student images directly from webcam and register into database.
    """
    safe_name = name.strip().replace(" ", "_")
    safe_roll = roll_no.strip()
    student_dir = STUDENTS_DIR / f"{safe_roll}_{safe_name}"
    student_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[Error] Could not access camera {camera_index}")
        return False

    captured = 0
    print(f"\n==========================================")
    print(f"Registering: {name} (Roll: {roll_no})")
    print(f"Instructions:")
    print(f"  - Press [SPACE] to capture photo ({captured}/{num_samples})")
    print(f"  - Press [Q] to abort")
    print(f"==========================================\n")

    while captured < num_samples:
        ret, frame = cap.read()
        if not ret:
            print("[Error] Failed to read frame from camera.")
            break

        display_frame = frame.copy()
        h, w, _ = display_frame.shape

        # Overlay instructions
        cv2.putText(
            display_frame,
            f"Capturing for: {name} ({captured}/{num_samples})",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        cv2.putText(
            display_frame,
            "Press [SPACE] to capture | [Q] to quit",
            (20, h - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow("Student Enrollment", display_frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):
            img_path = student_dir / f"sample_{captured + 1}.jpg"
            cv2.imwrite(str(img_path), frame)
            captured += 1
            print(f"  ✓ Captured sample {captured}/{num_samples} -> {img_path.name}")
        elif key == ord("q") or key == 27:
            print("[Registration Cancelled by User]")
            break

    cap.release()
    cv2.destroyAllWindows()

    if captured > 0:
        print(f"\n[Register] Successfully stored {captured} photos. Updating embeddings...")
        encoder = FaceEncoder()
        encoder.encode_all_students()
        return True
    return False


def register_student_from_file(
    roll_no: str,
    name: str,
    source_image_path: str
) -> bool:
    """
    Register a student from an existing image file on disk.
    """
    src_path = Path(source_image_path)
    if not src_path.exists():
        print(f"[Error] Source file {source_image_path} does not exist.")
        return False

    safe_name = name.strip().replace(" ", "_")
    safe_roll = roll_no.strip()
    student_dir = STUDENTS_DIR / f"{safe_roll}_{safe_name}"
    student_dir.mkdir(parents=True, exist_ok=True)

    dest_path = student_dir / f"sample_1{src_path.suffix}"
    shutil.copy2(src_path, dest_path)
    print(f"[Register] Copied {src_path.name} to {dest_path}")

    # Re-encode
    encoder = FaceEncoder()
    encoder.encode_all_students()
    return True


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        r_no = sys.argv[1]
        s_name = sys.argv[2]
        register_student_webcam(r_no, s_name)
    else:
        print("Usage: python -m src.register <RollNo> <StudentName>")

