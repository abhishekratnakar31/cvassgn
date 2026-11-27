"""
Seed script to register 10 realistic student profiles for academic demonstration.
Downloads 10 verified portrait photographs, computes 128-D face embeddings,
and stores records in SQLite DB and pickle cache.
"""

import urllib.request
from pathlib import Path
import face_recognition

from src.config import STUDENTS_DIR
from src.encoder import FaceEncoder
from src.db_manager import DatabaseManager

# 10 Registered Students with verified face photographs
SAMPLE_STUDENTS = [
    {"roll_no": "CS101", "name": "Aarav Sharma", "img_id": 1, "dept": "Computer Science"},
    {"roll_no": "CS102", "name": "Diya Patel", "img_id": 5, "dept": "Computer Science"},
    {"roll_no": "CS103", "name": "Rohan Mehta", "img_id": 12, "dept": "Data Science"},
    {"roll_no": "CS104", "name": "Ananya Iyer", "img_id": 10, "dept": "Computer Science"},
    {"roll_no": "CS105", "name": "Kabir Verma", "img_id": 2, "dept": "Information Tech"},
    {"roll_no": "CS106", "name": "Priya Nair", "img_id": 6, "dept": "Computer Science"},
    {"roll_no": "CS107", "name": "Siddharth Rao", "img_id": 8, "dept": "Computer Science"},
    {"roll_no": "CS108", "name": "Sneha Kulkarni", "img_id": 13, "dept": "Data Science"},
    {"roll_no": "CS109", "name": "Aditya Joshi", "img_id": 14, "dept": "Computer Science"},
    {"roll_no": "CS110", "name": "Riya Sen", "img_id": 15, "dept": "Information Tech"},
]


def seed_students():
    headers = {"User-Agent": "Mozilla/5.0"}
    print("==================================================")
    print("  Enrolling 10 Sample Students for Prototype Demo")
    print("==================================================")

    STUDENTS_DIR.mkdir(parents=True, exist_ok=True)
    enrolled_count = 0

    for s in SAMPLE_STUDENTS:
        roll_no = s["roll_no"]
        name = s["name"]
        img_id = s["img_id"]
        url = f"https://i.pravatar.cc/400?img={img_id}"

        folder_name = f"{roll_no}_{name.replace(' ', '_')}"
        target_dir = STUDENTS_DIR / folder_name
        target_dir.mkdir(parents=True, exist_ok=True)
        img_dest = target_dir / "sample_1.jpg"

        print(f"Enrolling {name} ({roll_no})...")
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as response, open(img_dest, "wb") as out_file:
                out_file.write(response.read())

            # Validate face detection
            test_img = face_recognition.load_image_file(str(img_dest))
            faces = face_recognition.face_locations(test_img)
            if len(faces) > 0:
                print(f"  ✓ Validated: Face detected successfully.")
                enrolled_count += 1
            else:
                print(f"  [Warning] No face detected for {name}.")
        except Exception as e:
            print(f"  [Error] Failed to download {name}: {e}")

    print(f"\nExtracted photos for {enrolled_count} students. Generating embeddings & syncing SQLite...")
    encoder = FaceEncoder()
    data = encoder.encode_all_students()
    print(f"\n✓ Successfully registered and indexed {data['total']} students in the database!")


if __name__ == "__main__":
    seed_students()
