"""
Classroom Attendance Scanner for AI Attendance System.
Supports live camera feed (webcam), pre-recorded video files, and still classroom photos.
Automatically updates SQLite DB and exports daily CSV logs.
"""

import sys
import time
import argparse
from pathlib import Path
import cv2

from src.config import CAMERA_INDEX
from src.detector import AttendanceDetector
from src.db_manager import DatabaseManager


def run_image_attendance(image_path: str):
    """Scan attendance from a classroom image file."""
    path = Path(image_path)
    if not path.exists():
        print(f"[Error] Image file not found: {image_path}")
        return

    frame = cv2.imread(str(path))
    if frame is None:
        print(f"[Error] Could not read image at: {image_path}")
        return

    print(f"\n==========================================")
    print(f"  Scanning Classroom Photo: {path.name}")
    print(f"==========================================")

    detector = AttendanceDetector()
    db = DatabaseManager()

    annotated_frame, detections = detector.process_frame(frame, mark_db=True)

    print(f"\n[Results] Detected {len(detections)} face(s):")
    for d in detections:
        status_symbol = "✓" if d["is_matched"] else "✗"
        print(f"  {status_symbol} {d['name']} ({d['roll_no']}) - Confidence: {d['confidence']}%")

    # Save output annotated image
    out_dir = Path("logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_img_path = out_dir / f"scan_result_{path.name}"
    cv2.imwrite(str(out_img_path), annotated_frame)
    print(f"\nAnnotated visual saved to: {out_img_path}")

    # Export CSV log
    csv_path = db.export_to_csv()
    print(f"Attendance CSV Log exported to: {csv_path}\n")

    # Print summary table
    df = db.get_daily_attendance()
    print(df[["roll_no", "name", "status", "check_in_time"]])


def run_live_attendance(source=CAMERA_INDEX):
    # Check if user passed an image path instead of video/cam
    if isinstance(source, str) and Path(source).suffix.lower() in [".jpg", ".jpeg", ".png"]:
        run_image_attendance(source)
        return

    # Parse source as int if webcam index
    try:
        source_id = int(source)
    except ValueError:
        source_id = source

    print(f"\n==========================================")
    print(f"  Starting AI Attendance Live Scanner")
    print(f"  Input Source: {source}")
    print(f"  Controls: Press [Q] to quit & export CSV")
    print(f"==========================================\n")

    cap = cv2.VideoCapture(source_id)
    if not cap.isOpened():
        print(f"\n[Error] Could not open camera source {source}.")
        print("\n-----------------------------------------------------------")
        print("💡 macOS Camera Permission Required:")
        print("1. Open Mac 'System Settings' -> 'Privacy & Security' -> 'Camera'")
        print("2. Enable the toggle for 'Terminal' (or VS Code / iTerm).")
        print("3. Restart terminal and re-run.")
        print("\n💡 Alternative (No Camera Permission Needed):")
        print("1. Use the Streamlit Web UI: open http://localhost:8501")
        print("   -> Go to '📷 Scan Classroom / Photo'")
        print("2. Or scan any image via terminal:")
        print("   python run_cam.py --source data/students/CS102_Diya_Patel/sample_1.jpg")
        print("-----------------------------------------------------------\n")
        return

    detector = AttendanceDetector()
    db = DatabaseManager()

    prev_time = time.time()
    fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[Info] End of video stream or camera disconnected.")
            break

        # Calculate FPS
        curr_time = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(0.001, curr_time - prev_time))
        prev_time = curr_time

        # Process frame
        annotated_frame, detections = detector.process_frame(frame, mark_db=True)

        # Draw HUD bar at top
        h, w, _ = annotated_frame.shape
        cv2.rectangle(annotated_frame, (0, 0), (w, 40), (30, 30, 30), cv2.FILLED)
        hud_text = f"Classroom Scanner | FPS: {fps:.1f} | Active Faces: {len(detections)} | Press 'q' to exit"
        cv2.putText(
            annotated_frame,
            hud_text,
            (15, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 200),
            1
        )

        cv2.imshow("AI Attendance System - Classroom Monitor", annotated_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            print("\n[Info] Stop signal received. Closing video feed...")
            break

    cap.release()
    cv2.destroyAllWindows()

    # Automatic CSV generation on session exit
    csv_path = db.export_to_csv()
    print(f"\n==========================================")
    print(f"  Session Concluded")
    print(f"  Attendance CSV Log: {csv_path}")
    print(f"==========================================")

    df = db.get_daily_attendance()
    present_count = (df["status"] == "Present").sum()
    total_students = len(df)
    print(f"Attendance Summary: {present_count}/{total_students} Present")
    print(df[["roll_no", "name", "status", "check_in_time"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Attendance Live Scanner")
    parser.add_argument("--source", default=CAMERA_INDEX, help="Camera index (0) or path to photo/video file")
    args = parser.parse_args()

    run_live_attendance(args.source)
