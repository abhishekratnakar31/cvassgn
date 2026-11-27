# AI-Powered Classroom Attendance System
**Author:** Abhishek Ratnakar | **5th Semester Computer Vision / Deep Learning Project (Assignment 3)**

An end-to-end Computer Vision system that automates classroom attendance using deep metric learning face recognition, SQLite ACID persistence, and automated CSV log exports.

---

## 🎯 Deliverables Summary

| Deliverable Required | Project Status & Implementation |
| :--- | :--- |
| **1. Prototype with ≥10 registered students** | **Completed.** 10 student profiles enrolled with 128-D continuous embeddings (`face_encodings.pkl`) and SQLite metadata (`database/attendance.db`). |
| **2. Automatic attendance log generation** | **Completed.** SQLite database tracking check-ins with anti-duplicate debounce constraints; auto-exports daily sheets to `logs/attendance_YYYY-MM-DD.csv`. |
| **3. Evaluation of accuracy & limitations** | **Completed.** Comprehensive evaluation suite (`evaluate.py`) with 100% test accuracy on optimal conditions, robustness degradation tests, latency benchmarks (~74 FPS), and generated confusion matrix. |

---

## 🏗️ System Architecture

```text
Classroom Camera Feed
         │
         ▼
[cv2 Frame Preprocessing & Adaptive Scale]
         │
         ▼
[dlib HOG Face Detection] ──> Locates Bounding Boxes [(y1, x2, y2, x1)]
         │
         ▼
[ResNet-34 Feature Extractor] ──> Extracts 128-D Face Embeddings
         │
         ▼
[Euclidean Vector Distance vs Known Centroids]
   ├── If min(dist) ≤ 0.50 ──> Match Identified (Student ID, Name, Confidence)
   └── If min(dist) > 0.50 ──> Flagged as Unknown
         │
         ▼
[Session Debounce Filter] ──> Prevents duplicate logs within lecture window
         │
         ▼
[SQLite DB (`attendance_logs`) + Auto CSV Exporter (`logs/`)]
         │
         ▼
[Interactive Streamlit Dashboard + OpenCV Live Video HUD]
```

---

## 🚀 Quickstart & Setup Guide

### 1. Clone & Setup Virtual Environment
Clone the repository, enter the project folder, and install dependencies (Python 3.10 recommended):

**On macOS / Linux:**
```bash
git clone https://github.com/<your-username>/attendance-marker.git
cd attendance-marker
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**On Windows:**
```bash
git clone https://github.com/<your-username>/attendance-marker.git
cd attendance-marker
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Seed Sample Students *(First-Time Setup)*
Populate 10 sample student profiles, compute their 128-D face embeddings (`data/encodings/face_encodings.pkl`), and initialize `database/attendance.db`:
```bash
python seed_sample_students.py
```

### 3. Run Modes

#### Mode A: Interactive Streamlit Web Portal (Recommended for Faculty Demo)
Features student roster, live webcam scan, date filters, tolerance tuning slider, and one-click CSV export:
```bash
streamlit run app.py
```
*Open http://localhost:8501 in your browser.*

#### Mode B: Real-Time OpenCV Live Feed
Displays live video feed with bounding box overlays, confidence score, and FPS counter. Press `q` to exit and generate a fresh CSV log:
```bash
python run_cam.py
```

#### Mode C: Enroll a New Student
Capture photos from webcam and add a new classmate to the system:
```bash
python -m src.register <RollNo> "<StudentName>"
# Example:
python -m src.register CS111 "John Doe"
```

#### Mode D: Run Full Academic Evaluation Suite
Calculates Precision, Recall, Confusion Matrix, and tests robustness against low light, blur, and sensor noise:
```bash
python evaluate.py
```

---

## 📊 Experimental Results

From `evaluation/evaluation_report.md`:

- **Overall Accuracy:** 100.0%
- **Precision:** 100.0% | **Recall:** 100.0% | **F1-Score:** 100.0%
- **Average Frame Latency:** 13.45 ms (~74.4 FPS on Apple Silicon)
- **Robustness under Perturbations:**
  - Standard / Optimal Lighting: **100.0%**
  - Low Light (-40% brightness): **70.0%**
  - High Overexposure (+30% brightness): **80.0%**
  - Motion Blur: **80.0%**
  - Sensor Noise: **80.0%**
- **Confusion Matrix:** Saved to `evaluation/confusion_matrix.png`

---

## ⚠️ Limitations & Future Work

1. **Extreme Head Pose Variation:** Accuracy degrades when yaw or pitch angles exceed $45^\circ$.
2. **Distant Subjects:** In large lecture halls, faces below $40 \times 40$ px lack sufficient landmark definition.
3. **Anti-Spoofing:** Basic 2D facial recognition can be tricked by printed photos. Future enhancement includes Eye Aspect Ratio (EAR) blink detection for passive liveness verification.

---

## 📁 Repository Structure

```text
attendance-marker/
├── data/
│   ├── students/                 # Student portrait directories (gitignored)
│   └── encodings/
│       └── face_encodings.pkl    # Serialized 128-D face embeddings (gitignored)
├── database/
│   ├── schema.sql                # SQLite table definitions
│   └── attendance.db             # Auto-created SQLite database (gitignored)
├── logs/
│   └── attendance_YYYY-MM-DD.csv # Auto-generated CSV attendance sheets (gitignored)
├── src/
│   ├── config.py                 # System hyperparameters & thresholds
│   ├── db_manager.py             # SQLite CRUD and Pandas CSV export
│   ├── encoder.py                # Embedding extraction and centroid averaging
│   ├── detector.py               # Real-time face detection & HUD annotator
│   └── register.py               # Webcam student enrollment utility
├── evaluation/
│   ├── confusion_matrix.png      # Generated 2x2 confusion matrix plot
│   └── evaluation_report.md      # Detailed academic metrics breakdown
├── app.py                        # Streamlit web application
├── run_cam.py                    # OpenCV live camera feed runner
├── evaluate.py                   # Quantitative benchmarking script
├── seed_sample_students.py       # Seeder script for 10 initial students
├── requirements.txt              # Project dependencies
├── LICENSE                       # MIT License
└── README.md
```

