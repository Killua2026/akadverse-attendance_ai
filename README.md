# AkadVerse: Attendance AI

**Tier 6 Operational AI | Microservice Port: `8018`**

A faculty and student-facing biometrics and document scanner service. It automates class attendance through dual-path verification: a high-integrity biometric check and an intelligent physical sheet scanner. This ensures academic integrity while maintaining a zero-friction experience for both students and lecturers.

## Table of Contents
- [What This Microservice Does](#what-this-microservice-does)
- [The Two Attendance Modes](#the-two-attendance-modes)
- [Architecture Overview](#architecture-overview)
- [Prerequisites](#prerequisites)
- [Getting Your API Key](#getting-your-api-key)
- [Critical Setup: Tesseract OCR](#critical-setup-tesseract-ocr)
- [Installation](#installation)
- [Configuring the Environment](#configuring-the-environment)
- [Running the Server](#running-the-server)
- [API Endpoints](#api-endpoints)
- [Testing with Swagger UI](#testing-with-swagger-ui)
- [Example Test Inputs](#example-test-inputs)
- [Understanding the Responses](#understanding-the-responses)
- [Generated Files](#generated-files)
- [Common Errors and Fixes](#common-errors-and-fixes)
- [Project Structure](#project-structure)
- [Part of the AkadVerse Platform](#part-of-the-akadverse-platform)

## What This Microservice Does

This service is a Tier 6 component of the AkadVerse AI-first e-learning platform, living inside the Operations module as a biometric and OCR digitization engine.

When a student attempts to check into a class, the service validates their physical presence using a combination of GPS geofencing, a rotating session password, and facial recognition. For lecturers who prefer traditional paper lists, the service provides an OCR-based sheet scanner that uses fuzzy name matching to automatically populate the attendance database from a photo.

## The Two Attendance Modes

**Mode 1: Automated Biometric**

This mode is used by students via the AkadVerse mobile app. It requires four concurrent validations:

1.  **Password:** A random 6-character code that rotates every 10-15 minutes.
2.  **GPS Geofence:** A Haversine formula check ensuring the student is within 100 meters of the classroom coordinates.
3.  **Biometric Match:** ArcFace comparison between a live snapshot and the student's enrolled profile photo.
4.  **Liveness Detection:** A confidence check to prevent photo-on-photo or video-replay spoofing.

**Mode 2: Sheet Scanner**

This mode is used by lecturers to digitize physical attendance sheets. It extracts text via Tesseract OCR and performs fuzzy name matching (RapidFuzz) against the student roster. If a match confidence is low, the entry is flagged for manual lecturer review.

## Architecture Overview

```
[Student Snapshot] / [Lecturer Photo]
          │
          ▼
[API Layer] (FastAPI Port 8018)
          │
    ┌─────┴────────────────┐
    │                      │
[Biometric Pipeline]  [OCR Scanner Pipeline]
(DeepFace + GPS)      (Tesseract + RapidFuzz)
    │                      │
    └─────┬────────────────┘
          │
          ▼
[Kafka Bus] (Mocked as terminal log) → Event: attendance.recorded
```

**Key design decisions:**

*   **ArcFace over VGG-Face:** ArcFace was selected for biometric matching because it provides higher accuracy in varying classroom lighting conditions compared to standard models.
*   **Token sort ratio for fuzzy matching:** RapidFuzz is configured with `token_sort_ratio` to handle name reversals (e.g. "Ikechukwu Obi" vs "Obi Ikechukwu") without failing.
*   **UUID snapshot isolation:** Every uploaded snapshot is assigned a unique UUID filename. This prevents file collisions on Windows machines when multiple students attempt to check in at the exact same millisecond.
*   **Legacy Keras fallback:** The service explicitly forces `TF_USE_LEGACY_KERAS=1` to ensure compatibility between modern TensorFlow 2.16+ and the DeepFace model architecture.

## Prerequisites

*   Python 3.12 or higher
*   `pip` (Python package manager)
*   Google Gemini API key (Used for OCR fallback reasoning)
*   Tesseract OCR Engine (Must be installed on the OS)

## Getting Your API Key

1.  Go to [https://aistudio.google.com/apikey](https://aistudio.google.com/apikey)
2.  Sign in with a Google account.
3.  Click Create API Key.
4.  Copy the key: you will paste it into the `.env` file.

## Critical Setup: Tesseract OCR

Mode 2 (Sheet Scanner) will fail if the Tesseract binary is not found on your system path.

1.  Download the installer from the [UB Mannheim Tesseract Wiki](https://github.com/UB-Mannheim/tesseract/wiki).
2.  Install to `C:\Program Files\Tesseract-OCR` (Windows default).
3.  Add `C:\Program Files\Tesseract-OCR` to your System PATH environment variables.
4.  Restart your terminal or VS Code to apply the changes.

## Installation

**Step 1 - Set up your project folder**

Ensure `attendance_ai.py` and `requirements.txt` are in the root directory.

**Step 2 - Create and activate a virtual environment**

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
```

**Step 3 - Install dependencies**

```bash
pip install -r requirements.txt
```

| Package | Purpose |
|---|---|
| fastapi | Web framework for the microservice |
| deepface | Core biometric face recognition engine |
| opencv-python | Image processing and GPS math |
| tf-keras | Legacy Keras support for DeepFace models |
| pytesseract | Python wrapper for Tesseract OCR |
| rapidfuzz | Levenshtein-based fuzzy string matching |

## Configuring the Environment

Create a `.env` file in the root folder:

```env
GOOGLE_API_KEY=your_key_here
KMP_DUPLICATE_LIB_OK=TRUE
TF_USE_LEGACY_KERAS=1
```

## Running the Server

```bash
uvicorn attendance_ai:app --host 127.0.0.1 --port 8018 --reload
```

Expected startup output:

```
✅ DeepFace + OpenCV ready (Biometric mode active)
✅ Tesseract OCR ready (Sheet Scanner active)
✅ RapidFuzz ready (Fuzzy matching active)
INFO:     Uvicorn running on http://127.0.0.1:8018
```

**Note:** On the very first run, the service will download the ArcFace model weights (approx. 150MB). This may take several minutes depending on your internet speed.

## API Endpoints

### 1. `POST /attendance/session/create`

**What it does:** Initializes a class session with a set of rotating passwords and GPS coordinates.

**Request Body (Form Data):**

| Field | Required | Default | Description |
|---|---|---|---|
| `course_id` | Yes | -- | e.g. CSC301 |
| `lat` | Yes | -- | Classroom Latitude |
| `lng` | Yes | -- | Classroom Longitude |
| `radius` | No | 100 | Allowed distance in meters |

### 2. `POST /attendance/biometric`

**What it does:** Verifies a student check-in using GPS, password, and face snapshot.

**Success response (200 OK):**

```json
{
  "verdict": "ATTENDED",
  "checks": {
    "password": {"passed": true},
    "gps": {"passed": true, "distance": 12.4},
    "face": {"passed": true, "confidence": 0.912}
  },
  "timestamp": "2026-04-05T16:15:00"
}
```

### 3. `POST /attendance/sheet/scan`

**What it does:** Scans a photo of an attendance sheet and fuzzy-matches it to a roster.

**Expected terminal output:**

```
[KAFKA MOCK] Published event 'attendance.sheet_processed' for CSC301
```

### 4. `POST /attendance/enrol-face`

**What it does:** Saves a student's "gold standard" profile photo for later biometric comparison.

### 5. `GET /health`

**What it does:** Confirms status of face recognition, OCR, and fuzzy matching engines.

## Testing with Swagger UI

Open your browser to:

[http://127.0.0.1:8018/docs](http://127.0.0.1:8018/docs)

## Example Test Inputs

**Test 1 - Create Session**

`POST /attendance/session/create` with `course_id`: CSC301, `lat`: 6.6732, `lng`: 3.1583.
Expected: Receive a `session_id` and the first active password.

**Test 2 - Enroll Face**

`POST /attendance/enrol-face` with `student_id`: STU-001 and a clear headshot image.
Expected: File saved to `face_profiles/STU-001.jpg`.

**Test 3 - Biometric Check-in**

`POST /attendance/biometric` with valid `session_id`, `password`, and a base64 snapshot of the same student.
Expected: `verdict`: ATTENDED. Terminal shows Kafka mock event.

## Understanding the Responses

*   **Why is the first biometric check slow?**
    DeepFace loads models into RAM on the first verify call. Subsequent calls will be significantly faster.

*   **The Kafka mock event**
    After every successful check-in, you will see in the terminal:

    ```
    [KAFKA MOCK] Published event 'attendance.recorded' for STU-001
    ```

    In production, this event triggers the Insight Engine to update the student's attendance percentage.

## Generated Files

| File / Folder | What it is | Gitignore? |
| :------------ | :--------- | :--------- |
| `face_profiles/` | Directory for enrolled student photos | Yes |
| `.deepface/` | Cache directory for AI models | Yes |
| `temp_*.jpg` | Temporary snapshots for processing | Yes (Auto-deleted) |

## Common Errors and Fixes

*   **AttributeError: 'KerasHistory' object has no attribute 'layer'**
    This is a TensorFlow/Keras version clash.

    ```env
    # Add this to your .env file:
    TF_USE_LEGACY_KERAS=1
    ```

*   **Error: TesseractNotFoundError**
    The Tesseract engine is not in your System Path. Follow the setup in Section 6.

## Project Structure

```
akadverse-attendance-ai/
|-- attendance_ai.py     # Main service logic
|-- requirements.txt     # Python dependencies
|-- README.md            # Documentation
|-- .gitignore           # Exclusions
|-- face_profiles/       # Enrolled photos (DO NOT COMMIT)
```

## Part of the AkadVerse Platform

This microservice is Tier 6 in the AkadVerse AI architecture, operating within the Operations module alongside:

*   Test & Grade Upload AI
*   Speech Recognition (STT) System

The `attendance.recorded` Kafka event published by this service is consumed by the Insight Engine and Student VA.

---

AkadVerse AI Architecture v1.0