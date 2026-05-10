"""
Akadverse - Attendance AI Agent v2.1
====================================
Microservice Port: 8018 | Tier: 6 (Operational AI)

Two Modes:
  Mode 1 (Automated): Password + GPS geofence + Biometric face match
  Mode 2 (Sheet Scanner): OCR of handwritten sheets + Fuzzy name matching

Logic:
  - DeepFace (ArcFace) for recognition
  - Tesseract for OCR
  - RapidFuzz for Levenshtein-based roster matching
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Any, Optional, List, TYPE_CHECKING
from contextlib import asynccontextmanager
import logging
import uvicorn
import json
import os
import uuid
import tempfile
import shutil
import base64
import math
import string
import random
import re
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv

# ─────────────────────────────────────────────
# ENVIRONMENT & HARDENING FIXES
# ─────────────────────────────────────────────
os.environ["TF_USE_LEGACY_KERAS"] = "1" #this line fixes the ArcFace/TensorFlow clash
PROFILE_DIR = "face_profiles"
os.makedirs(PROFILE_DIR, exist_ok=True)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
PROFILE_DIR = "face_profiles"
os.makedirs(PROFILE_DIR, exist_ok=True)

# Load environment variables from a .env file stored in the same directory as
# this module. This keeps GOOGLE_API_KEY and similar settings available even
# when the server is launched from a different working directory.
ENV_PATH = Path(__file__).resolve().with_name(".env")
load_dotenv(dotenv_path=ENV_PATH)

logger = logging.getLogger("attendance_ai")
logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("absl").setLevel(logging.ERROR)

# TYPE_CHECKING imports are used for editor/type support.
# Runtime imports are handled separately with graceful fallbacks.
if TYPE_CHECKING:
    from google import genai
    from google.genai import types

# ─────────────────────────────────────────────
# AI CAPABILITY DETECTION
# ─────────────────────────────────────────────
try:
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    from deepface import DeepFace
    import cv2
    import numpy as np
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    FACE_RECOGNITION_AVAILABLE = False
    DeepFace: Any = None

try:
    import pytesseract
    from PIL import Image
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

try:
    from google import genai as _genai
    from google.genai import types as _types
except ImportError:
    _genai = None  # type: ignore
    _types = None  # type: ignore

genai: Any = _genai
types: Any = _types

GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", "auto")
GEMINI_VISION_AVAILABLE = bool(genai and types and GEMINI_API_KEY)
_GEMINI_CLIENT = None
_GEMINI_MODEL_NAME: Optional[str] = None
TESSERACT_ACCEPT_CONFIDENCE = float(os.getenv("TESSERACT_ACCEPT_CONFIDENCE", "75"))
GEMINI_ACCEPT_CONFIDENCE = float(os.getenv("GEMINI_ACCEPT_CONFIDENCE", "55"))

try:
    from rapidfuzz import process, fuzz
    FUZZY_AVAILABLE = True
except ImportError:
    FUZZY_AVAILABLE = False

# ─────────────────────────────────────────────
# MOCK DATA & SESSION STATE
# ─────────────────────────────────────────────
MOCK_ROSTER = [
    {"student_id": "2301688", "full_name": "Obi Ikechukwu", "program": "Computer Science"},
    {"student_id": "2301689", "full_name": "Adeyemi Oluwaseun", "program": "Electrical Engineering"},
    {"student_id": "2301690", "full_name": "Chibuike Nwosu", "program": "Electrical Engineering"},
    {"student_id": "2301691", "full_name": "Fatima Abubakar", "program": "Electrical Engineering"},
    {"student_id": "2301692", "full_name": "Emeka Okafor", "program": "Electrical Engineering"},
    {"student_id": "2301693", "full_name": "Blessing Eze", "program": "Electrical Engineering"},
]

ACTIVE_SESSIONS = {}

# ─────────────────────────────────────────────
# UTILITY FUNCTIONS
# ─────────────────────────────────────────────

def haversine(lat1, lng1, lat2, lng2):
    """Calculate distance in meters between two GPS coordinates."""
    R = 6371000 # Earth radius in meters
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lng2 - lng1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

def fuzzy_match_name(ocr_name: str, roster: list, threshold: int = 75) -> dict:
    """Matches OCR text against roster using token_sort_ratio."""
    if not FUZZY_AVAILABLE:
        return {"ocr_text": ocr_name, "matched_student": roster[0], "confidence": 100, "review_needed": False}
    
    roster_names = [s["full_name"] for s in roster]
    match, score, idx = process.extractOne(ocr_name, roster_names, scorer=fuzz.token_sort_ratio)
    
    if score >= threshold:
        return {"ocr_text": ocr_name, "matched_student": roster[idx], "confidence": score, "review_needed": False}
    return {"ocr_text": ocr_name, "matched_student": None, "confidence": score, "review_needed": True, "closest": match}


def _get_gemini_client():
    """Create and cache a Gemini client lazily for OCR fallback."""
    global _GEMINI_CLIENT
    if _GEMINI_CLIENT is not None:
        return _GEMINI_CLIENT
    if not GEMINI_VISION_AVAILABLE:
        return None
    try:
        _GEMINI_CLIENT = genai.Client(api_key=GEMINI_API_KEY)
        return _GEMINI_CLIENT
    except Exception as exc:
        logger.warning("Gemini Vision client init failed: %s", exc)
        return None


def get_valid_model_name(api_key_str: str) -> str:
    """
    Dynamically find a working Google Gemini model to avoid 404 errors.

    Preference order keeps OCR on a fast, supported model when available, but
    falls back cleanly if the preferred model is not exposed by the API.
    """
    preferred_override = os.getenv("GEMINI_VISION_MODEL", "auto").strip()

    try:
        client = genai.Client(api_key=api_key_str)

        all_models = [
            model.name.replace("models/", "")
            for model in client.models.list()
            if getattr(model, "name", None)
        ]

        priority_order = [
            "gemini-2.5-flash",
            "gemini-2.0-flash",
            "gemini-1.5-flash",
            "gemini-pro",
        ]

        if preferred_override and preferred_override.lower() != "auto":
            if preferred_override in all_models:
                print(f"[Model] Selected AI Model dynamically: {preferred_override}")
                return preferred_override
            logger.warning(
                "Preferred Gemini model '%s' is not available; using discovery fallback.",
                preferred_override,
            )

        for preferred in priority_order:
            if preferred in all_models:
                print(f"[Model] Selected AI Model dynamically: {preferred}")
                return preferred

        if all_models:
            print(f"[Model] Falling back to first available model: {all_models[0]}")
            return all_models[0]

    except Exception as exc:
        print(f"[Model WARNING] Discovery failed ({exc}). Defaulting to 'gemini-1.5-flash'.")

    return "gemini-1.5-flash"


def _get_gemini_model_name() -> str:
    """Resolve and cache a valid Gemini model name for OCR fallback."""
    global _GEMINI_MODEL_NAME
    if _GEMINI_MODEL_NAME:
        return _GEMINI_MODEL_NAME

    if not GEMINI_API_KEY or genai is None:
        _GEMINI_MODEL_NAME = "gemini-1.5-flash"
        return _GEMINI_MODEL_NAME

    _GEMINI_MODEL_NAME = get_valid_model_name(GEMINI_API_KEY)
    return _GEMINI_MODEL_NAME


def _normalize_extracted_names(names: list[str]) -> list[str]:
    """Normalize OCR lines into clean candidate full names."""
    cleaned: list[str] = []
    for raw in names:
        # Keep alphabetic characters and common name punctuation.
        normalized = re.sub(r"[^A-Za-z\-\s']", " ", raw)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        if len(normalized) < 5:
            continue
        cleaned.append(normalized)

    # Preserve order while removing duplicates.
    seen = set()
    deduped = []
    for item in cleaned:
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _has_meaningful_name_content(names: list[str]) -> bool:
    """
    Decide if OCR output contains enough usable name information.

    Heuristic: at least one candidate with 2+ alphabetic tokens (e.g., first + last name).
    """
    if not names:
        return False

    for line in names:
        tokens = re.findall(r"[A-Za-z]{2,}", line)
        if len(tokens) >= 2:
            return True
    return False


def _score_name_quality(names: list[str]) -> float:
    """
    Estimate how usable the extracted OCR names are.

    The score is intentionally simple: more alphabetic tokens and cleaner text
    produce a higher score, while noisy strings are penalized.
    """
    if not names:
        return 0.0

    scores: list[float] = []
    for name in names:
        alpha_chars = sum(1 for char in name if char.isalpha())
        tokens = re.findall(r"[A-Za-z]{2,}", name)
        token_count = len(tokens)
        noise_chars = sum(1 for char in name if not char.isalnum() and char not in " -'")

        token_score = min(token_count, 3) / 3 * 60.0
        length_score = min(alpha_chars, 24) / 24 * 30.0
        noise_penalty = min(noise_chars * 4.0, 25.0)
        scores.append(max(0.0, min(100.0, token_score + length_score - noise_penalty)))

    return round(sum(scores) / len(scores), 1)


def _extract_names_tesseract(image_path: str) -> list[str]:
    """Run Tesseract OCR and return normalized candidate names."""
    if not OCR_AVAILABLE:
        return []

    text = pytesseract.image_to_string(Image.open(image_path), config="--psm 6")
    raw_lines = [line.strip() for line in text.split("\n") if line.strip()]
    return _normalize_extracted_names(raw_lines)


def _extract_json_object(text: str) -> Optional[dict]:
    """Extract the first JSON object from a model response string."""
    if not text:
        return None

    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.replace("json\n", "", 1).strip()

    start_idx = text.find("{")
    end_idx = text.rfind("}")
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        return None

    try:
        return json.loads(text[start_idx : end_idx + 1])
    except json.JSONDecodeError:
        return None


def _extract_names_gemini_vision(image_path: str) -> list[str]:
    """Use Gemini Vision to read handwritten names when local OCR is weak."""
    client = _get_gemini_client()
    if client is None:
        return []

    try:
        with open(image_path, "rb") as image_file:
            image_bytes = image_file.read()

        prompt = (
            "Read this attendance sheet image and extract only student full names. "
            "Return strict JSON in this exact format: "
            '{"names": ["First Last", "Another Name"]}. '
            "Do not include any extra text."
        )

        model_name = _get_gemini_model_name()
        response = client.models.generate_content(
            model=model_name,
            contents=[
                prompt,
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
            ],
        )
        payload = _extract_json_object(getattr(response, "text", "") or "")
        if not payload:
            logger.warning("Gemini Vision response did not contain valid JSON.")
            return []

        names = payload.get("names", [])
        if not isinstance(names, list):
            return []

        return _normalize_extracted_names([str(name) for name in names])
    except Exception as exc:
        logger.warning("Gemini Vision OCR failed: %s", exc)
        return []


def extract_names_with_ocr_router(image_path: str) -> tuple[list[str], str, float, Optional[str]]:
    """
    Route OCR between Tesseract and Gemini Vision.

    Flow:
    1) Attempt Tesseract first (cheap, local).
    2) If output lacks meaningful name data, fall back to Gemini Vision.
    3) If both fail, return mock-safe output to keep endpoint operational.
    """
    fallback_reason: Optional[str] = None

    tesseract_names: list[str] = []
    tesseract_confidence = 0.0
    if OCR_AVAILABLE:
        try:
            tesseract_names = _extract_names_tesseract(image_path)
        except Exception as exc:
            fallback_reason = f"Tesseract OCR failed: {exc}"
            logger.warning(fallback_reason)
        else:
            tesseract_confidence = _score_name_quality(tesseract_names)
            if _has_meaningful_name_content(tesseract_names) and tesseract_confidence >= TESSERACT_ACCEPT_CONFIDENCE:
                return tesseract_names, "tesseract", tesseract_confidence, None
            fallback_reason = (
                "Tesseract output had insufficient confidence "
                f"({tesseract_confidence}/100)"
            )
            logger.info("%s; attempting Gemini Vision fallback.", fallback_reason)
    else:
        fallback_reason = "Tesseract OCR is unavailable"

    if GEMINI_VISION_AVAILABLE:
        gemini_names = _extract_names_gemini_vision(image_path)
        gemini_confidence = _score_name_quality(gemini_names)
        if _has_meaningful_name_content(gemini_names) and gemini_confidence >= GEMINI_ACCEPT_CONFIDENCE:
            return gemini_names, "gemini_vision", gemini_confidence, fallback_reason
        if gemini_names:
            # Return whatever Gemini extracted even if heuristic is conservative.
            return gemini_names, "gemini_vision_low_confidence", gemini_confidence, fallback_reason

    if tesseract_names:
        return tesseract_names, "tesseract_low_confidence", tesseract_confidence, fallback_reason

    return ["Adeyemi Oluwaseun", "Chibuike Nw0su"], "mock", 0.0, fallback_reason


def _summarize_check_results(checks: dict[str, dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Split check results into passed and failed human-readable summaries."""
    passed_checks: list[str] = []
    failed_checks: list[str] = []

    for check_name, check_data in checks.items():
        message = check_data.get("message")

        if check_data.get("passed") is True:
            passed_checks.append(message or f"{check_name} passed")
        else:
            failed_checks.append(message or f"{check_name} failed")

    return passed_checks, failed_checks


def _summarize_scan_results(matches: list[dict[str, Any]], extracted_count: int) -> tuple[list[str], list[str], str]:
    """
    Summarize sheet-scan results into readable pass/fail reasons.

    This keeps the raw OCR/match output intact while adding a single verdict
    layer that makes the response easier to consume from a UI or mobile client.
    """
    passed_checks: list[str] = []
    failed_checks: list[str] = []

    if extracted_count <= 0:
        failed_checks.append("No usable names were extracted from the sheet")
        return passed_checks, failed_checks, "REVIEW_REQUIRED"

    passed_checks.append(f"OCR extracted {extracted_count} candidate name(s)")

    matched_count = sum(1 for match in matches if match.get("matched_student"))
    review_count = sum(1 for match in matches if match.get("review_needed"))

    if matched_count > 0:
        passed_checks.append(f"{matched_count} extracted name(s) matched the roster")
    else:
        failed_checks.append("No extracted names matched the roster")

    if review_count > 0:
        failed_checks.append(f"{review_count} match(es) need manual review")

    verdict = "PROCESSED" if not failed_checks else "REVIEW_REQUIRED"
    return passed_checks, failed_checks, verdict

# ─────────────────────────────────────────────
# CORE API
# ─────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    if FACE_RECOGNITION_AVAILABLE:
        print("✅ DeepFace + OpenCV ready (Biometric mode active)")
    else:
        print("⚠️  DeepFace/OpenCV not installed: Biometric mode in MOCK")

    if OCR_AVAILABLE:
        print("✅ Tesseract OCR ready (Sheet Scanner active)")
    else:
        print("⚠️  Tesseract not installed: OCR in MOCK")

    if GEMINI_VISION_AVAILABLE:
        print(f"✅ Gemini Vision fallback ready ({_get_gemini_model_name()})")
    else:
        print("⚠️  Gemini Vision fallback unavailable (set GOOGLE_API_KEY and install google-genai)")

    if GEMINI_VISION_AVAILABLE:
        print(f"✅ Gemini model resolver armed ({_get_gemini_model_name()})")

    if FUZZY_AVAILABLE:
        print("✅ RapidFuzz ready (Fuzzy matching active)")
    else:
        print("⚠️  RapidFuzz not installed: Matching in MOCK")

    yield


app = FastAPI(title="Akadverse Attendance AI", version="2.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class BiometricRequest(BaseModel):
    student_id: str
    course_id: str
    session_id: str
    password: str
    gps_lat: float
    gps_lng: float
    snapshot_base64: str
    tenant_id: str = "akadverse"

@app.post("/attendance/biometric")
async def biometric_attendance(req: BiometricRequest):
    """Mode 1: GPS + Password + Face Match verification."""
    session = ACTIVE_SESSIONS.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    results: dict[str, Any] = {"checks": {}, "timestamp": datetime.now().isoformat()}

    # Keep password lookup defensive so a malformed session record does not crash the request.
    passwords = session.get("passwords") or []
    current_idx = session.get("current_idx", 0)
    expected_password = None
    if isinstance(passwords, list) and 0 <= current_idx < len(passwords):
        expected_password = passwords[current_idx]

    # Check 1: Password
    is_valid_pwd = expected_password is not None and req.password == expected_password
    results["checks"]["password"] = {
        "passed": is_valid_pwd,
        "expected_available": expected_password is not None,
        "message": "Password matched" if is_valid_pwd else "Password mismatch or session password unavailable",
    }

    # Check 2: GPS Geofence
    dist = haversine(req.gps_lat, req.gps_lng, session["lat"], session["lng"])
    radius = session.get("radius", 0)
    is_in_range = dist <= radius
    results["checks"]["gps"] = {
        "passed": is_in_range,
        "distance": round(dist, 1),
        "radius": radius,
        "message": (
            f"GPS within range ({round(dist, 1)}m <= {radius}m)"
            if is_in_range
            else f"GPS outside allowed range ({round(dist, 1)}m > {radius}m)"
        ),
    }

    # Check 3: Face Verification
    temp_img = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4()}.jpg")
    profile_path = os.path.join(PROFILE_DIR, f"{req.student_id}.jpg")
    
    try:
        try:
            image_payload = req.snapshot_base64.split(",")[-1]
            image_bytes = base64.b64decode(image_payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid snapshot_base64 payload: {exc}") from exc

        with open(temp_img, "wb") as f:
            f.write(image_bytes)

        if FACE_RECOGNITION_AVAILABLE and os.path.exists(profile_path):
            try:
                v_res = DeepFace.verify(
                    img1_path=temp_img,
                    img2_path=profile_path,
                    model_name="ArcFace",
                    enforce_detection=False,
                )
                face_verified = bool(v_res.get("verified"))
                face_distance = v_res.get("distance")
                results["checks"]["face"] = {
                    "passed": face_verified,
                    "confidence": round(1 - face_distance, 3) if isinstance(face_distance, (int, float)) else None,
                    "message": "Face match confirmed" if face_verified else "Face mismatch detected",
                }
            except Exception as exc:
                results["checks"]["face"] = {
                    "passed": False,
                    "confidence": None,
                    "message": f"Face verification failed: {exc}",
                }
        else:
            results["checks"]["face"] = {
                "passed": True,
                "confidence": None,
                "message": "Biometric bypassed (No profile image or face SDK unavailable)",
            }
    finally:
        if os.path.exists(temp_img): os.remove(temp_img)

    # Verdict
    success = all(c.get("passed") is True for c in results["checks"].values())
    passed_checks, failed_checks = _summarize_check_results(results["checks"])
    results["verdict"] = "ATTENDED" if success else "REJECTED"
    results["passed_checks"] = passed_checks
    results["failed_checks"] = failed_checks
    results["verdict_reason"] = (
        "All biometric checks passed."
        if success
        else "Rejected because one or more checks failed: " + "; ".join(failed_checks)
    )
    
    if success:
        print(f"[KAFKA MOCK] Published event 'attendance.recorded' for {req.student_id}")
    
    return results

@app.post("/attendance/session/create")
async def create_session(course_id: str = Form(...), lat: float = Form(...), lng: float = Form(...), radius: int = Form(100)):
    """Creates a class session with a rotating 6-character password sequence."""
    s_id = f"SES-{uuid.uuid4().hex[:8].upper()}"
    pwds = ["".join(random.choices(string.ascii_uppercase + string.digits, k=6)) for _ in range(3)]
    
    ACTIVE_SESSIONS[s_id] = {
        "course_id": course_id, "lat": lat, "lng": lng, "radius": radius,
        "passwords": pwds, "current_idx": 0, "created_at": datetime.now().isoformat()
    }
    return {"session_id": s_id, "active_password": pwds[0], "all_passwords": pwds}

@app.post("/attendance/sheet/scan")
async def scan_sheet(image: UploadFile = File(...), course_id: str = Form(...)):
    """Mode 2: OCR Scanner for physical attendance sheets."""
    tmp_path = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4()}.jpg")
    try:
        if image.content_type and not image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Uploaded file must be an image")

        with open(tmp_path, "wb") as f: shutil.copyfileobj(image.file, f)

        extracted, ocr_engine, ocr_confidence, fallback_reason = extract_names_with_ocr_router(tmp_path)

        matches = [fuzzy_match_name(name, MOCK_ROSTER) for name in extracted]
        passed_checks, failed_checks, verdict = _summarize_scan_results(matches, len(extracted))
        verdict_reason = (
            "Sheet processed successfully."
            if verdict == "PROCESSED"
            else "Sheet requires review: " + "; ".join(failed_checks)
        )
        
        print(f"[KAFKA MOCK] Published event 'attendance.sheet_processed' for {course_id}")
        return {
            "course_id": course_id,
            "extracted_count": len(extracted),
            "ocr_engine_used": ocr_engine,
            "ocr_confidence": ocr_confidence,
            "ocr_fallback_triggered": ocr_engine != "tesseract",
            "ocr_fallback_reason": fallback_reason,
            "verdict": verdict,
            "verdict_reason": verdict_reason,
            "passed_checks": passed_checks,
            "failed_checks": failed_checks,
            "matches": matches,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Sheet scanning failed for course %s", course_id)
        raise HTTPException(status_code=500, detail=f"Failed to scan attendance sheet: {exc}")
    finally:
        if os.path.exists(tmp_path): os.remove(tmp_path)

@app.post("/attendance/enrol-face")
async def enrol_face(student_id: str = Form(...), image: UploadFile = File(...)):
    """Enrol a student profile photo."""
    path = os.path.join(PROFILE_DIR, f"{student_id}.jpg")
    with open(path, "wb") as f: shutil.copyfileobj(image.file, f)
    return {"status": "success", "message": f"Enrolled {student_id}"}

@app.get("/health")
def health():
    return {
        "status": "ok",
        "face_engine": FACE_RECOGNITION_AVAILABLE,
        "ocr_engine": OCR_AVAILABLE,
        "gemini_vision_fallback": GEMINI_VISION_AVAILABLE,
    }

if __name__ == "__main__":
    reload_enabled = os.getenv("ATTENDANCE_RELOAD", "0") == "1"
    uvicorn.run("attendance_ai:app", host="127.0.0.1", port=8018, reload=reload_enabled)
    
#use uvicorn attendance_ai:app --host 127.0.0.1 --port 8018 --reload to run the server or uv run uvicorn attendance_ai:app --reload --port 8018 if uv is installed.