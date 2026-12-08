import os
import io
import time
import uuid
import json
import asyncio
import sqlite3
import smtplib
import threading
from email.message import EmailMessage
from typing import List, Optional
from datetime import datetime, timedelta
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, BackgroundTasks, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from ultralytics import YOLO
from PIL import Image, UnidentifiedImageError

# Load .env credentials safely
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ─── Email Config ─────────────────────────────────────────────────────
EMAIL_USER = os.getenv("EMAIL_USER", "gamehater005@gmail.com")
EMAIL_PASS = os.getenv("EMAIL_PASS", "YOUR_APP_PASSWORD_HERE")

# ─── Fix 1: Orphan Image Cleanup ──────────────────────────────────────
def cleanup_orphan_images():
    """
    Deletes uploads/tmp_* files older than 1 hour.
    These are images saved during /analyze that were never confirmed via /submit.
    Called once at server startup.
    """
    uploads_dir = "uploads"
    if not os.path.exists(uploads_dir):
        return
    cutoff = datetime.now() - timedelta(hours=1)
    count = 0
    for fname in os.listdir(uploads_dir):
        if fname.startswith("tmp_"):
            fpath = os.path.join(uploads_dir, fname)
            try:
                mtime = datetime.fromtimestamp(os.path.getmtime(fpath))
                if mtime < cutoff:
                    os.remove(fpath)
                    count += 1
            except Exception as e:
                print(f"[Cleanup] Could not remove {fpath}: {e}")
    print(f"[Cleanup] ✅ Removed {count} orphan tmp_ file(s) older than 1 hour")

# ─── Lifespan: startup tasks ──────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs("uploads", exist_ok=True)
    init_db()
    cleanup_orphan_images()   # Fix 1: clean up leftover tmp_ files on boot
    yield

# ─── App Setup ────────────────────────────────────────────────────────
app = FastAPI(title="IRDDP API", version="3.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("uploads", exist_ok=True)
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

# ─── Database ─────────────────────────────────────────────────────────
DB_FILE = "reports.db"

def init_db():
    # Fix 5: use context manager for DB safety
    with sqlite3.connect(DB_FILE) as conn:
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS reports (
                id                    INTEGER PRIMARY KEY AUTOINCREMENT,
                report_id             TEXT UNIQUE,
                citizen_name          TEXT,
                citizen_email         TEXT,
                citizen_phone         TEXT,
                location              TEXT,
                total_potholes        INTEGER DEFAULT 0,
                worst_severity        TEXT,
                overall_priority      TEXT,
                max_confidence        REAL,
                image_count           INTEGER DEFAULT 1,
                image_paths           TEXT,
                processed_image_paths TEXT,
                status                TEXT DEFAULT 'OPEN',
                created_at            TEXT
            )
        ''')
        migrations = [
            "ALTER TABLE reports ADD COLUMN total_potholes INTEGER DEFAULT 0",
            "ALTER TABLE reports ADD COLUMN worst_severity TEXT",
            "ALTER TABLE reports ADD COLUMN overall_priority TEXT",
            "ALTER TABLE reports ADD COLUMN max_confidence REAL",
            "ALTER TABLE reports ADD COLUMN image_count INTEGER DEFAULT 1",
            "ALTER TABLE reports ADD COLUMN image_paths TEXT",
            "ALTER TABLE reports ADD COLUMN processed_image_paths TEXT",
        ]
        for sql in migrations:
            try:
                cursor.execute(sql)
            except sqlite3.OperationalError:
                pass

def save_report_to_db(data: dict):
    try:
        # Fix 5: context manager — auto-commits on success, auto-rolls back on exception
        with sqlite3.connect(DB_FILE) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO reports (
                    report_id, citizen_name, citizen_email, citizen_phone, location,
                    total_potholes, worst_severity, overall_priority, max_confidence,
                    image_count, image_paths, processed_image_paths, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                data.get("report_id"),
                data.get("citizen_name", ""),
                data.get("citizen_email", ""),
                data.get("citizen_phone", ""),
                data.get("location", ""),
                data.get("total_potholes", 0),
                data.get("worst_severity", ""),
                data.get("overall_priority", ""),
                data.get("max_confidence", 0.0),
                data.get("image_count", 1),
                json.dumps(data.get("image_paths", [])),
                json.dumps(data.get("processed_image_paths", [])),
                data.get("status", "OPEN"),
                data.get("created_at", datetime.now().isoformat()),
            ))
        print(f"[DB] ✅ Saved report {data.get('report_id')}")
    except Exception as e:
        print(f"[DB] ❌ Save Error: {e}")

# ─── Fix 3 & 4: File Type + Size Validation ───────────────────────────
MAX_FILE_SIZE_BYTES  = 10 * 1024 * 1024   # 10 MB per image
MAX_BATCH_SIZE_BYTES = 50 * 1024 * 1024   # 50 MB total

MAGIC_BYTES = {
    "jpeg": (b"\xFF\xD8\xFF",),
    "png":  (b"\x89\x50\x4E\x47",),
    # WEBP: starts with RIFF at 0 and WEBP at byte 8
}

def validate_image_file(filename: str, contents: bytes) -> None:
    """
    Raises HTTPException(400) if:
    - file size exceeds 10 MB
    - magic bytes don't match JPEG, PNG, or WEBP
    """
    # Size check
    if len(contents) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=400,
            detail={
                "filename": filename,
                "reason": f"File too large ({len(contents) // (1024*1024)}MB). Max allowed is 10MB per image."
            }
        )
    # Magic bytes check
    header = contents[:12]
    is_jpeg = header[:3] == b"\xFF\xD8\xFF"
    is_png  = header[:4] == b"\x89\x50\x4E\x47"
    is_webp = header[:4] == b"\x52\x49\x46\x46" and header[8:12] == b"\x57\x45\x42\x50"

    if not (is_jpeg or is_png or is_webp):
        raise HTTPException(
            status_code=400,
            detail={
                "filename": filename,
                "reason": "Invalid file type. Only JPEG, PNG, and WEBP images are accepted."
            }
        )

# ─── Email ────────────────────────────────────────────────────────────
def send_email_task(
    citizen_name: str,
    citizen_email: str,
    report_id: str,
    total_potholes: int,
    worst_severity: str,
    overall_priority: str,
    image_count: int,
    location: str,
):
    if not citizen_email or "@" not in citizen_email:
        print(f"[Email] Skipping — invalid address: {citizen_email}")
        return

    action_map = {
        "LOW":      "Regular monitoring has been scheduled.",
        "MEDIUM":   "A repair has been scheduled.",
        "HIGH":     "Immediate maintenance has been flagged.",
        "CRITICAL": "Emergency response team has been notified.",
        "CLEAR":    "No action needed — road is in good condition.",
    }
    action_note = action_map.get(overall_priority, "Under review.")

    msg = EmailMessage()
    msg["Subject"] = f"Road Damage Report Confirmed — {report_id}"
    msg["From"]    = EMAIL_USER
    msg["To"]      = citizen_email

    body = f"""Hello {citizen_name or 'Citizen'},

Your road damage report has been officially submitted and recorded.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
REPORT DETAILS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Report ID       : {report_id}
Location        : {location or 'Not specified'}
Images Analyzed : {image_count}
Total Potholes  : {total_potholes}
Worst Severity  : {worst_severity}
Priority Level  : {overall_priority}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Next Step: {action_note}

Track your report anytime using Report ID: {report_id}

Thank you for helping improve road infrastructure.

Regards,
Intelligent Road Damage Detection and Prioritization System
VI Semester Capstone Project — CSE
"""
    msg.set_content(body)

    try:
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.ehlo()
        server.starttls()
        server.ehlo()
        server.login(EMAIL_USER, EMAIL_PASS)
        server.send_message(msg)
        server.quit()
        print(f"[Email] ✅ Sent to {citizen_email} for {report_id}")
    except smtplib.SMTPAuthenticationError as e:
        print(f"[Email] ❌ Auth failed — SMTP code: {e.smtp_code}, message: {e.smtp_error}")
        print(f"[Email]    EMAIL_USER={EMAIL_USER}")
        print(f"[Email]    EMAIL_PASS length={len(EMAIL_PASS)} chars (should be 16)")
    except Exception as e:
        print(f"[Email] ❌ Failed ({type(e).__name__}): {e}")

# ─── Priority Helpers ─────────────────────────────────────────────────
PRIORITY_ORDER = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

def score_to_priority(score: float) -> tuple:
    if score < 1.5:  return "LOW",      "Monitor"
    if score <= 2.5: return "MEDIUM",   "Schedule Repair"
    if score <= 3.2: return "HIGH",     "Immediate Maintenance"
    return            "CRITICAL",  "Emergency Response Required"

def pick_worst_priority(p1: str, p2: str) -> str:
    i1 = PRIORITY_ORDER.index(p1) if p1 in PRIORITY_ORDER else 0
    i2 = PRIORITY_ORDER.index(p2) if p2 in PRIORITY_ORDER else 0
    return PRIORITY_ORDER[max(i1, i2)]

def pick_worst_severity(s1: str, s2: str) -> str:
    order = ["Minor", "Moderate", "Severe"]
    i1 = order.index(s1) if s1 in order else 0
    i2 = order.index(s2) if s2 in order else 0
    return order[max(i1, i2)]

# ─── Model & Live Detection Config ───────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = "best.pt"
MAX_LIVE_FRAME_BYTES = 2 * 1024 * 1024  # 2 MB
LIVE_IMGSZ = 640
LIVE_MAX_IMAGE_DIM = 4096

def _parse_conf_threshold(raw_val: Optional[str], default: float = 0.35) -> float:
    try:
        val = float(raw_val) if raw_val is not None and str(raw_val).strip() != "" else default
    except (TypeError, ValueError):
        return default
    return max(0.05, min(0.99, val))

LIVE_CONF_THRESHOLD = _parse_conf_threshold(os.getenv("LIVE_CONF_THRESHOLD"), 0.35)

def resolve_model_path() -> str:
    """Resolve YOLO_MODEL_PATH with fallback to best.pt (never auto-download)."""
    configured = (os.getenv("YOLO_MODEL_PATH") or "").strip()
    candidate = configured or DEFAULT_MODEL_PATH
    if not os.path.isabs(candidate) and not os.path.isfile(candidate):
        rel_to_app = os.path.join(BASE_DIR, candidate)
        if os.path.isfile(rel_to_app):
            return rel_to_app
    return candidate

def load_single_yolo_model(path: str):
    """Load one existing YOLOv8 checkpoint without crashing or auto-downloading."""
    if not os.path.isfile(path):
        err = (
            f"YOLOv8 model file not found at '{path}'. "
            "Place best.pt in the backend directory or set YOLO_MODEL_PATH."
        )
        print(f"[Model] ❌ {err}")
        return None, err
    try:
        print(f"[Model] Loading single YOLOv8 model from: {path}")
        loaded = YOLO(path)
        print(f"[Model] ✅ Loaded single YOLOv8 model from: {path}")
        return loaded, None
    except Exception as e:
        err = f"Failed to load YOLOv8 model from '{path}': {e}"
        print(f"[Model] ❌ {err}")
        return None, err

model_path = resolve_model_path()
app.state.model, app.state.model_error = load_single_yolo_model(model_path)
model_inference_lock = threading.Lock()

def extract_filtered_detections(yolo_result, width: int, height: int, conf_threshold: float) -> tuple:
    """Filter boxes by confidence/geometry and compute per-box severity weights."""
    full_area = max(1, width * height)
    boxes = yolo_result.boxes
    detections = []
    max_conf = 0.0

    if boxes is not None:
        for box in boxes:
            confidence = float(box.conf[0])
            if confidence < conf_threshold:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x1 = max(0.0, min(float(width), x1))
            y1 = max(0.0, min(float(height), y1))
            x2 = max(0.0, min(float(width), x2))
            y2 = max(0.0, min(float(height), y2))
            if x2 <= x1 or y2 <= y1:
                continue

            if confidence > max_conf:
                max_conf = confidence

            bbox_area = (x2 - x1) * (y2 - y1)
            area_ratio = (bbox_area / full_area) * 100.0
            weight = 1 if area_ratio < 4 else 2 if area_ratio <= 10 else 3
            severity = "Minor" if weight == 1 else "Moderate" if weight == 2 else "Severe"

            detections.append({
                "confidence": confidence,
                "weight":     weight,
                "severity":   severity,
                "bbox":       [x1, y1, x2, y2],
            })

    return detections, max_conf

def assess_frame_detections(detections: list, max_conf: float) -> dict:
    """Compute overall and per-detection severity, score, and priority using existing formulas."""
    if not detections:
        return {
            "pothole_count":      0,
            "overall_priority":   "CLEAR",
            "recommended_action": "No action needed",
            "worst_severity":     "None",
            "max_conf":           0.0,
            "final_score":        0.0,
            "detections":         [],
        }

    pothole_count = len(detections)
    severity_weights = [d["weight"] for d in detections]
    density_weight = 1 if pothole_count == 1 else 2 if pothole_count <= 3 else 3
    conf_multiplier = 1.0 if max_conf <= 0.85 else 1.2
    avg_severity = sum(severity_weights) / pothole_count
    base_score = (avg_severity * 0.6) + (density_weight * 0.4)
    final_score = base_score * conf_multiplier

    overall_priority, recommended_action = score_to_priority(final_score)
    max_weight = max(severity_weights)
    worst_severity = "Minor" if max_weight == 1 else "Moderate" if max_weight == 2 else "Severe"

    assessed = []
    for d in detections:
        det_conf_mult = 1.0 if d["confidence"] <= 0.85 else 1.2
        det_score = round(((d["weight"] * 0.6) + (density_weight * 0.4)) * det_conf_mult, 2)
        det_priority, _ = score_to_priority(det_score)
        assessed.append({
            "bbox":       [round(v, 2) for v in d["bbox"]],
            "confidence": round(d["confidence"], 4),
            "severity":   d["severity"],
            "priority":   det_priority,
            "score":      det_score,
        })

    return {
        "pothole_count":      pothole_count,
        "overall_priority":   overall_priority,
        "recommended_action": recommended_action,
        "worst_severity":     worst_severity,
        "max_conf":           max_conf,
        "final_score":        round(final_score, 2),
        "detections":         assessed,
    }

# ─── /analyze — AI only, NO side effects ─────────────────────────────
@app.post("/analyze")
async def analyze_images(
    request: Request,
    files: List[UploadFile] = File(...),
):
    """
    Phase 1: Run AI detection only.
    Fix 1: Images saved with tmp_ prefix. Renamed to permanent on /submit.
    Fix 3&4: Validates file type (magic bytes) and size before processing.
    Does NOT generate Report ID, does NOT save to DB, does NOT send email.
    """
    if request.app.state.model is None:
        raise HTTPException(
            status_code=503,
            detail=request.app.state.model_error or "AI model unavailable. Ensure best.pt exists."
        )

    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 images allowed")

    # Fix 3&4: Read all files first and validate total batch size
    file_contents = []
    total_bytes = 0
    for file in files:
        contents = await file.read()
        total_bytes += len(contents)
        if total_bytes > MAX_BATCH_SIZE_BYTES:
            raise HTTPException(
                status_code=400,
                detail={
                    "filename": file.filename,
                    "reason": "Total batch size exceeds 50MB limit. Please reduce the number or size of images."
                }
            )
        # Fix 3&4: Validate individual file
        validate_image_file(file.filename, contents)
        file_contents.append((file.filename, contents))

    timestamp_base = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_total_potholes   = 0
    batch_overall_priority = "LOW"
    batch_worst_severity   = "Minor"
    batch_max_confidence   = 0.0
    batch_image_paths      = []
    batch_processed_paths  = []
    batch_has_detection    = False
    results_list           = []

    try:
        for idx, (filename, contents) in enumerate(file_contents):
            timestamp_str = f"{timestamp_base}_{idx:02d}"
            safe_filename = (
                filename
                .replace(" ", "_").replace("/", "_").replace("\\", "_")
            )

            # Fix 1: Save with tmp_ prefix — will be renamed on /submit
            file_path = os.path.join("uploads", f"tmp_{timestamp_str}_{safe_filename}")

            with open(file_path, "wb") as f:
                f.write(contents)

            image        = Image.open(io.BytesIO(contents)).convert("RGB")
            width, height = image.size

            with model_inference_lock:
                yolo_results = request.app.state.model(image)

            detections, max_conf = extract_filtered_detections(
                yolo_results[0], width, height, conf_threshold=0.6
            )
            assessment = assess_frame_detections(detections, max_conf)

            processed_file_path = file_path  # default if no detection
            image_report        = None

            if detections:
                batch_has_detection = True
                pothole_count    = assessment["pothole_count"]
                priority         = assessment["overall_priority"]
                action           = assessment["recommended_action"]
                severity_label   = assessment["worst_severity"]

                batch_total_potholes   += pothole_count
                batch_max_confidence    = max(batch_max_confidence, max_conf)
                batch_overall_priority  = pick_worst_priority(batch_overall_priority, priority)
                batch_worst_severity    = pick_worst_severity(batch_worst_severity, severity_label)

                result_img  = yolo_results[0].plot()
                res_pil     = Image.fromarray(result_img[:, :, ::-1]).convert("RGB")
                # Fix 1: processed image also gets tmp_ prefix
                proc_fname  = f"tmp_proc_{timestamp_str}_{safe_filename}"
                processed_file_path = os.path.join("uploads", proc_fname)
                res_pil.save(processed_file_path, format="JPEG")

                image_report = {
                    "image_index":        idx + 1,
                    "detected_potholes":  pothole_count,
                    "highest_severity":   severity_label,
                    "priority_level":     priority,
                    "recommended_action": action,
                    "confidence_level":   f"{max_conf:.4f}",
                }

            batch_image_paths.append(file_path)
            batch_processed_paths.append(processed_file_path)

            results_list.append({
                "filename":            filename,
                "image_index":         idx + 1,
                "image_url":           f"/{file_path}",
                "processed_image_url": f"/{processed_file_path}",
                "image_report":        image_report,
            })

        action_map = {
            "LOW":      "Monitor",
            "MEDIUM":   "Schedule Repair",
            "HIGH":     "Immediate Maintenance",
            "CRITICAL": "Emergency Response Required",
        }
        batch_summary = {
            "total_images":       len(file_contents),
            "total_potholes":     batch_total_potholes,
            "worst_severity":     batch_worst_severity if batch_has_detection else "None",
            "overall_priority":   batch_overall_priority if batch_has_detection else "CLEAR",
            "recommended_action": action_map.get(batch_overall_priority, "Monitor") if batch_has_detection else "No action needed",
            "max_confidence":     f"{batch_max_confidence:.4f}",
            "has_detection":      batch_has_detection,
        }

        return {
            "batch_summary":    batch_summary,
            "results":          results_list,
            "_image_paths":     batch_image_paths,
            "_processed_paths": batch_processed_paths,
        }

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# ─── /submit — Official confirmation: DB + Email + Report ID ──────────
class SubmitRequest(BaseModel):
    citizen_name:     str
    citizen_email:    Optional[str] = ""
    citizen_phone:    Optional[str] = ""
    location:         str
    image_paths:      List[str]
    processed_paths:  List[str]
    total_potholes:   int
    worst_severity:   str
    overall_priority: str
    max_confidence:   str
    has_detection:    bool
    total_images:     int

@app.post("/submit")
async def submit_report(payload: SubmitRequest, background_tasks: BackgroundTasks):
    """
    Phase 2: Citizen has reviewed and confirmed.
    Fix 1: Renames tmp_ images to permanent names.
    Fix 2: Uses uuid4 for collision-proof Report IDs.
    Fix 5: DB operations use context manager.
    """
    # Fix 2: UUID-based report ID — no collision risk, no silent overwrites
    uid       = uuid.uuid4().hex[:8].upper()
    report_id = f"RD-{datetime.now().year}-{uid}"
    created_at = datetime.now().isoformat()

    # Fix 1: Rename tmp_ files to permanent names
    permanent_image_paths     = []
    permanent_processed_paths = []

    for path in payload.image_paths:
        fname = os.path.basename(path)
        if fname.startswith("tmp_"):
            new_fname = fname[4:]  # strip "tmp_"
            new_path  = os.path.join("uploads", new_fname)
            try:
                os.rename(path, new_path)
                permanent_image_paths.append(new_path)
            except Exception as e:
                print(f"[Submit] Could not rename {path}: {e}")
                permanent_image_paths.append(path)  # fall back to original
        else:
            permanent_image_paths.append(path)

    for path in payload.processed_paths:
        fname = os.path.basename(path)
        if fname.startswith("tmp_"):
            new_fname = fname[4:]
            new_path  = os.path.join("uploads", new_fname)
            try:
                os.rename(path, new_path)
                permanent_processed_paths.append(new_path)
            except Exception as e:
                print(f"[Submit] Could not rename {path}: {e}")
                permanent_processed_paths.append(path)
        else:
            permanent_processed_paths.append(path)

    save_report_to_db({
        "report_id":             report_id,
        "citizen_name":          payload.citizen_name,
        "citizen_email":         payload.citizen_email,
        "citizen_phone":         payload.citizen_phone,
        "location":              payload.location,
        "total_potholes":        payload.total_potholes,
        "worst_severity":        payload.worst_severity,
        "overall_priority":      payload.overall_priority,
        "max_confidence":        float(payload.max_confidence),
        "image_count":           payload.total_images,
        "image_paths":           permanent_image_paths,
        "processed_image_paths": permanent_processed_paths,
        "status":                "OPEN",
        "created_at":            created_at,
    })

    if payload.citizen_email and "@" in payload.citizen_email:
        background_tasks.add_task(
            send_email_task,
            payload.citizen_name,
            payload.citizen_email,
            report_id,
            payload.total_potholes,
            payload.worst_severity,
            payload.overall_priority,
            payload.total_images,
            payload.location,
        )

    return {
        "report_id":               report_id,
        "created_at":              created_at,
        "status":                  "OPEN",
        "email_sent":              bool(payload.citizen_email and "@" in payload.citizen_email),
        # Return permanent paths so frontend can update image URLs (fixes 404 after rename)
        "permanent_image_paths":     permanent_image_paths,
        "permanent_processed_paths": permanent_processed_paths,
    }


# ─── /report/{report_id} ──────────────────────────────────────────────
@app.get("/report/{report_id}")
def get_report(report_id: str):
    # Fix 5: context manager
    with sqlite3.connect(DB_FILE) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM reports WHERE report_id = ?", (report_id,))
        row = cursor.fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="Report not found")

    data = dict(row)

    try:
        image_paths = json.loads(data.get("image_paths") or "[]")
    except Exception:
        image_paths = [data.get("image_paths", "")]
    try:
        processed_paths = json.loads(data.get("processed_image_paths") or "[]")
    except Exception:
        processed_paths = [data.get("processed_image_paths", "")]

    priority = data.get("overall_priority") or data.get("priority", "LOW")
    action_map = {
        "LOW":      "Monitor",
        "MEDIUM":   "Schedule Repair",
        "HIGH":     "Immediate Maintenance",
        "CRITICAL": "Emergency Response Required",
        "CLEAR":    "No action needed",
    }

    return {
        "report_id":           data["report_id"],
        "citizen_name":        data.get("citizen_name", ""),
        "citizen_email":       data.get("citizen_email", ""),
        "citizen_phone":       data.get("citizen_phone", ""),
        "location":            data.get("location", ""),
        "detected_potholes":   data.get("total_potholes") or data.get("pothole_count", 0),
        "highest_severity":    data.get("worst_severity") or data.get("severity", ""),
        "priority_level":      priority,
        "confidence_level":    f"{float(data.get('max_confidence') or data.get('confidence') or 0):.4f}",
        "recommended_action":  action_map.get(priority, "Monitor"),
        "image_count":         data.get("image_count", 1),
        "generated_at":        data.get("created_at", ""),
        "status":              data.get("status", "OPEN"),
        "processed_image_url": f"/{processed_paths[0]}" if processed_paths else "",
        "original_image_url":  f"/{image_paths[0]}"     if image_paths     else "",
        "all_image_urls":      [f"/{p}" for p in image_paths],
        "all_processed_urls":  [f"/{p}" for p in processed_paths],
    }


# ─── /send-email/{report_id} ──────────────────────────────────────────
@app.post("/send-email/{report_id}")
def resend_email(report_id: str):
    # Fix 5: context manager
    with sqlite3.connect(DB_FILE) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM reports WHERE report_id = ?", (report_id,))
        row = cursor.fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="Report not found")

    data = dict(row)
    if not data.get("citizen_email"):
        raise HTTPException(status_code=400, detail="No email address on record for this report")

    priority = data.get("overall_priority") or data.get("priority", "LOW")

    send_email_task(
        citizen_name     = data.get("citizen_name", ""),
        citizen_email    = data["citizen_email"],
        report_id        = data["report_id"],
        total_potholes   = data.get("total_potholes") or data.get("pothole_count", 0),
        worst_severity   = data.get("worst_severity") or data.get("severity", ""),
        overall_priority = priority,
        image_count      = data.get("image_count", 1),
        location         = data.get("location", ""),
    )

    return {"status": "success", "message": f"Email sent to {data['citizen_email']}"}



# --- /test-email ---
@app.get("/test-email")
def test_email():
    """Quick test: open http://localhost:8000/test-email in browser to diagnose email."""
    result = {}
    try:
        server = smtplib.SMTP("smtp.gmail.com", 587, timeout=10)
        server.ehlo()
        server.starttls()
        server.ehlo()
        result["smtp_connect"] = "ok"
        server.login(EMAIL_USER, EMAIL_PASS)
        result["smtp_login"] = "ok"
        msg = EmailMessage()
        msg["Subject"] = "IRDDP Email Test"
        msg["From"]    = EMAIL_USER
        msg["To"]      = EMAIL_USER
        msg.set_content("Test email from IRDDP backend. Email is working!")
        server.send_message(msg)
        server.quit()
        result["status"] = "Email sent successfully to " + EMAIL_USER
    except smtplib.SMTPAuthenticationError as e:
        result["smtp_connect"] = "ok"
        result["smtp_login"]   = f"Auth failed - code {e.smtp_code}: {str(e.smtp_error)}"
        result["fix"] = "Regenerate App Password at myaccount.google.com -> Security -> App Passwords"
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
    result["email_user"]        = EMAIL_USER
    result["email_pass_length"] = len(EMAIL_PASS)
    result["email_configured"]  = EMAIL_PASS != "YOUR_APP_PASSWORD_HERE"
    return result

# ─── Live Frame Inference & WebSocket ────────────────────────────────
def _process_live_frame_sync(model, frame_bytes: bytes, conf_threshold: float) -> dict:
    """Validate, decode, and run single-model YOLOv8 inference on an in-memory JPEG frame."""
    if not frame_bytes:
        return {"type": "error", "code": "empty_frame", "detail": "Empty frame received."}
    if len(frame_bytes) > MAX_LIVE_FRAME_BYTES:
        return {"type": "error", "code": "frame_too_large", "detail": "Frame exceeds 2 MB maximum size."}
    if len(frame_bytes) < 3 or frame_bytes[:3] != b"\xFF\xD8\xFF":
        return {"type": "error", "code": "invalid_image", "detail": "Invalid JPEG frame data."}

    try:
        with Image.open(io.BytesIO(frame_bytes)) as img:
            img.load()
            rgb_image = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as e:
        return {"type": "error", "code": "invalid_image", "detail": f"Could not decode JPEG frame: {e}"}

    width, height = rgb_image.size
    if width <= 0 or height <= 0 or width > LIVE_MAX_IMAGE_DIM or height > LIVE_MAX_IMAGE_DIM:
        return {
            "type": "error",
            "code": "invalid_dimensions",
            "detail": f"Unsupported frame dimensions: {width}x{height}.",
        }

    t0 = time.perf_counter()
    with model_inference_lock:
        yolo_results = model.predict(
            rgb_image,
            imgsz=LIVE_IMGSZ,
            conf=conf_threshold,
            verbose=False,
        )
    inference_ms = max(1, round((time.perf_counter() - t0) * 1000))

    detections, max_conf = extract_filtered_detections(
        yolo_results[0], width, height, conf_threshold=conf_threshold
    )
    assessment = assess_frame_detections(detections, max_conf)

    return {
        "type":               "detection_result",
        "frame_width":        width,
        "frame_height":       height,
        "inference_ms":       inference_ms,
        "pothole_count":      assessment["pothole_count"],
        "overall_priority":   assessment["overall_priority"],
        "recommended_action": assessment["recommended_action"],
        "detections":         assessment["detections"],
    }

@app.websocket("/ws/live-detect")
async def live_detect_websocket(websocket: WebSocket):
    """Stream binary JPEG frames from browser camera and return per-frame JSON detections."""
    await websocket.accept()

    model = getattr(websocket.app.state, "model", None)
    if model is None:
        await websocket.send_json({
            "type":   "error",
            "code":   "model_unavailable",
            "detail": getattr(websocket.app.state, "model_error", None) or "YOLOv8 model unavailable.",
        })
        await websocket.close(code=1011, reason="Model unavailable")
        return

    conf_param = websocket.query_params.get("conf")
    conf_threshold = _parse_conf_threshold(conf_param, LIVE_CONF_THRESHOLD)
    active_inference = False

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            frame_bytes = message.get("bytes")
            if frame_bytes is None:
                await websocket.send_json({
                    "type":   "error",
                    "code":   "invalid_frame_type",
                    "detail": "Expected binary JPEG frame data.",
                })
                continue

            if len(frame_bytes) > MAX_LIVE_FRAME_BYTES:
                await websocket.send_json({
                    "type":   "error",
                    "code":   "frame_too_large",
                    "detail": "Frame exceeds 2 MB maximum size.",
                })
                continue

            if active_inference:
                await websocket.send_json({
                    "type":   "error",
                    "code":   "inference_busy",
                    "detail": "Only one active frame inference per session is allowed.",
                })
                continue

            active_inference = True
            try:
                response_payload = await asyncio.to_thread(
                    _process_live_frame_sync,
                    model,
                    frame_bytes,
                    conf_threshold,
                )
            finally:
                active_inference = False

            await websocket.send_json(response_payload)

    except WebSocketDisconnect:
        pass
    except RuntimeError:
        pass
    except Exception as e:
        print(f"[LiveDetect WS] Unexpected error ({type(e).__name__}): {e}")
        try:
            await websocket.send_json({
                "type":   "error",
                "code":   "server_error",
                "detail": str(e),
            })
            await websocket.close(code=1011)
        except Exception:
            pass

# ─── /health ──────────────────────────────────────────────────────────
@app.get("/health")
def health_check():
    # Fix 7: Verify DB is reachable with SELECT 1
    db_status = "ok"
    try:
        with sqlite3.connect(DB_FILE) as conn:
            conn.execute("SELECT 1")
    except Exception as e:
        db_status = f"error: {e}"

    # Fix 7: Count orphan tmp_ files in uploads/
    orphan_count = 0
    try:
        if os.path.exists("uploads"):
            orphan_count = sum(
                1 for f in os.listdir("uploads") if f.startswith("tmp_")
            )
    except Exception:
        pass

    model_loaded = getattr(app.state, "model", None) is not None
    model_exists = os.path.isfile(model_path)

    return {
        "status":                "ok" if model_loaded else "degraded",
        "model":                 model_path,
        "model_path":            model_path,
        "model_exists":          model_exists,
        "model_loaded":          model_loaded,
        "model_error":           getattr(app.state, "model_error", None),
        "live_detect_available": model_loaded,
        "live_camera_supported": True,
        "live_ws_endpoint":      "/ws/live-detect",
        "live_imgsz":            LIVE_IMGSZ,
        "live_conf_threshold":   LIVE_CONF_THRESHOLD,
        "max_live_frame_bytes":  MAX_LIVE_FRAME_BYTES,
        "email_user":            EMAIL_USER,
        "email_configured":      EMAIL_PASS != "YOUR_APP_PASSWORD_HERE",
        "db_status":             db_status,           # Fix 7
        "orphan_file_count":     orphan_count,        # Fix 7
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)