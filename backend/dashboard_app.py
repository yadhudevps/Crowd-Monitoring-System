from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify, Response, \
    send_from_directory
import json
import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime
import winsound
import threading
import time
import os
import hashlib
import sqlite3
from functools import wraps
from firebase_config import firebase_config
from collections import deque
from werkzeug.utils import secure_filename
import math
import uuid
import queue

try:
    import torch
except Exception as _torch_err:
    torch = None
    print(f"⚠️ Torch not available yet ({_torch_err}); YOLO will run on CPU. Install torch for better performance.")

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this-in-production'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
DOWNLOADS_DIR = os.path.join(BASE_DIR, 'downloads')
UPLOADS_DIR = os.path.join(BASE_DIR, 'uploads')
os.makedirs(DOWNLOADS_DIR, exist_ok=True)
os.makedirs(UPLOADS_DIR, exist_ok=True)

app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

CUDA_AVAILABLE = False
DEVICE = 'cpu'
USE_HALF = False
if torch is not None:
    try:
        CUDA_AVAILABLE = torch.cuda.is_available()
        DEVICE = 0 if CUDA_AVAILABLE else 'cpu'
        USE_HALF = True if CUDA_AVAILABLE else False
        torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    except Exception as _cuda_err:
        print(f"⚠️ Torch threading/CUDA init issue: {_cuda_err}")


def init_db():
    try:
        if firebase_config.db is not None:
            print("✅ Using Firebase for user storage")
            return
    except Exception as e:
        print(f"⚠️ Firebase not available, using SQLite fallback: {e}")


        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS users
                     (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL, email TEXT UNIQUE NOT NULL, password TEXT NOT NULL, is_admin BOOLEAN DEFAULT 0, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')


        try:
            c.execute("ALTER TABLE users ADD COLUMN is_admin BOOLEAN DEFAULT 0")
        except Exception:
            pass  # Column already exists

        # Create Feedback table
        c.execute('''CREATE TABLE IF NOT EXISTS feedback
                     (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, username TEXT, subject TEXT, message TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')

        # --- NEW: Create default admin user if it doesn't exist ---
        c.execute("SELECT id FROM users WHERE username = 'admin'")
        if not c.fetchone():
            import hashlib
            # Hash the password 'admin' using the same SHA256 method as the rest of your app
            admin_password_hash = hashlib.sha256('admin'.encode()).hexdigest()

            try:
                c.execute("INSERT INTO users (username, email, password, is_admin) VALUES (?, ?, ?, ?)",
                          ('admin', 'admin@crowdvision.com', admin_password_hash, 1))
                print("✅ Default admin user created (Username: admin | Password: admin)")
            except Exception as e:
                print(f"⚠️ Could not create default admin: {e}")

        conn.commit()
        conn.close()
        print("✅ Using SQLite for user storage")

init_db()



def load_config():
    try:
        cfg_path = os.path.join(BASE_DIR, 'config.json')
        if not os.path.exists(cfg_path):
            alt = os.path.join(ROOT_DIR, 'config.json')
            cfg_path = alt if os.path.exists(alt) else cfg_path
        with open(cfg_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return {
            "camera_settings": {"camera_index": 1, "width": 1920, "height": 1080},
            "detection_settings": {"model_path": "yolov8s.pt", "grid_size": {"rows": 3, "cols": 3}},
            "zone_thresholds": {"low": 3, "medium": 6, "high": 10},
            "alert_settings": {"enable_sound": True, "log_file": "alerts_log.txt"}
        }


config = load_config()

_model_path = config["detection_settings"]["model_path"]
_try_model_paths = [os.path.join(BASE_DIR, _model_path), os.path.join(ROOT_DIR, _model_path), _model_path]
_model_path = next((p for p in _try_model_paths if os.path.exists(p)), _model_path)
model = YOLO(_model_path)
try:
    if CUDA_AVAILABLE:
        model.to('cuda')
        if hasattr(model, 'fuse'):
            model.fuse()
except Exception:
    pass

cap = None
current_zone_data = {"total": 0, "zones": []}
alerted_zones = set()
is_streaming = False
camera_active = False
alerts_log = deque(maxlen=200)
last_alert_state = {}
state_lock = threading.Lock()

_capture_lock = threading.Lock()
_read_fail_count = 0
_READ_FAIL_REINIT_THRESHOLD = 15
_last_frame_jpeg = None
_placeholder_jpeg = None

upload_sessions = {}
upload_lock = threading.Lock()

upload_analysis_active = False
upload_analysis_stop = False
upload_analysis_thread = None
upload_analysis_path = None

FRAME_SKIP = 2
FRAME_WIDTH = 480
FRAME_HEIGHT = 270

CONFIDENCE_THRESHOLD = config.get("detection_settings", {}).get("confidence_threshold", 0.35)
try:
    CONFIDENCE_THRESHOLD = float(CONFIDENCE_THRESHOLD)
except Exception:
    CONFIDENCE_THRESHOLD = 0.35
CONFIDENCE_THRESHOLD = max(0.05, min(CONFIDENCE_THRESHOLD, 0.9))

INFERENCE_IMG_SIZE = int(config.get("detection_settings", {}).get("imgsz", 512))
if INFERENCE_IMG_SIZE < 256 or INFERENCE_IMG_SIZE > 1280: INFERENCE_IMG_SIZE = 512

HIGH_ACCURACY = config.get("detection_settings", {}).get("high_accuracy", True)
SIMPLE_MODE = config.get("detection_settings", {}).get("simple_mode", True)
DEBUG_DETECTION = config.get("detection_settings", {}).get("debug_detection", True)
PURE_SIMPLE = config.get("detection_settings", {}).get("pure_simple", False)
ADAPTIVE_ENABLED = True

MIN_BOX_AREA = 300
IOU_DEDUP_THRESHOLD = 0.8
CENTER_DIST_DEDUP = 25

_zero_streak = 0
latest_boxes = []
adaptive_conf = CONFIDENCE_THRESHOLD
zero_frame_streak = 0
_model_warmed = False


def _warmup_model():
    global _model_warmed
    if _model_warmed: return
    try:
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        _ = model.predict(dummy, imgsz=INFERENCE_IMG_SIZE, classes=[0], conf=0.2, verbose=False)
        _model_warmed = True
        print("⚡ YOLO model warmed up")
    except Exception as e:
        print(f"⚠️ YOLO warmup skipped: {e}")


frame_queue = queue.Queue(maxsize=2)
result_queue = queue.Queue(maxsize=2)


def _compute_iou(a, b):
    x1 = max(a[0], b[0]);
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]);
    y2 = min(a[3], b[3])
    inter_w = max(0, x2 - x1);
    inter_h = max(0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0: return 0.0
    area_a = max(0, (a[2] - a[0])) * max(0, (a[3] - a[1]))
    area_b = max(0, (b[2] - b[0])) * max(0, (b[3] - b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def _deduplicate_boxes(boxes):
    filtered = []
    for b in boxes:
        w = max(0, b[2] - b[0]);
        h = max(0, b[3] - b[1])
        if w * h < MIN_BOX_AREA: continue
        filtered.append(b)
    filtered.sort(key=lambda x: x[4], reverse=True)
    kept = []
    for b in filtered:
        bx_cx = (b[0] + b[2]) / 2.0;
        bx_cy = (b[1] + b[3]) / 2.0
        duplicate = False
        for k in kept:
            iou = _compute_iou(b, k)
            if iou >= IOU_DEDUP_THRESHOLD:
                duplicate = True;
                break
            kc_x = (k[0] + k[2]) / 2.0;
            kc_y = (k[1] + k[3]) / 2.0
            if abs(kc_x - bx_cx) < CENTER_DIST_DEDUP and abs(kc_y - bx_cy) < CENTER_DIST_DEDUP:
                duplicate = True;
                break
        if not duplicate: kept.append(b)
    return kept


def yolo_worker():
    while camera_active:
        try:
            frame = frame_queue.get(timeout=1)
        except queue.Empty:
            continue

        original = frame
        h, w = original.shape[:2]
        scale_factor = 1.0
        proc = original
        max_dim = max(w, h)
        try:
            if max_dim > 960:
                scale_factor = 960.0 / max_dim
                new_w = int(w * scale_factor)
                new_h = int(h * scale_factor)
                proc = cv2.resize(original, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        except Exception:
            proc = original
            scale_factor = 1.0

        try:
            results = model.predict(proc, imgsz=INFERENCE_IMG_SIZE, conf=CONFIDENCE_THRESHOLD, classes=[0],
                                    device=DEVICE, half=USE_HALF, verbose=False)
        except Exception:
            results = []

        try:
            people_found = 0
            for r in results:
                people_found += int((r.boxes.cls == 0).sum().item()) if getattr(r, 'boxes', None) is not None else 0
            if people_found == 0 and CONFIDENCE_THRESHOLD > 0.28:
                try:
                    results = model.predict(proc, imgsz=INFERENCE_IMG_SIZE, conf=0.28, classes=[0], device=DEVICE,
                                            half=USE_HALF, verbose=False)
                except Exception:
                    pass
        except Exception:
            pass

        try:
            while not result_queue.empty(): result_queue.get_nowait()
        except Exception:
            pass
        result_queue.put((original, results, scale_factor))


def _ensure_placeholder_frame(width=640, height=480):
    global _placeholder_jpeg
    if _placeholder_jpeg is not None: return _placeholder_jpeg
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:] = (30, 30, 30)
    cv2.putText(img, 'No camera frame available', (20, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2,
                cv2.LINE_AA)
    ok, buf = cv2.imencode('.jpg', img)
    if ok: _placeholder_jpeg = buf.tobytes()
    return _placeholder_jpeg


def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session: return redirect(url_for('login'))
        return f(*args, **kwargs)

    return decorated_function


def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


@app.route('/')
def dashboard():
    return render_template('dashboard.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if firebase_config.db is not None:
            try:
                users_ref = firebase_config.db.collection('users')
                query = users_ref.where('username', '==', username).limit(1)
                users = query.get()
                if users:
                    user_doc = users[0]
                    user_data = user_doc.to_dict()
                    if user_data.get('password_hash') == hash_password(password):
                        session['user_id'] = user_doc.id
                        session['username'] = user_data['username']
                        session['email'] = user_data['email']
                        flash('Login successful! Welcome to CrowdVision.', 'success')

                        return redirect(url_for('index'))
                    else:
                        flash('Invalid username or password!', 'error')
                else:
                    flash('Invalid username or password!', 'error')
            except Exception as e:
                print(f"Firebase login error: {e}")
                flash('Login service temporarily unavailable. Please try again.', 'error')
        else:
            conn = sqlite3.connect('users.db')
            c = conn.cursor()
            c.execute("SELECT id, username, password, is_admin FROM users WHERE username = ?", (username,))
            user = c.fetchone()
            conn.close()
            if user and user[2] == hash_password(password):
                session['user_id'] = user[0]
                session['username'] = user[1]
                session['is_admin'] = bool(user[3])
                flash('Login successful! Welcome to CrowdVision.', 'success')

                if session['is_admin']:
                    return redirect(url_for('admin_dashboard'))
                else:
                    return redirect(url_for('index'))

            else:
                flash('Invalid username or password!', 'error')
    return render_template('login.html')


# --- ADMIN & FEEDBACK ROUTES ---

def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session: return redirect(url_for('login'))
        if not session.get('is_admin'):
            flash('Administrator access required.', 'error')
            return redirect(url_for('index'))
        return f(*args, **kwargs)

    return decorated_function


@app.route('/feedback', methods=['GET', 'POST'])
@login_required
def submit_feedback():
    if request.method == 'POST':
        subject = request.form.get('subject')
        message = request.form.get('message')

        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute("INSERT INTO feedback (user_id, username, subject, message) VALUES (?, ?, ?, ?)",
                  (session['user_id'], session['username'], subject, message))
        conn.commit()
        conn.close()

        flash('Thank you! Your feedback has been submitted successfully.', 'success')
        return redirect(url_for('submit_feedback'))

    return render_template('feedback.html')


@app.route('/admin')
@admin_required
def admin_dashboard():
    conn = sqlite3.connect('users.db')
    conn.row_factory = sqlite3.Row
    c = conn.cursor()

    # Get all users
    c.execute("SELECT id, username, email, created_at FROM users WHERE is_admin = 0 ORDER BY created_at DESC")
    users = c.fetchall()

    # Get all feedback
    c.execute("SELECT * FROM feedback ORDER BY created_at DESC")
    feedbacks = c.fetchall()
    conn.close()

    # Get recent alerts from log file
    recent_alerts = []
    try:
        with open(config["alert_settings"]["log_file"], "r") as f:
            lines = f.readlines()
            recent_alerts = lines[-20:]  # Get last 20 alerts
            recent_alerts.reverse()
    except Exception:
        recent_alerts = ["No recent alerts found or log file missing."]

    return render_template('admin.html', users=users, feedbacks=feedbacks, alerts=recent_alerts)


@app.route('/admin/delete/<int:user_id>', methods=['POST'])
@admin_required
def delete_user(user_id):
    # Prevent the admin from accidentally deleting themselves
    if user_id == session.get('user_id'):
        flash('You cannot delete your own admin account!', 'error')
        return redirect(url_for('admin_dashboard'))

    try:
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute("DELETE FROM users WHERE id = ?", (user_id,))
        conn.commit()
        conn.close()
        flash('User deleted successfully.', 'success')
    except Exception as e:
        flash(f'Error deleting user: {str(e)}', 'error')

    return redirect(url_for('admin_dashboard'))

@app.route('/admin/notify', methods=['POST'])
@admin_required
def send_notification():
    message = request.form.get('message')
    if message:
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute("INSERT INTO notifications (message) VALUES (?)", (message,))
        conn.commit()
        conn.close()
        flash('Broadcast notification sent to all users!', 'success')
    else:
        flash('Notification message cannot be empty.', 'error')
    return redirect(url_for('admin_dashboard'))

@app.route('/api/notifications')
@login_required
def get_notifications():
    try:
        conn = sqlite3.connect('users.db')
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        # Get the single most recent notification
        c.execute("SELECT id, message, created_at FROM notifications ORDER BY created_at DESC LIMIT 1")
        row = c.fetchone()
        conn.close()
        if row:
            return jsonify({"id": row['id'], "message": row['message'], "created_at": row['created_at']})
    except Exception:
        pass
    return jsonify({})


@app.route('/notifications')
@login_required
def view_notifications():
    conn = sqlite3.connect('users.db')
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    try:
        # Fetch all notifications, newest first
        c.execute("SELECT id, message, created_at FROM notifications ORDER BY created_at DESC")
        all_notifications = c.fetchall()
    except Exception as e:
        print(f"Error fetching notifications: {e}")
        all_notifications = []
    finally:
        conn.close()

    return render_template('notifications.html', notifications=all_notifications)


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        if password != confirm_password:
            flash('Passwords do not match!', 'error')
            return render_template('register.html')
        if firebase_config.db is not None:
            try:
                user_data = {'username': username, 'email': email, 'password_hash': hash_password(password),
                             'created_at': datetime.now(), 'is_active': True}
                users_ref = firebase_config.db.collection('users')
                if users_ref.where('username', '==', username).limit(1).get():
                    flash('Username already exists!', 'error')
                    return render_template('register.html')
                if users_ref.where('email', '==', email).limit(1).get():
                    flash('Email already exists!', 'error')
                    return render_template('register.html')
                firebase_config.db.collection('users').add(user_data)
                flash('Registration successful! Please login to start monitoring.', 'success')
                return redirect(url_for('login'))
            except Exception as e:
                print(f"Firebase registration error: {e}")
                flash('Registration service temporarily unavailable. Please try again.', 'error')
                return render_template('register.html')
        else:
            try:
                conn = sqlite3.connect('users.db')
                c = conn.cursor()
                c.execute("INSERT INTO users (username, email, password) VALUES (?, ?, ?)",
                          (username, email, hash_password(password)))
                conn.commit()
                conn.close()
                flash('Registration successful! Please login to start monitoring.', 'success')
                return redirect(url_for('login'))
            except sqlite3.IntegrityError:
                flash('Username or email already exists!', 'error')
    return render_template('register.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('dashboard'))


@app.route('/monitoring')
@login_required
def index(): return render_template('monitoring.html')


@app.route('/index')
@login_required
def monitoring(): return render_template('monitoring.html')


# --- SINGLE GLOBAL ANALYSIS INITIALIZATION ---
def _init_zero_zone_data():
    return {"total": 0, "zones": [{"id": "Main Area", "count": 0, "level": "Low"}]}


def make_default_zone_data():
    return {"total": 0, "zones": [{"id": "Main Area", "count": 0, "level": "Low"}]}


def initialize_camera():
    global cap, is_streaming, camera_active, _read_fail_count, _last_frame_jpeg, current_zone_data
    cam_settings = config["camera_settings"]

    tried = set()
    try_indices = [cam_settings.get("camera_index", 0), 0, 1, 2]
    opened = False
    for idx in try_indices:
        if idx in tried: continue
        tried.add(idx)
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        if SIMPLE_MODE:
            target_w = cam_settings.get("width", 1920)
            target_h = cam_settings.get("height", 1080)
        else:
            target_w = min(cam_settings.get("width", 1280), 640)
            target_h = min(cam_settings.get("height", 720), 360)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, target_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, target_h)

        warm_ok = False
        for _ in range(10):
            ret, _ = cap.read()
            if ret:
                warm_ok = True
                break
            time.sleep(0.05)
        if cap.isOpened() and warm_ok:
            print(f"✅ Camera initialized on index {idx}")
            opened = True
            break
        else:
            try:
                cap.release()
            except Exception:
                pass
            cap = None

    if not opened:
        print("❌ Error: Could not open webcam on any tried index.")
        camera_active = False
        return False

    camera_active = True
    is_streaming = True
    _read_fail_count = 0
    _last_frame_jpeg = None
    with state_lock:
        current_zone_data = _init_zero_zone_data()
    _warmup_model()
    print("✅ Camera initialized and monitoring started")
    return True


def _maybe_reinit_camera():
    global cap
    try:
        if cap is not None: cap.release()
    except Exception:
        pass
    time.sleep(0.2)
    return initialize_camera()


def stop_camera():
    global cap, is_streaming, camera_active
    is_streaming = False
    camera_active = False
    if cap is not None:
        try:
            cap.release()
        finally:
            cap = None
    print("🛑 Camera stopped and monitoring ended")


def process_frame():
    global current_zone_data, alerted_zones, last_alert_state, _read_fail_count, adaptive_conf, zero_frame_streak, latest_boxes
    if not camera_active: return None, None
    with _capture_lock:
        if cap is None or not cap.isOpened():
            _read_fail_count += 1
            if _read_fail_count >= _READ_FAIL_REINIT_THRESHOLD and camera_active:
                print("♻️ Attempting to reinitialize camera after repeated failures...")
                _read_fail_count = 0
                _maybe_reinit_camera()
            return None, None
        success, frame = cap.read()
    if not success or frame is None:
        _read_fail_count += 1
        if _read_fail_count >= _READ_FAIL_REINIT_THRESHOLD and camera_active:
            print("♻️ Attempting to reinitialize camera after repeated read failures...")
            _read_fail_count = 0
            _maybe_reinit_camera()
        return None, None
    _read_fail_count = 0

    if hasattr(process_frame, 'frame_count'):
        process_frame.frame_count += 1
    else:
        process_frame.frame_count = 0
    if process_frame.frame_count % FRAME_SKIP != 0: return frame, current_zone_data

    if HIGH_ACCURACY:
        if SIMPLE_MODE:
            try:
                results = model.predict(frame, imgsz=INFERENCE_IMG_SIZE, conf=adaptive_conf, classes=[0], device=DEVICE,
                                        half=USE_HALF, verbose=False)
            except Exception as e:
                print(f"⚠️ Inline simple inference error: {e}")
                results = []
        else:
            try:
                results = model.predict(frame, imgsz=INFERENCE_IMG_SIZE, conf=adaptive_conf, classes=[0], device=DEVICE,
                                        half=USE_HALF, verbose=False)
            except Exception as e:
                print(f"⚠️ Inline inference error: {e}")
                results = []
            try:
                no_boxes = True
                for r in results:
                    if getattr(r, 'boxes', None) is not None and len(r.boxes) > 0:
                        no_boxes = False;
                        break
                if no_boxes and adaptive_conf > 0.3:
                    low_conf = max(0.25, adaptive_conf - 0.15)
                    try:
                        alt_results = model.predict(frame, imgsz=INFERENCE_IMG_SIZE, conf=low_conf, classes=[0],
                                                    device=DEVICE, half=USE_HALF, verbose=False)
                        found = False
                        for ar in alt_results:
                            if getattr(ar, 'boxes', None) is not None and len(ar.boxes) > 0:
                                found = True;
                                break
                        if found:
                            results = alt_results
                            if adaptive_conf - low_conf > 0.05: print(
                                f"ℹ️ Adaptive fallback used ({adaptive_conf} to {low_conf})")
                    except Exception as e2:
                        print(f"⚠️ Fallback inference error: {e2}")
            except Exception:
                pass
        frame_out = frame
        scale_factor = None
    else:
        try:
            while not frame_queue.empty(): frame_queue.get_nowait()
        except Exception:
            pass
        try:
            frame_queue.put_nowait(frame)
        except queue.Full:
            pass
        try:
            queue_item = result_queue.get_nowait()
            if len(queue_item) == 3:
                frame_out, results, scale_factor = queue_item
            else:
                frame_out, results = queue_item; scale_factor = None
        except queue.Empty:
            return frame, current_zone_data

    # --- Single Global Analysis Processing ---
    total_count = 0
    if SIMPLE_MODE:
        boxes_collected = []
        for r in results:
            for box in getattr(r, 'boxes', []) or []:
                try:
                    if int(box.cls[0]) != 0: continue
                    x1f, y1f, x2f, y2f = map(float, box.xyxy[0])
                    if scale_factor and scale_factor != 1.0:
                        inv = 1.0 / scale_factor
                        x1f, y1f, x2f, y2f = x1f * inv, y1f * inv, x2f * inv, y2f * inv
                    conf_val = float(box.conf[0]) if getattr(box, 'conf', None) is not None else 0.0
                    total_count += 1
                    boxes_collected.append((int(x1f), int(y1f), int(x2f), int(y2f), conf_val))
                except Exception:
                    pass
        latest_boxes = boxes_collected
    else:
        raw_boxes = []
        for r in results:
            for box in getattr(r, 'boxes', []) or []:
                try:
                    if int(box.cls[0]) != 0: continue
                    conf = float(box.conf[0]) if getattr(box, 'conf', None) is not None else 0.0
                    x1f, y1f, x2f, y2f = map(float, box.xyxy[0])
                    if scale_factor and scale_factor != 1.0:
                        inv = 1.0 / scale_factor
                        x1f, y1f, x2f, y2f = x1f * inv, y1f * inv, x2f * inv, y2f * inv
                    raw_boxes.append((max(0, int(x1f)), max(0, int(y1f)), max(0, int(x2f)), max(0, int(y2f)), conf))
                except Exception:
                    continue
        unique_boxes = _deduplicate_boxes(raw_boxes)
        latest_boxes = unique_boxes if unique_boxes else raw_boxes
        total_count = len(latest_boxes)

    if ADAPTIVE_ENABLED:
        if total_count == 0:
            zero_frame_streak += 1
            if zero_frame_streak in (5, 10, 20):
                new_conf = max(0.15, adaptive_conf - 0.1)
                if new_conf < adaptive_conf:
                    adaptive_conf = round(new_conf, 3)
                    print(f"🔧 Adaptive: lowered confidence to {adaptive_conf} after {zero_frame_streak} zero frames")
        else:
            if zero_frame_streak >= 5 and adaptive_conf < CONFIDENCE_THRESHOLD:
                adaptive_conf = round(min(CONFIDENCE_THRESHOLD, adaptive_conf + 0.05), 3)
                print(f"🔧 Adaptive: restored confidence to {adaptive_conf} (detections present)")
            zero_frame_streak = 0

    thresholds = config["zone_thresholds"]
    if total_count <= thresholds["low"]:
        level = "Low"
    elif total_count <= thresholds["medium"]:
        level = "Medium"
    elif total_count <= thresholds["high"]:
        level = "High"
    else:
        level = "Critical"

    zone_id = "Main Area"
    frame_data = {"total": int(total_count), "zones": [{"id": zone_id, "count": int(total_count), "level": level}]}

    if level == "Critical":
        if zone_id not in alerted_zones or (last_alert_state.get(zone_id, {}).get("count") != total_count):
            print(f"🚨 ALERT: {zone_id} is in CRITICAL state with {total_count} people!")
            alerted_zones.add(zone_id)
            alert_settings = config["alert_settings"]
            if alert_settings.get("enable_sound", False):
                try:
                    winsound.Beep(alert_settings.get("beep_frequency", 1000), alert_settings.get("beep_duration", 500))
                except:
                    pass
            ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            alert_message = f"[{ts}] ALERT: {zone_id} is in CRITICAL state with {total_count} people"
            try:
                with open(alert_settings["log_file"], "a") as log_file:
                    log_file.write(alert_message + "\n")
            except Exception:
                pass
            with state_lock:
                alerts_log.append({"timestamp": ts, "zone": zone_id, "level": "CRITICAL", "count": total_count,
                                   "message": alert_message})
            last_alert_state[zone_id] = {"level": "Critical", "count": total_count}
    else:
        if zone_id in alerted_zones: alerted_zones.remove(zone_id)
        last_alert_state[zone_id] = {"level": level, "count": total_count}

    with state_lock:
        current_zone_data = frame_data
    try:
        with open(os.path.join(BASE_DIR, "zone_data.json"), "w") as f:
            json.dump(frame_data, f)
    except Exception:
        pass
    return frame_out, frame_data


def _draw_grid_overlay(frame, frame_data):
    try:
        total = int((frame_data or {}).get("total", 0))
        level = "Low"
        if frame_data and frame_data.get("zones"): level = frame_data["zones"][0].get("level", "Low")

        color = (0, 255, 0) if level == "Low" else (0, 255, 255) if level == "Medium" else (0, 165,
                                                                                            255) if level == "High" else (
            0, 0, 255)

        cv2.putText(frame, f"Total People: {total} ({level})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        if ADAPTIVE_ENABLED:
            try:
                cv2.putText(frame, f"conf={adaptive_conf:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0),
                            2)
            except Exception:
                pass

        for (x1, y1, x2, y2, conf) in latest_boxes:
            box_color = (255, 0, 255) if SIMPLE_MODE else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            if DEBUG_DETECTION:
                try:
                    cv2.putText(frame, f"{conf:.2f}", (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_color,
                                1)
                except Exception:
                    pass
    except Exception:
        pass


def generate_frames():
    global is_streaming, _last_frame_jpeg
    if PURE_SIMPLE:
        frame_idx = 0
        while is_streaming:
            with _capture_lock:
                if cap is None or not cap.isOpened():
                    if not initialize_camera():
                        time.sleep(0.5);
                        continue
                ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.02);
                continue
            frame_idx += 1
            try:
                results = model(frame)
            except Exception as e:
                print(f"❌ PURE_SIMPLE inference error: {e}");
                results = []
            people = 0
            boxes_local = []
            for r in results:
                for box in getattr(r, 'boxes', []) or []:
                    try:
                        if int(box.cls[0]) != 0: continue
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0]) if getattr(box, 'conf', None) is not None else 0.0
                        people += 1
                        boxes_local.append((x1, y1, x2, y2, conf))
                    except Exception:
                        pass
            for (x1, y1, x2, y2, conf) in boxes_local:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, f"{conf:.2f}", (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.putText(frame, f"People: {people}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            try:
                ok_j, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                if ok_j:
                    _last_frame_jpeg = buffer.tobytes()
                else:
                    frame_bytes = _last_frame_jpeg or _ensure_placeholder_frame()
            except Exception:
                frame_bytes = _last_frame_jpeg or _ensure_placeholder_frame()
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + (
                        _last_frame_jpeg or _ensure_placeholder_frame()) + b'\r\n')
            time.sleep(0.02)
        return

    if not hasattr(generate_frames, 'worker_started') or not generate_frames.worker_started:
        t = threading.Thread(target=yolo_worker, daemon=True)
        t.start()
        generate_frames.worker_started = True
    try:
        while is_streaming:
            try:
                frame, _ = process_frame()
            except Exception as e:
                print(f"⚠️ process_frame error: {e}"); frame = None
            if frame is not None:
                with state_lock: snapshot = dict(current_zone_data) if isinstance(current_zone_data, dict) else {
                    "total": 0, "zones": []}
                _draw_grid_overlay(frame, snapshot)
            frame_bytes = None
            if frame is not None:
                try:
                    ok, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                    if ok: frame_bytes = buffer.tobytes(); _last_frame_jpeg = frame_bytes
                except Exception as e:
                    print(f"⚠️ encode error: {e}")
            if frame_bytes is None: frame_bytes = _last_frame_jpeg or _ensure_placeholder_frame()
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.02)
    finally:
        pass


@app.route('/video_feed')
@login_required
def video_feed():
    global is_streaming
    if not is_streaming: is_streaming = True
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/diagnostic_feed')
def diagnostic_feed():
    global is_streaming
    if not PURE_SIMPLE: return jsonify({"error": "Enable pure_simple in config to use diagnostic feed"}), 400
    if not is_streaming: initialize_camera()
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/zones')
def get_zones():
    with state_lock: return jsonify(current_zone_data)


@app.route('/api/start')
@login_required
def start_camera_api():
    if camera_active: return jsonify({"status": "already_active", "message": "Camera is already active and monitoring"})
    if initialize_camera():
        return jsonify({"status": "started", "message": "Camera started and monitoring began successfully"})
    else:
        return jsonify({"status": "error", "message": "Failed to initialize camera"}), 500


@app.route('/api/stop')
@login_required
def stop_camera_api():
    if not camera_active: return jsonify({"status": "already_stopped", "message": "Camera is already stopped"})
    stop_camera()
    return jsonify({"status": "stopped", "message": "Camera stopped and monitoring ended"})


@app.route('/api/alerts')
@login_required
def get_alerts():
    try:
        limit = int(request.args.get('limit', 3))
    except Exception:
        limit = 3
    limit = max(1, min(limit, 50))
    with state_lock:
        recent = list(alerts_log)[-limit:][::-1]
    return jsonify({"alerts": recent})


@app.route('/api/status')
@login_required
def get_status():
    return jsonify({"camera_active": camera_active, "is_streaming": is_streaming,
                    "camera_initialized": cap is not None and cap.isOpened(), "total_zones": 1,
                    "alerted_zones": list(alerted_zones)})


# --- NEW THRESHOLDS API ---
@app.route('/api/thresholds', methods=['GET', 'POST'])
@login_required
def handle_thresholds():
    global config
    if request.method == 'POST':
        data = request.json
        try:
            if 'low' in data: config["zone_thresholds"]["low"] = int(data['low'])
            if 'medium' in data: config["zone_thresholds"]["medium"] = int(data['medium'])
            if 'high' in data: config["zone_thresholds"]["high"] = int(data['high'])
            with open(os.path.join(BASE_DIR, 'config.json'), 'w') as f:
                json.dump(config, f, indent=4)
            return jsonify(
                {"status": "success", "message": "Thresholds updated!", "thresholds": config["zone_thresholds"]})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 400
    return jsonify(config["zone_thresholds"])


ALLOWED_VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.m4v'}


def allowed_video(filename: str) -> bool: return os.path.splitext(filename)[1].lower() in ALLOWED_VIDEO_EXTS


@app.route('/downloads/<path:filename>')
@login_required
def downloads(filename): return send_from_directory(DOWNLOADS_DIR, filename, as_attachment=False)


@app.route('/upload', methods=['GET', 'POST'])
def video_upload():
    if request.method == 'GET':
        token = request.args.get('session')
        if token:
            with upload_lock:
                sess = upload_sessions.get(token)
            if not sess:
                flash('Upload session not found or finished.', 'error')
                return render_template('upload.html')
            return render_template('upload.html', session_token=token, feed_url=url_for('uploaded_feed', token=token))
        return render_template('upload.html')

    file = request.files.get('video')
    if not file or file.filename == '':
        flash('Please choose a video file to upload.', 'error');
        return redirect(url_for('video_upload'))
    if not allowed_video(file.filename):
        flash('Unsupported file type. Please upload a video.', 'error');
        return redirect(url_for('video_upload'))

    safe_name = secure_filename(file.filename)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    upload_path = os.path.join(UPLOADS_DIR, f"{timestamp}_{safe_name}")
    file.save(upload_path)

    token = uuid.uuid4().hex
    with upload_lock:
        upload_sessions[token] = {
            'path': upload_path,
            'metrics': {'fps': 0.0, 'frame_width': 0, 'frame_height': 0, 'total_frames': 0, 'latest_people': 0,
                        'avg_people': 0.0, 'max_people': 0, 'started_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        'done': False, 'error': None},
            'active': True, 'zone_data': make_default_zone_data()
        }
    return redirect(url_for('video_upload', session=token))


def _generate_uploaded_frames(token: str):
    with upload_lock:
        sess = upload_sessions.get(token)
    if not sess: return
    video_path = sess['path']
    cap_u = cv2.VideoCapture(video_path)
    if not cap_u.isOpened():
        with upload_lock: sess['metrics']['error'] = 'Failed to open the uploaded video.'; sess['active'] = False
        return

    fps = cap_u.get(cv2.CAP_PROP_FPS) or 25.0
    fps = fps if fps and fps > 0 else 25.0
    delay = 1.0 / float(fps)
    frame_w = int(cap_u.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    frame_h = int(cap_u.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    people_counts = []
    total_frames = 0

    with upload_lock:
        sess['metrics']['fps'] = fps;
        sess['metrics']['frame_width'] = frame_w;
        sess['metrics']['frame_height'] = frame_h

    try:
        while True:
            ok, frame = cap_u.read()
            if not ok or frame is None:
                with upload_lock: sess['metrics']['done'] = True; sess['active'] = False
                break

            try:
                results = model.predict(frame, conf=CONFIDENCE_THRESHOLD, classes=[0], device=DEVICE, half=USE_HALF,
                                        verbose=False)
            except Exception as e:
                results = []; sess['metrics']['error'] = f'inference error: {e}'

            raw_boxes = []
            for r in results:
                for box in getattr(r, 'boxes', []) or []:
                    try:
                        if int(box.cls[0]) != 0: continue
                        conf = float(box.conf[0]) if getattr(box, 'conf', None) is not None else 0.0
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        raw_boxes.append((x1, y1, x2, y2, conf))
                    except Exception:
                        pass
            unique_boxes = _deduplicate_boxes(raw_boxes)
            count_people = len(unique_boxes)

            for (x1, y1, x2, y2, conf) in unique_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            thresholds = config["zone_thresholds"]
            if count_people <= thresholds['low']:
                level = 'Low'
            elif count_people <= thresholds['medium']:
                level = 'Medium'
            elif count_people <= thresholds['high']:
                level = 'High'
            else:
                level = 'Critical'

            upload_zone_data = {"total": int(count_people),
                                "zones": [{"id": "Main Area", "count": int(count_people), "level": level}]}

            with upload_lock:
                if token in upload_sessions: upload_sessions[token]['zone_data'] = upload_zone_data

            cv2.putText(frame, f"People: {count_people} ({level})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (255, 255, 255), 2)
            people_counts.append(int(count_people))
            total_frames += 1

            avg_people = (sum(people_counts) / total_frames) if total_frames else 0
            max_people = max(people_counts) if people_counts else 0

            with upload_lock:
                if token in upload_sessions:
                    upload_sessions[token]['metrics'].update(
                        {'total_frames': total_frames, 'latest_people': int(count_people),
                         'avg_people': round(avg_people, 2), 'max_people': int(max_people)})

            ok_j, buffer = cv2.imencode('.jpg', frame)
            if ok_j: yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(delay)
    finally:
        try:
            cap_u.release()
        except Exception:
            pass


@app.route('/uploaded_feed/<token>')
def uploaded_feed(token: str): return Response(_generate_uploaded_frames(token),
                                               mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/upload_metrics/<token>')
@login_required
def upload_metrics(token: str):
    with upload_lock:
        sess = upload_sessions.get(token)
        data = sess['metrics'] if sess else {'error': 'not_found'}
    return jsonify(data)


@app.route('/video-upload')
def upload_alias(): return redirect(url_for('video_upload'))


@app.route('/api/upload-video', methods=['POST'])
def api_upload_video():
    file = request.files.get('video')
    if not file or file.filename == '': return jsonify({'status': 'error', 'message': 'No file provided'}), 400
    if not allowed_video(file.filename): return jsonify({'status': 'error', 'message': 'Unsupported file type'}), 400
    safe_name = secure_filename(file.filename)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    upload_path = os.path.join(UPLOADS_DIR, f"{timestamp}_{safe_name}")
    try:
        file.save(upload_path)
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Failed to save file: {e}'}), 500

    token = uuid.uuid4().hex
    with upload_lock:
        upload_sessions[token] = {
            'path': upload_path,
            'metrics': {'fps': 0.0, 'frame_width': 0, 'frame_height': 0, 'total_frames': 0, 'latest_people': 0,
                        'avg_people': 0.0, 'max_people': 0, 'started_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        'done': False, 'error': None},
            'active': True, 'zone_data': make_default_zone_data()
        }
    return jsonify({'status': 'success', 'filepath': upload_path, 'filename': safe_name, 'session_token': token})


def _analyze_video_background(video_path: str, token: str):
    global upload_analysis_active, upload_analysis_stop
    cap_u = None
    try:
        cap_u = cv2.VideoCapture(video_path)
        if not cap_u.isOpened():
            upload_analysis_active = False;
            return
        fps = cap_u.get(cv2.CAP_PROP_FPS) or 25.0
        fps = fps if fps and fps > 0 else 25.0
        frame_skip = int(fps // 25) - 1 if fps > 25 else 0
        frame_skip = max(0, frame_skip)

        total_frames = 0
        while not upload_analysis_stop:
            ok, frame = cap_u.read()
            if not ok or frame is None: break

            if frame_skip > 0:
                for _ in range(frame_skip): cap_u.read()

            try:
                results = model.predict(frame, conf=CONFIDENCE_THRESHOLD, classes=[0], device=DEVICE, half=USE_HALF,
                                        verbose=False)
            except Exception:
                results = []

            total_count = 0
            raw_boxes = []
            for r in results:
                for box in getattr(r, 'boxes', []) or []:
                    try:
                        if int(box.cls[0]) != 0: continue
                        conf = float(box.conf[0]) if getattr(box, 'conf', None) is not None else 0.0
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        raw_boxes.append((x1, y1, x2, y2, conf))
                    except Exception:
                        pass
            unique_boxes = _deduplicate_boxes(raw_boxes)
            total_count = len(unique_boxes)

            thresholds = config["zone_thresholds"]
            if total_count <= thresholds["low"]:
                level = "Low"
            elif total_count <= thresholds["medium"]:
                level = "Medium"
            elif total_count <= thresholds["high"]:
                level = "High"
            else:
                level = "Critical"

            zone_id = "Main Area"
            frame_data = {"total": int(total_count), "zones": [{"id": zone_id, "count": total_count, "level": level}]}

            if level == "Critical":
                with state_lock:
                    if zone_id not in alerted_zones or (last_alert_state.get(zone_id, {}).get("count") != total_count):
                        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        msg = f"[{ts}] ALERT: {zone_id} is in CRITICAL state with {total_count} people"
                        alerts_log.append({"timestamp": ts, "zone": zone_id, "level": "CRITICAL", "count": total_count,
                                           "message": msg})
                        alerted_zones.add(zone_id)
                        last_alert_state[zone_id] = {"level": "Critical", "count": total_count}
            else:
                with state_lock:
                    if zone_id in alerted_zones: alerted_zones.remove(zone_id)
                    last_alert_state[zone_id] = {"level": level, "count": total_count}

            with upload_lock:
                if token in upload_sessions: upload_sessions[token]['zone_data'] = frame_data

            time.sleep(0.001)
            total_frames += 1
    finally:
        if cap_u is not None:
            try:
                cap_u.release()
            except Exception:
                pass
        upload_analysis_active = False;
        upload_analysis_stop = False


@app.route('/api/process-video', methods=['POST'])
def api_process_video():
    global upload_analysis_active, upload_analysis_stop, upload_analysis_thread, upload_analysis_path
    try:
        data = request.get_json(force=True)
    except Exception:
        data = {}
    video_path = (data or {}).get('video_path');
    token = (data or {}).get('session_token')
    if not video_path or not os.path.exists(video_path): return jsonify(
        {'status': 'error', 'message': 'Invalid video path'}), 400
    if not os.path.abspath(video_path).startswith(os.path.abspath(UPLOADS_DIR)): return jsonify(
        {'status': 'error', 'message': 'Path not allowed'}), 400

    resolved = False
    if token and token in upload_sessions: resolved = True
    if not resolved and video_path:
        with upload_lock:
            for tk, sess in upload_sessions.items():
                if sess.get('path') == video_path: token = tk; resolved = True; break
    if not resolved:
        with upload_lock:
            if len(upload_sessions) == 1: token = next(iter(upload_sessions.keys())); resolved = True
    if not resolved and video_path:
        base = os.path.basename(video_path)
        with upload_lock:
            for tk, sess in upload_sessions.items():
                if os.path.basename(sess.get('path', '')) == base: token = tk; resolved = True; break
    if not resolved:
        if video_path and os.path.exists(video_path):
            token = uuid.uuid4().hex
            with upload_lock:
                upload_sessions[token] = {
                    'path': video_path,
                    'metrics': {'fps': 0.0, 'frame_width': 0, 'frame_height': 0, 'total_frames': 0, 'latest_people': 0,
                                'avg_people': 0.0, 'max_people': 0,
                                'started_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'done': False,
                                'error': None},
                    'active': True, 'zone_data': make_default_zone_data()
                }
            resolved = True
        else:
            return jsonify({'status': 'error', 'message': 'Invalid or missing session token'}), 400

    if upload_analysis_active and upload_analysis_thread and upload_analysis_thread.is_alive():
        upload_analysis_stop = True
        try:
            upload_analysis_thread.join(timeout=2.0)
        except Exception:
            pass
        upload_analysis_active = False

    upload_analysis_stop = False;
    upload_analysis_path = video_path;
    upload_analysis_active = True
    upload_analysis_thread = threading.Thread(target=_analyze_video_background, args=(video_path, token), daemon=True)
    upload_analysis_thread.start()
    return jsonify({'status': 'success', 'session_token': token})


@app.route('/api/debug/upload-sessions')
def debug_upload_sessions():
    summary = {}
    with upload_lock:
        for tk, sess in upload_sessions.items():
            summary[tk] = {'path': sess.get('path'), 'has_zone_data': 'zone_data' in sess, 'active': sess.get('active'),
                           'frames': sess.get('metrics', {}).get('total_frames')}
    return jsonify(summary)


@app.route('/api/upload_zones/<token>')
def api_upload_zones(token: str):
    with upload_lock:
        sess = upload_sessions.get(token)
        if not sess: return jsonify({'total': 0, 'zones': []})
        data = sess.get('zone_data') or make_default_zone_data()
    return jsonify(data)


if __name__ == '__main__':
    init_db()
    srv = config.get('server_settings', {})
    host = srv.get('host', '0.0.0.0')
    port = int(srv.get('port', 5000))
    debug = bool(srv.get('debug', False))
    app.run(host=host, port=port, debug=debug, threaded=True, use_reloader=False)