import os
import cv2
import traceback
import sqlite3
import hashlib
import base64
import threading
import time
from flask import Flask, render_template, request, redirect, url_for, Response, jsonify, session, flash
from flask_socketio import SocketIO
from detector import TrafficDetector
from traffic_logic import TrafficLogic

# --- Configuration ---
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}
DATABASE = 'users.db'

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['SECRET_KEY'] = 'your_super_secret_key_for_sessions' # Change this in a real application

# Global WebSocket Context
socketio = SocketIO(app, async_mode='threading', cors_allowed_origins="*")
active_streams = {1: False, 2: False, 3: False, 4: False} # Change this in a real application

# --- Database Setup ---
def setup_database():
    """Creates the database and user table if they don't exist."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    # Create table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password TEXT NOT NULL
        )
    ''')
    
    # Create stats table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS traffic_stats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            lane_id INTEGER,
            car_count INTEGER,
            bus_count INTEGER,
            truck_count INTEGER,
            motorcycle_count INTEGER,
            ambulance_count INTEGER,
            green_duration INTEGER
        )
    ''')
    
    # Check if the admin user already exists
    cursor.execute("SELECT * FROM users WHERE username = ?", ('saketh',))
    if cursor.fetchone() is None:
        # Hash the password before storing
        password = 'Saketh@5566'
        hashed_password = hashlib.sha256(password.encode()).hexdigest()
        cursor.execute("INSERT INTO users (username, password) VALUES (?, ?)", ('saketh', hashed_password))
        print("Admin user created.")

    conn.commit()
    conn.close()

# --- Global Variables & Initializations ---
video_paths = { 1: None, 2: None, 3: None, 4: None }
video_caps = { 1: None, 2: None, 3: None, 4: None }

try:
    # Safely load both the vehicle model and the custom emergency model on a single thread.
    detector = TrafficDetector(vehicle_model_path='yolo11n.pt', emergency_model_path='best.pt')
    print('Global dual-detector loaded successfully.')
except Exception as e:
    print(f"Error loading YOLO models: {e}")
    detector = None

# A global lock to prevent YOLO threads from fighting for CPU cores
# This enforces sequential inference, stopping "CPU thrashing" when all 4 lanes request a prediction at once.
inference_lock = threading.Lock()

traffic_manager = TrafficLogic()

# --- Helper Functions (No Change) ---
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def draw_ui_elements(frame, lane_id, density, ambulance, status):
    # This function remains unchanged from the previous version
    cv2.rectangle(frame, (10, 10), (70, 170), (50, 50, 50), -1) 
    cv2.rectangle(frame, (10, 10), (70, 170), (255, 255, 255), 1)
    red_color = (0,0,255) if status=='red' else (40,40,40)
    orange_color = (0,165,255) if status=='orange' else (40,40,40)
    green_color = (0,255,0) if status=='green' else (40,40,40)
    cv2.circle(frame, (40, 40), 20, red_color, -1) 
    cv2.circle(frame, (40, 90), 20, orange_color, -1)
    cv2.circle(frame, (40, 140), 20, green_color, -1) 
    cv2.putText(frame, f"Lane: {lane_id}", (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Density: {density}", (10, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if ambulance:
        cv2.putText(frame, "AMBULANCE!", (10, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    return frame

# --- Video Streaming Generator (Modified to use new detector logic) ---
# --- Video WebSocket Broadcaster ---
def emit_lane_frames(lane_id):
    global video_caps, video_paths, active_streams, detector
    video_path = video_paths.get(lane_id)
    if not video_path or not os.path.exists(video_path):
        active_streams[lane_id] = False
        return

    cap = cv2.VideoCapture(video_path)
    video_caps[lane_id] = cap

    frame_skip_rate = 5 # Increased from 3 to 5 to massively reduce CPU load and thread contention
    frame_count = 0
    current_bboxes = []
    current_labels = []
    current_confs = []
    current_density = 0
    current_emergency_detected = False
    current_detailed_counts = {}

    try:
        while True:
            if not active_streams[lane_id]:
                break

            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
                
            frame_count += 1
            
            # 1. Run inference every 5th frame
            if frame_count % frame_skip_rate == 1:
                if detector:
                    try:
                        # --- FPS OPTIMIZATION: Sequential Inference ---
                        # Force lanes to take turns using the AI model so the CPU doesn't choke
                        with inference_lock:
                            # Pass lane_id to keep track of individual lane's objects
                            current_bboxes, current_labels, current_confs, current_emergency_detected, current_detailed_counts = detector.process_frame(frame, lane_id)
                        
                        current_density = sum(current_detailed_counts.values())
                    except Exception as e:
                        print(f"Detector error: {e}")
                        with open("error_log.txt", "a") as f:
                            f.write(f"Detector error: {e}\n{traceback.format_exc()}\n")
                        current_bboxes, current_labels, current_confs = [], [], []
                        current_density = 0
                        current_emergency_detected = False
                        current_detailed_counts = {}
                else:
                    current_bboxes, current_labels, current_confs, current_density, current_emergency_detected, current_detailed_counts = [], [], [], 0, False, {}
                
                traffic_manager.update_lane_data(lane_id, current_density, current_emergency_detected, current_detailed_counts)
            
            # 2. Draw boxes on the CURRENT LIVE frame 
            # Resize frame to 640x360 for drawing to match YOLO's internal coordinate output scaling
            if frame.shape[1] > 640:
                display_frame = cv2.resize(frame, (640, 360))
            else:
                display_frame = frame.copy()
                
            if detector and current_bboxes:
                display_frame = detector.plot_box(display_frame, current_bboxes, current_labels, current_confs)
            
            current_state = traffic_manager.get_system_state()
            lane_status = current_state[lane_id]['status']
            
            final_frame = draw_ui_elements(display_frame, lane_id, current_density, current_emergency_detected, lane_status)
            
            # Compress to JPG and emit as base64 string
            (flag, encodedImage) = cv2.imencode(".jpg", final_frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
            if flag:
                b64_str = base64.b64encode(encodedImage).decode('utf-8')
                socketio.emit(f'video_frame_{lane_id}', {'image': b64_str}, namespace='/')
            
            time.sleep(0.01) # Max ~100 FPS loop rate, saves CPU

    except Exception as e:
        traceback.print_exc()
    finally:
        if cap is not None:
            cap.release()
            video_caps[lane_id] = None
        active_streams[lane_id] = False
        print(f"WebSocket stream stopped for lane {lane_id}.")

# --- MODIFIED & NEW FLASK ROUTES ---

@app.route('/', methods=['GET', 'POST'])
def login():
    """Handles user login."""
    if 'logged_in' in session:
        return redirect(url_for('home')) # Redirect if already logged in

    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        # Hash the input password to compare with the stored hash
        hashed_password = hashlib.sha256(password.encode()).hexdigest()

        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE username = ? AND password = ?", (username, hashed_password))
        user = cursor.fetchone()
        conn.close()

        if user:
            session['logged_in'] = True
            session['username'] = username
            flash('Login successful!', 'success')
            return redirect(url_for('home'))
        else:
            flash('Invalid credentials. Please try again.', 'danger')

    return render_template('login.html')

@app.route('/home')
def home():
    """Serves the main project home page (post-login)."""
    if 'logged_in' not in session:
        return redirect(url_for('login'))
    return render_template('project_home.html')

@app.route('/logout')
def logout():
    """Logs the user out."""
    session.pop('logged_in', None)
    session.pop('username', None)
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

@app.route('/upload', methods=['GET', 'POST'])
def upload_page():
    """Handles video uploads."""
    if 'logged_in' not in session:
        return redirect(url_for('login'))
        
    global video_paths, video_caps
    if request.method == 'POST':
        global active_streams
        video_caps = {1: None, 2: None, 3: None, 4: None}
        active_streams = {1: False, 2: False, 3: False, 4: False} # Stop existing
        for i in range(1, 5):
            file_key = f'video{i}'
            if file_key not in request.files: continue
            file = request.files[file_key]
            if file.filename == '' or not allowed_file(file.filename): continue
            filename = f'lane_{i}.' + file.filename.rsplit('.', 1)[1].lower()
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(save_path)
            video_paths[i] = save_path
        return redirect(url_for('dashboard'))
    return render_template('upload.html')

@app.route('/dashboard')
def dashboard():
    """Serves the main traffic dashboard."""
    if 'logged_in' not in session:
        return redirect(url_for('login'))
    if not all(video_paths.values()):
        return redirect(url_for('upload_page'))
        
    global active_streams
    for i in range(1, 5):
        if not active_streams[i]:
            active_streams[i] = True
            threading.Thread(target=emit_lane_frames, args=(i,), daemon=True).start()
    return render_template('dashboard.html')

@app.route('/analysis')
def analysis_page():
    """Serves the analysis page."""
    if 'logged_in' not in session:
        return redirect(url_for('login'))
    return render_template('analysis.html')

@app.route('/logs')
def logs_page():
    """Serves the raw database logs."""
    if 'logged_in' not in session:
        return redirect(url_for('login'))
    
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM traffic_stats ORDER BY timestamp DESC LIMIT 200')
    records = cursor.fetchall()
    conn.close()
    
    return render_template('logs.html', records=records)

# --- API Routes (Protected) ---
@app.route('/video_feed/<int:lane_id>')
def video_feed(lane_id):
    if 'logged_in' not in session:
        return "Unauthorized", 401
    if lane_id not in [1, 2, 3, 4]:
        return "Invalid Lane ID", 404
    return Response(generate_frames(lane_id), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status_api')
def status_api():
    if 'logged_in' not in session:
        return jsonify({"error": "Unauthorized"}), 401
    return jsonify(traffic_manager.get_system_state())

@app.route('/api/analysis_data')
def analysis_data():
    if 'logged_in' not in session:
        return jsonify({"error": "Unauthorized"}), 401
    return jsonify(traffic_manager.get_analysis_data())

# --- Run Application ---
if __name__ == '__main__':
    setup_database() # This will create the DB and user on first run
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)
    socketio.run(app, debug=True, host='0.0.0.0', allow_unsafe_werkzeug=True)