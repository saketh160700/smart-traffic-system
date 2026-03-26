# Smart Traffic Management System

This project is an intelligent traffic light management system that uses Computer Vision (YOLO) and WebSockets to optimize traffic flow and prioritize emergency vehicles in real-time. 

## 🚦 Features

- **Real-Time Vehicle Detection:** Utilizes YOLO models (`yolo11n.pt`, `yolov8n.pt`) to detect and count vehicles (cars, buses, trucks, motorcycles) across multiple lanes.
- **Emergency Vehicle Prioritization:** Uses a custom trained YOLO model (`best.pt`) to instantly detect ambulances or fire engines and force the traffic signal to green for that lane.
- **Dynamic Traffic Logic:** Automatically adjusts green light durations based on real-time traffic density to minimize waiting times.
- **Real-Time Dashboard:** A responsive web dashboard using Flask and WebSockets (`flask_socketio`) to stream live, annotated video feeds at high FPS without overwhelming the CPU.
- **Secure Access:** Built-in SQLite authentication system restrict access to admins. 
- **Analytics & Logs:** Tracks historical traffic data and provides insights with a dedicated analysis page and system logs.
- **Video Simulation:** Allows uploading custom video files for up to 4 lanes to simulate traffic conditions.

## 🛠️ Technology Stack

- **Backend:** Python, Flask, Flask-SocketIO, FastAPI
- **Computer Vision:** OpenCV (`cv2`), Ultralytics YOLO (v8/v11)
- **Database:** SQLite
- **Frontend:** HTML, CSS, JavaScript, WebSockets

## 📂 Project Structure

- `app.py`: Main Flask application, routing, WebSocket streaming, and database initialization.
- `detector.py`: Handles loading YOLO models and processing video frames to detect vehicles and emergencies.
- `traffic_logic.py`: Contains the core algorithm for traffic signal transitions based on queue length and emergency status.
- `requirements.txt`: Python package dependencies.
- `templates/`: HTML templates for the UI (Login, Home, Upload, Dashboard, Analysis, Logs).
- `static/`: Static assets such as CSS and JavaScript.

## 🚀 Getting Started

### Prerequisites
Make sure you have Python 3.8+ installed.

### Installation

1. Clone or download the repository.
2. Navigate to the project directory.
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

1. Start the Flask server:
   ```bash
   python app.py
   ```
2. Open your web browser and go to `http://localhost:5000`.
3. Log in with your credentials (default admin `saketh` / `Saketh@5566`).
4. Upload video samples for the lanes and navigate to the Dashboard to see the real-time AI in action.

## ⚠️ Notes
- The application uses threading locks to ensure sequential inference for the AI models, which prevents CPU thrashing when processing 4 video streams simultaneously.
- If you encounter video streaming issues, please ensure the `uploads/` directory has write permissions and your video files are valid `.mp4`, `.avi`, `.mov`, or `.mkv`.
