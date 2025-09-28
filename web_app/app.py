import os
import cv2
import glob
import numpy as np
import sys
import threading
import queue
import time
import json
import logging
import warnings
from flask import Flask, render_template, Response, jsonify, request
from flask_socketio import SocketIO, emit
import base64

try:
    import psutil
except ImportError:
    import subprocess
    print("Installing psutil for system monitoring...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "psutil"])
    import psutil

# Download and install Ultralytics if not present
try:
    from ultralytics import YOLO
except ImportError:
    import subprocess
    print("Installing ultralytics package...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics"])
    from ultralytics import YOLO

# Disable YOLO verbose logging (must be done early)
# Suppress ultralytics logging completely
logging.getLogger('ultralytics').setLevel(logging.ERROR)
logging.getLogger('ultralytics.engine.results').setLevel(logging.ERROR)
logging.getLogger('ultralytics.engine.predictor').setLevel(logging.ERROR)
logging.getLogger('ultralytics.nn.modules').setLevel(logging.ERROR)

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning)
os.environ['YOLO_VERBOSE'] = 'False'

# Set ultralytics settings to reduce verbosity
try:
    from ultralytics.utils import SETTINGS
    if 'verbose' in SETTINGS:
        SETTINGS['verbose'] = False
except:
    pass

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
socketio = SocketIO(app, cors_allowed_origins="*")

# Global variables
model = None
camera = None
detection_thread = None
is_running = False
min_confidence = 0.75
current_detections = []
mouse_x, mouse_y = 0, 0
hovered_box_index = -1

def list_available_models():
    """List all .pt model files in the models directory"""
    # Ensure models directory exists
    os.makedirs("../models", exist_ok=True)
    
    model_files = []
    try:
        all_files = os.listdir("../models")
        for file in all_files:
            if file.endswith('.pt'):
                file_path = f"../models/{file}"
                file_size = os.path.getsize(file_path)
                if file_size > 1024*1024:  # If larger than 1MB, show in MB
                    size_str = f"{file_size/(1024*1024):.1f}MB"
                else:
                    size_str = f"{file_size/1024:.1f}KB"
                model_files.append((file, size_str))
    except OSError:
        pass  # Directory doesn't exist yet
    
    return model_files

def select_and_load_model():
    """Select and load YOLO model from available models"""
    model_files = list_available_models()
    
    if not model_files:
        print("No models found. Downloading YOLOv8n...")
        model = YOLO('yolov8n.pt')
        return model, 'yolov8n'
    
    # Use the first available model
    selected_file = model_files[0][0]
    model_path = f"../models/{selected_file}"
    print(f"Loading {selected_file}...")
    model = YOLO(model_path)
    print(f"✓ {selected_file} loaded successfully!")
    return model, selected_file.replace('.pt', '')

class ThreadedInference:
    """Multithreaded inference handler for GPU optimization"""
    def __init__(self, model, device, max_queue_size=3):
        self.model = model
        self.device = device
        self.input_queue = queue.Queue(maxsize=max_queue_size)
        self.output_queue = queue.Queue(maxsize=max_queue_size)
        self.running = False
        self.thread = None
        
    def start(self):
        """Start the inference thread"""
        self.running = True
        self.thread = threading.Thread(target=self._inference_worker, daemon=True)
        self.thread.start()
        print("GPU inference thread started")
        
    def stop(self):
        """Stop the inference thread"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)
        print("GPU inference thread stopped")
        
    def _inference_worker(self):
        """Worker thread for GPU inference"""
        while self.running:
            try:
                frame = self.input_queue.get(timeout=0.1)
                if frame is None:
                    continue
                    
                # Run inference on GPU
                results = self.model(frame, device=self.device, verbose=False)
                
                # Put results in output queue
                try:
                    self.output_queue.put(results, timeout=0.1)
                except queue.Full:
                    pass  # Skip if output queue is full
                    
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Inference error: {e}")
                
    def predict(self, frame):
        """Add frame to inference queue"""
        try:
            self.input_queue.put(frame, block=False)
        except queue.Full:
            pass  # Skip if queue is full
            
    def get_results(self):
        """Get inference results if available"""
        try:
            return self.output_queue.get(block=False)
        except queue.Empty:
            return None

def get_text_box(box, label):
    """Calculate text box coordinates"""
    x1, y1, x2, y2 = map(int, box)
    text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
    text_x1 = x1
    text_y1 = y1 - text_size[1] - 10
    text_x2 = x1 + text_size[0]
    text_y2 = y1
    return (text_x1, text_y1, text_x2, text_y2)

def point_in_box(px, py, box):
    """Check if point is inside bounding box"""
    x1, y1, x2, y2 = box
    return x1 <= px <= x2 and y1 <= py <= y2

def point_in_text_area(px, py, text_box):
    """Check if point is inside text area"""
    x1, y1, x2, y2 = text_box
    return x1 <= px <= x2 and y1 <= py <= y2

def draw_custom_results(frame, results, display_mode=0):
    """Custom drawing function with hover effects"""
    global mouse_x, mouse_y, hovered_box_index, min_confidence
    
    if display_mode == 2:  # No display mode
        return frame.copy()
    
    annotated_frame = frame.copy()
    boxes = results.boxes
    
    if boxes is None or len(boxes) == 0:
        return annotated_frame
    
    # Get detection data
    xyxy = boxes.xyxy.cpu().numpy()  # Bounding boxes
    conf = boxes.conf.cpu().numpy()  # Confidence scores
    cls = boxes.cls.cpu().numpy()    # Class indices
    names = results.names            # Class names
    
    # Create labels for all boxes
    labels = []
    text_boxes = []
    for i, (box, confidence, class_id) in enumerate(zip(xyxy, conf, cls)):
        class_name = names[int(class_id)]
        label = f"{class_name}: {confidence:.2f}"
        labels.append(label)
        text_box = get_text_box(box, label)
        text_boxes.append(text_box)
    
    # Draw all boxes with appropriate transparency
    for i, (box, confidence, class_id) in enumerate(zip(xyxy, conf, cls)):
        # Skip detection if confidence is below threshold
        if confidence <= min_confidence:
            continue
            
        x1, y1, x2, y2 = map(int, box)
        label = labels[i]
        text_box = text_boxes[i]
        
        # Choose color
        color = (0, 255, 0)  # Green
        
        # Create overlay for transparency effect
        overlay = annotated_frame.copy()
        
        # Draw rectangle
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        
        # Draw label background
        text_x1, text_y1, text_x2, text_y2 = text_box
        cv2.rectangle(overlay, (text_x1, text_y1), (text_x2, text_y2), color, -1)
        
        # Draw label text
        cv2.putText(overlay, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Apply transparency
        cv2.addWeighted(overlay, 1.0, annotated_frame, 0.0, 0, annotated_frame)
    
    return annotated_frame

class WebCameraDetector:
    """Web-based camera detection with real-time streaming"""
    
    def __init__(self):
        self.model = None
        self.camera = None
        self.is_running = False
        self.min_confidence = 0.75
        self.threaded_inference = None
        self.device = 'cuda' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'cpu'
        self.load_model()
        
    def load_model(self):
        """Load YOLO model using the same system as main.py"""
        try:
            self.model, model_name = select_and_load_model()
            print(f"✓ Model loaded: {model_name}")
            
            # Initialize threaded inference for better performance
            if self.device == 'cuda':
                self.threaded_inference = ThreadedInference(self.model, self.device)
            
        except Exception as e:
            print(f"Error loading model: {e}")
            # Fallback to downloading
            self.model = YOLO('yolov8n.pt')
    
    def start_camera(self, camera_index=0):
        """Initialize camera with optimized settings"""
        try:
            self.camera = cv2.VideoCapture(camera_index)
            
            # Optimized camera settings for better performance
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.camera.set(cv2.CAP_PROP_FPS, 30)
            self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for lower latency
            
            # Start threaded inference if available
            if self.threaded_inference:
                self.threaded_inference.start()
            
            return True
        except Exception as e:
            print(f"Error starting camera: {e}")
            return False
    
    def process_frame(self, frame):
        """Process frame with enhanced YOLO detection"""
        if self.model is None:
            return frame, []
        
        try:
            # Use threaded inference if available, otherwise direct inference
            if self.threaded_inference:
                self.threaded_inference.predict(frame)
                results = self.threaded_inference.get_results()
                if results is None:
                    return frame, []
                results = results[0]
            else:
                results = self.model(frame, verbose=False)[0]
            
            if not results.boxes or len(results.boxes) == 0:
                return frame, []
            
            # Use the enhanced drawing function from main.py
            annotated_frame = draw_custom_results(frame, results, display_mode=0)
            
            # Extract detection data for web interface
            boxes = results.boxes
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy()
            cls = boxes.cls.cpu().numpy()
            names = results.names
            
            detections = []
            for i, (box, confidence, class_id) in enumerate(zip(xyxy, conf, cls)):
                if confidence > self.min_confidence:
                    x1, y1, x2, y2 = map(int, box)
                    class_name = names[int(class_id)]
                    
                    detection_info = {
                        'class': class_name,
                        'confidence': float(confidence),
                        'bbox': [x1, y1, x2, y2]
                    }
                    detections.append(detection_info)
            
            return annotated_frame, detections
            
        except Exception as e:
            print(f"Error processing frame: {e}")
            return frame, []
    
    def generate_frames(self):
        """Generate frames for video streaming with optimized performance"""
        global current_detections
        
        frame_count = 0
        last_fps_time = time.time()
        
        while self.is_running and self.camera:
            success, frame = self.camera.read()
            if not success:
                break
            
            # Process frame
            annotated_frame, detections = self.process_frame(frame)
            current_detections = detections
            
            # Calculate and display FPS (optional)
            frame_count += 1
            current_time = time.time()
            if current_time - last_fps_time >= 1.0:
                fps = frame_count / (current_time - last_fps_time)
                frame_count = 0
                last_fps_time = current_time
            
            # Encode frame with optimized quality
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 85]
            ret, buffer = cv2.imencode('.jpg', annotated_frame, encode_param)
            
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
            # Adaptive frame rate based on performance
            time.sleep(0.033)  # ~30 FPS base
    
    def stop(self):
        """Stop camera and detection"""
        self.is_running = False
        
        # Stop threaded inference
        if self.threaded_inference:
            self.threaded_inference.stop()
            
        if self.camera:
            self.camera.release()
            
        print("Camera detection stopped")

# Initialize detector
detector = WebCameraDetector()

def get_system_info():
    """Get system information for monitoring"""
    try:
        gpu_info = "CPU Only"
        if cv2.cuda.getCudaEnabledDeviceCount() > 0:
            gpu_info = f"CUDA GPU Available ({cv2.cuda.getCudaEnabledDeviceCount()} device(s))"
        
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        
        return {
            'gpu': gpu_info,
            'cpu_usage': cpu_percent,
            'memory_usage': memory.percent,
            'available_memory': f"{memory.available / (1024**3):.1f} GB"
        }
    except Exception as e:
        return {'error': str(e)}

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(detector.generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_detection', methods=['POST'])
def start_detection():
    """Start camera detection"""
    global is_running
    
    if not is_running:
        if detector.start_camera():
            detector.is_running = True
            is_running = True
            return jsonify({'status': 'success', 'message': 'Detection started'})
        else:
            return jsonify({'status': 'error', 'message': 'Failed to start camera'})
    else:
        return jsonify({'status': 'info', 'message': 'Detection already running'})

@app.route('/stop_detection', methods=['POST'])
def stop_detection():
    """Stop camera detection"""
    global is_running
    
    detector.stop()
    is_running = False
    return jsonify({'status': 'success', 'message': 'Detection stopped'})

@app.route('/set_confidence', methods=['POST'])
def set_confidence():
    """Set minimum confidence threshold"""
    global min_confidence
    
    try:
        data = request.get_json()
        confidence = float(data.get('confidence', 0.75))
        
        if 0.0 <= confidence <= 1.0:
            detector.min_confidence = confidence
            min_confidence = confidence
            return jsonify({'status': 'success', 'message': f'Confidence set to {confidence:.2f}'})
        else:
            return jsonify({'status': 'error', 'message': 'Confidence must be between 0.0 and 1.0'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/get_system_info')
def get_system_info_route():
    """Get system information"""
    return jsonify(get_system_info())

@app.route('/get_models')
def get_models():
    """Get available models"""
    try:
        models = list_available_models()
        return jsonify({'models': models})
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/switch_model', methods=['POST'])
def switch_model():
    """Switch to a different model"""
    global detector
    
    try:
        data = request.get_json()
        model_name = data.get('model_name')
        
        if not model_name:
            return jsonify({'status': 'error', 'message': 'Model name required'})
        
        # Stop current detection if running
        was_running = detector.is_running
        if was_running:
            detector.stop()
        
        # Load new model
        model_path = f"../models/{model_name}"
        if os.path.exists(model_path):
            detector.model = YOLO(model_path)
            print(f"✓ Switched to model: {model_name}")
            
            # Restart detection if it was running
            if was_running:
                detector.start_camera()
                detector.is_running = True
            
            return jsonify({
                'status': 'success', 
                'message': f'Switched to {model_name.replace(".pt", "")}',
                'model': model_name.replace('.pt', '')
            })
        else:
            return jsonify({'status': 'error', 'message': 'Model file not found'})
            
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/get_detections')
def get_detections():
    """Get current detections"""
    global current_detections
    return jsonify({'detections': current_detections})

@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    print('Client connected')
    emit('status', {'message': 'Connected to detection server'})

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    print('Client disconnected')

if __name__ == '__main__':
    print("=" * 50)
    print("🚀 YOLO Camera Detection Web App")
    print("=" * 50)
    
    # Display system info
    sys_info = get_system_info()
    if 'error' not in sys_info:
        print(f"🖥️  System: {sys_info['gpu']}")
        print(f"💾 Memory: {sys_info['available_memory']} available")
    
    # Display available models
    models = list_available_models()
    if models:
        print(f"📁 Available models in ../models/ folder:")
        for i, (model_file, size) in enumerate(models, 1):
            print(f"{i}. {model_file} ({size})")
    
    print("\n🌐 Web Interface Controls:")
    print("- Adjustable confidence threshold slider")
    print("- Real-time detection statistics") 
    print("- Live camera feed with bounding boxes")
    print("- Start/stop detection controls")
    
    print(f"\n📱 Open your browser and go to: http://localhost:5000")
    print("🎯 Current confidence threshold: 75%")
    print("=" * 50)
    
    try:
        socketio.run(app, host='0.0.0.0', port=5000, debug=False)
    except KeyboardInterrupt:
        print("\n🛑 Shutting down web app...")
        detector.stop()
        print("✓ Web app stopped successfully!")
