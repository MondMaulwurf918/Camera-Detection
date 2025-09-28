import os
import cv2
import glob
import numpy as np
import sys
import threading
import queue
import time
try:
    import psutil
except ImportError:
    import subprocess
    print("Installing psutil for system monitoring...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "psutil"])
    import psutil
try:
    import mss
except ImportError:
    import subprocess
    print("Installing mss package...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "mss"])
    import mss

# Download and install Ultralytics if not present
try:
    from ultralytics import YOLO
except ImportError:
    import subprocess
    print("Installing ultralytics package...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics"])
    from ultralytics import YOLO

# Disable YOLO verbose logging (must be done early)
import logging
import warnings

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
    SETTINGS['verbose'] = False
except:
    pass

def list_available_models():
    """List all .pt model files in the models directory"""
    # Ensure models directory exists
    os.makedirs("models", exist_ok=True)
    
    model_files = []
    try:
        all_files = os.listdir("models")
        for file in all_files:
            if file.endswith('.pt'):
                file_path = f"models/{file}"
                file_size = os.path.getsize(file_path)
                if file_size > 1024*1024:  # If larger than 1MB, show in MB
                    size_str = f"{file_size/(1024*1024):.1f}MB"
                else:
                    size_str = f"{file_size/1024:.1f}KB"
                model_files.append((file, size_str))
    except OSError:
        pass  # Directory doesn't exist yet
    
    return model_files

def download_model():
    """Download a YOLO model to the models folder"""
    download_options = {
        "1": {"name": "YOLOv8n", "file": "yolov8n.pt", "url": "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt", "size": "~6MB"},
        "2": {"name": "YOLOv8s", "file": "yolov8s.pt", "url": "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8s.pt", "size": "~22MB"},
        "3": {"name": "YOLOv8m", "file": "yolov8m.pt", "url": "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8m.pt", "size": "~52MB"},
        "4": {"name": "YOLOv8l", "file": "yolov8l.pt", "url": "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8l.pt", "size": "~87MB"},
        "5": {"name": "YOLOv8x", "file": "yolov8x.pt", "url": "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8x.pt", "size": "~136MB"}
    }
    
    print("\nAvailable models to download:")
    for key, model_info in download_options.items():
        print(f"{key}. {model_info['name']} ({model_info['size']})")
    
    while True:
        try:
            choice = input("\nSelect model to download (1-5) or 'c' to cancel: ").strip().lower()
            if choice == 'c':
                return False
            
            if choice in download_options:
                selected_model = download_options[choice]
                break
            else:
                print("Invalid choice. Please enter 1-5 or 'c' to cancel.")
        except KeyboardInterrupt:
            return False
    
    model_path = f"models/{selected_model['file']}"
    
    # Check if already exists
    if os.path.isfile(model_path):
        print(f"✓ {selected_model['name']} already exists in models folder")
        return True
    
    # Download the model
    import urllib.request
    print(f"\nDownloading {selected_model['name']} model...")
    try:
        urllib.request.urlretrieve(selected_model['url'], model_path)
        print(f"✓ {selected_model['name']} downloaded successfully!")
        return True
    except Exception as e:
        print(f"✗ Error downloading model: {e}")
        return False

def select_and_load_model():
    """Select and load YOLO model from available models"""
    while True:
        model_files = list_available_models()
        
        print("\n" + "="*50)
        print("YOLO Model Selection")
        print("="*50)
        
        if model_files:
            print("📁 Available models in ./models/ folder:")
            for i, (filename, size) in enumerate(model_files, 1):
                print(f"{i}. {filename} ({size})")
            print(f"{len(model_files) + 1}. Download a new model")
        else:
            print("📁 No models found in ./models/ folder")
            print("1. Download a new model")
        
        try:
            if model_files:
                choice = input(f"\nSelect model (1-{len(model_files) + 1}): ").strip()
                
                if choice.isdigit():
                    choice_num = int(choice)
                    if 1 <= choice_num <= len(model_files):
                        # Load selected model
                        selected_file = model_files[choice_num - 1][0]
                        model_path = f"models/{selected_file}"
                        print(f"\nLoading {selected_file}...")
                        model = YOLO(model_path)
                        print(f"✓ {selected_file} loaded successfully!")
                        return model, selected_file.replace('.pt', '')
                    elif choice_num == len(model_files) + 1:
                        # Download new model
                        if download_model():
                            continue  # Refresh the list
                        else:
                            continue
                    else:
                        print("Invalid choice.")
                        continue
                else:
                    print("Please enter a number.")
                    continue
            else:
                choice = input("\nSelect option (1): ").strip()
                if choice == "1":
                    if download_model():
                        continue  # Refresh the list
                    else:
                        continue
                else:
                    print("Invalid choice.")
                    continue
                    
        except KeyboardInterrupt:
            print("\nExiting...")
            exit()
        except Exception as e:
            print(f"Error loading model: {e}")
            continue

# Select and load model
model, model_name = select_and_load_model()

def get_gpu_info():
    """Get GPU usage information"""
    try:
        import torch
        if torch.cuda.is_available():
            # Get GPU memory info
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
            gpu_memory_used = torch.cuda.memory_allocated(0) / (1024**3)  # GB
            gpu_memory_cached = torch.cuda.memory_reserved(0) / (1024**3)  # GB
            gpu_utilization = (gpu_memory_used / gpu_memory) * 100
            
            # Try to get GPU temperature and utilization via nvidia-ml-py
            try:
                import pynvml
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                gpu_temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                gpu_util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                return {
                    'memory_total': gpu_memory,
                    'memory_used': gpu_memory_used,
                    'memory_cached': gpu_memory_cached,
                    'memory_percent': gpu_utilization,
                    'temperature': gpu_temp,
                    'gpu_util': gpu_util.gpu,
                    'available': True
                }
            except ImportError:
                # Fallback without temperature and utilization
                return {
                    'memory_total': gpu_memory,
                    'memory_used': gpu_memory_used,
                    'memory_cached': gpu_memory_cached,
                    'memory_percent': gpu_utilization,
                    'temperature': None,
                    'gpu_util': None,
                    'available': True
                }
        else:
            return {'available': False}
    except Exception as e:
        return {'available': False, 'error': str(e)}

def get_system_info():
    """Get system resource usage"""
    try:
        cpu_percent = psutil.cpu_percent(interval=0.1)
        memory = psutil.virtual_memory()
        return {
            'cpu_percent': cpu_percent,
            'memory_percent': memory.percent,
            'memory_used_gb': memory.used / (1024**3),
            'memory_total_gb': memory.total / (1024**3)
        }
    except Exception as e:
        return {'error': str(e)}

# Check for GPU availability and set device
import torch
if torch.cuda.is_available():
    device = 'cuda'
    print(f"GPU detected: {torch.cuda.get_device_name(0)}")
    print(f"CUDA version: {torch.version.cuda}")
    
    # Show initial GPU info
    gpu_info = get_gpu_info()
    if gpu_info['available']:
        print(f"GPU Memory: {gpu_info['memory_total']:.1f}GB total")
        if gpu_info['temperature']:
            print(f"GPU Temperature: {gpu_info['temperature']}°C")
    
    model.to(device)
else:
    device = 'cpu'
    print("No GPU detected, using CPU")

print(f"{model_name} loaded on: {device}")

# Show system info
sys_info = get_system_info()
if 'error' not in sys_info:
    print(f"System RAM: {sys_info['memory_total_gb']:.1f}GB total")

print("="*60)

class ThreadedInference:
    """Multithreaded inference handler for GPU optimization"""
    def __init__(self, model, device, max_queue_size=3):
        self.model = model
        self.device = device
        self.input_queue = queue.Queue(maxsize=max_queue_size)
        self.output_queue = queue.Queue(maxsize=max_queue_size)
        self.running = False
        self.inference_thread = None
        
    def start(self):
        """Start the inference thread"""
        self.running = True
        self.inference_thread = threading.Thread(target=self._inference_worker, daemon=True)
        self.inference_thread.start()
        print("GPU inference thread started")
        
    def stop(self):
        """Stop the inference thread"""
        self.running = False
        if self.inference_thread:
            self.inference_thread.join(timeout=1.0)
        print("GPU inference thread stopped")
        
    def _inference_worker(self):
        """Worker thread for GPU inference"""
        while self.running:
            try:
                # Get frame from input queue with timeout
                frame_data = self.input_queue.get(timeout=0.1)
                if frame_data is None:  # Shutdown signal
                    break
                    
                frame, frame_id = frame_data
                
                # Run inference on GPU
                start_time = time.time()
                results = self.model(frame, device=self.device, verbose=False)[0]
                inference_time = (time.time() - start_time) * 1000
                
                # Put result in output queue (non-blocking, drop if full)
                try:
                    self.output_queue.put((results, frame_id, inference_time), block=False)
                except queue.Full:
                    # Drop oldest result if queue is full
                    try:
                        self.output_queue.get_nowait()
                        self.output_queue.put((results, frame_id, inference_time), block=False)
                    except queue.Empty:
                        pass
                        
                self.input_queue.task_done()
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Inference thread error: {e}")
                
    def submit_frame(self, frame, frame_id):
        """Submit frame for inference (non-blocking)"""
        try:
            self.input_queue.put((frame, frame_id), block=False)
            return True
        except queue.Full:
            # Drop frame if queue is full (maintain real-time performance)
            return False
            
    def get_result(self):
        """Get inference result (non-blocking)"""
        try:
            return self.output_queue.get_nowait()
        except queue.Empty:
            return None

# Global variables for mouse interaction
mouse_x, mouse_y = 0, 0
hovered_box_index = -1

def mouse_callback(event, x, y, flags, param):
    """Mouse callback function for hover detection"""
    global mouse_x, mouse_y
    if event == cv2.EVENT_MOUSEMOVE:
        mouse_x, mouse_y = x, y

def point_in_box(px, py, box):
    """Check if point (px, py) is inside bounding box"""
    x1, y1, x2, y2 = box
    return x1 <= px <= x2 and y1 <= py <= y2

def point_in_text_area(px, py, text_box):
    """Check if point (px, py) is inside text label area"""
    x1, y1, x2, y2 = text_box
    return x1 <= px <= x2 and y1 <= py <= y2

def get_text_box(box, label, font_scale=0.6, thickness=2):
    """Calculate text bounding box coordinates"""
    x1, y1, x2, y2 = map(int, box)
    (text_width, text_height), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    
    # Text box coordinates (above the detection box)
    text_x1 = x1
    text_y1 = y1 - text_height - 10
    text_x2 = x1 + text_width
    text_y2 = y1
    
    return (text_x1, text_y1, text_x2, text_y2)

def draw_custom_results(frame, results, display_mode, window_name):
    """Custom drawing function with hover effects"""
    global mouse_x, mouse_y, hovered_box_index
    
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
    
    # Find which box is being hovered (text areas have priority)
    hovered_box_index = -1
    
    # First check text areas (higher priority)
    for i, text_box in enumerate(text_boxes):
        if point_in_text_area(mouse_x, mouse_y, text_box):
            hovered_box_index = i
            break
    
    # If no text area is hovered, check bounding boxes
    if hovered_box_index == -1:
        for i, box in enumerate(xyxy):
            if point_in_box(mouse_x, mouse_y, box):
                hovered_box_index = i
                break
    
    # Set minimum confidence threshold
    min_confidence = 0.75  # Only draw boxes with confidence > x
    
    # Draw all boxes with appropriate transparency
    for i, (box, confidence, class_id) in enumerate(zip(xyxy, conf, cls)):
        # Skip detection if confidence is below threshold
        if confidence <= min_confidence:
            continue
            
        x1, y1, x2, y2 = map(int, box)
        label = labels[i]
        text_box = text_boxes[i]
        
        # Determine transparency and label visibility
        is_hovered = (i == hovered_box_index)
        # Only apply transparency if there's actually a hovered box
        if hovered_box_index >= 0:
            alpha = 1.0 if is_hovered else 0.5  # Full opacity for hovered, half for others
        else:
            alpha = 1.0  # Full opacity for all when nothing is hovered
        
        # Choose color (you can customize this)
        color = (0, 255, 0) if is_hovered else (255, 0, 0)  # Green for hovered, red for others
        
        # Create overlay for transparency effect
        overlay = annotated_frame.copy()
        
        # Draw rectangle
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        
        # Determine if we should show label
        show_label = False
        if display_mode == 0:  # Boxes + Labels mode
            show_label = True
        elif display_mode == 1 and is_hovered:  # Boxes only, but show label on hover
            show_label = True
        
        # Draw label if needed
        if show_label:
            text_x1, text_y1, text_x2, text_y2 = text_box
            
            # Draw label background with enhanced styling for hovered text
            bg_color = color if not is_hovered else (0, 200, 0)  # Slightly different green for hovered text
            cv2.rectangle(overlay, (text_x1, text_y1), (text_x2, text_y2), bg_color, -1)
            
            # Add border around text area if it's being hovered via text
            text_hovered = point_in_text_area(mouse_x, mouse_y, text_box)
            if text_hovered and is_hovered:
                cv2.rectangle(overlay, (text_x1-2, text_y1-2), (text_x2+2, text_y2+2), (255, 255, 0), 2)  # Yellow border
            
            # Draw label text
            cv2.putText(overlay, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Apply transparency
        cv2.addWeighted(overlay, alpha, annotated_frame, 1 - alpha, 0, annotated_frame)
    
    return annotated_frame

def process_live_camera():
    """Process live camera feed with multithreaded GPU inference"""
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print("Live camera detection started (Multithreaded GPU). Press ESC to exit, T to toggle display mode.")
    print("Hover over detection boxes or text labels for interactive effects!")
    print("Text labels have priority - hover over them to select overlapping boxes!")
    
    # Optimize camera settings for fast object detection
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer to minimize latency
    cap.set(cv2.CAP_PROP_FPS, 60)  # Try to set higher FPS
    
    # Display mode: 0 = boxes+labels, 1 = boxes only, 2 = no display
    display_mode = 0
    mode_names = ["Boxes + Labels", "Boxes Only", "No Display"]
    print(f"Display mode: {mode_names[display_mode]}")
    
    window_name = f"{model_name} Live Detection (Multithreaded)"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)
    
    # Initialize threaded inference
    threaded_inference = ThreadedInference(model, device)
    threaded_inference.start()
    
    frame_id = 0
    current_results = None
    current_frame = None
    fps_counter = 0
    fps_start_time = time.time()
    fps = 0.0  # Initialize fps variable
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame from camera")
                break

            # Submit frame for inference (non-blocking)
            if threaded_inference.submit_frame(frame.copy(), frame_id):
                frame_id += 1
            
            # Try to get latest inference result
            result = threaded_inference.get_result()
            if result is not None:
                current_results, result_frame_id, inference_time = result
                current_frame = frame
                
            # Display current frame with latest results
            if current_frame is not None and current_results is not None:
                annotated_frame = draw_custom_results(current_frame, current_results, display_mode, window_name)
            else:
                annotated_frame = frame  # Show raw frame while waiting for first result
            
            # Calculate and display FPS and system info
            fps_counter += 1
            if fps_counter % 30 == 0:  # Update FPS every 30 frames
                current_time = time.time()
                fps = 30 / (current_time - fps_start_time)
                fps_start_time = current_time
            
            # Display performance info
            cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            
            # Show GPU/system usage every 60 frames (less frequent to avoid performance impact)
            if fps_counter % 60 == 0 and device == 'cuda':
                gpu_info = get_gpu_info()
                sys_info = get_system_info()
                
                if gpu_info['available']:
                    # GPU Memory usage
                    cv2.putText(annotated_frame, f"GPU Mem: {gpu_info['memory_used']:.1f}/{gpu_info['memory_total']:.1f}GB ({gpu_info['memory_percent']:.0f}%)", 
                               (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
                    # GPU utilization and temperature if available
                    if gpu_info['gpu_util'] is not None:
                        cv2.putText(annotated_frame, f"GPU Usage: {gpu_info['gpu_util']}%", 
                                   (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
                    if gpu_info['temperature'] is not None:
                        temp_color = (0, 255, 0) if gpu_info['temperature'] < 70 else (0, 165, 255) if gpu_info['temperature'] < 80 else (0, 0, 255)
                        cv2.putText(annotated_frame, f"GPU Temp: {gpu_info['temperature']}°C", 
                                   (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, temp_color, 2)
                
                # CPU and RAM usage
                if 'error' not in sys_info:
                    cv2.putText(annotated_frame, f"CPU: {sys_info['cpu_percent']:.0f}% | RAM: {sys_info['memory_percent']:.0f}%", 
                               (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            cv2.imshow(window_name, annotated_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC key
                break
            elif key == ord('t') or key == ord('T'):  # T key
                display_mode = (display_mode + 1) % 3
                print(f"Display mode: {mode_names[display_mode]}")
                
    finally:
        threaded_inference.stop()
        cap.release()
        cv2.destroyAllWindows()

def process_video_file(video_path):
    """Process video file"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        return
    
    print(f"Processing video: {video_path}")
    print("Press ESC to exit, SPACE to pause/resume, T to toggle display mode.")
    print("Hover over detection boxes or text labels for interactive effects!")
    print("Text labels have priority - hover over them to select overlapping boxes!")
    
    # Display mode: 0 = boxes+labels, 1 = boxes only, 2 = no display
    display_mode = 0
    mode_names = ["Boxes + Labels", "Boxes Only", "No Display"]
    print(f"Display mode: {mode_names[display_mode]}")
    
    window_name = f"{model_name} Video Detection"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)
    
    paused = False
    current_frame = None
    current_results = None
    
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("End of video reached.")
                break

            # Run YOLOv8 detection
            results = model(frame, device=device, verbose=False)[0]
            current_frame = frame
            current_results = results

        # Use current frame and results (allows hover effects even when paused)
        if current_frame is not None and current_results is not None:
            annotated_frame = draw_custom_results(current_frame, current_results, display_mode, window_name)
            cv2.imshow(window_name, annotated_frame)
        
        key = cv2.waitKey(30) & 0xFF
        if key == 27:  # ESC key
            break
        elif key == 32:  # SPACE key
            paused = not paused
            print("Paused" if paused else "Resumed")
        elif key == ord('t') or key == ord('T'):  # T key
            display_mode = (display_mode + 1) % 3
            print(f"Display mode: {mode_names[display_mode]}")

    cap.release()
    cv2.destroyAllWindows()

def process_image_file(image_path):
    """Process single image file"""
    frame = cv2.imread(image_path)
    
    if frame is None:
        print(f"Error: Could not load image: {image_path}")
        return
    
    print(f"Processing image: {image_path}")
    print("Press T to toggle display mode, any other key to close.")
    print("Hover over detection boxes or text labels for interactive effects!")
    print("Text labels have priority - hover over them to select overlapping boxes!")
    
    # Display mode: 0 = boxes+labels, 1 = boxes only, 2 = no display
    display_mode = 0
    mode_names = ["Boxes + Labels", "Boxes Only", "No Display"]
    
    window_name = f"{model_name} Image Detection"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)
    
    # Run YOLOv8 detection once
    results = model(frame, device=device, verbose=False)[0]
    
    while True:
        # Use custom drawing with hover effects
        annotated_frame = draw_custom_results(frame, results, display_mode, window_name)

        cv2.imshow(window_name, annotated_frame)
        print(f"Display mode: {mode_names[display_mode]}")
        
        key = cv2.waitKey(30) & 0xFF  # Changed to 30ms for responsive hover
        if key == ord('t') or key == ord('T'):  # T key
            display_mode = (display_mode + 1) % 3
        elif key != 255:  # Any other key pressed
            break
    
    cv2.destroyAllWindows()

def process_screen_recording():
    """Process live screen recording"""
    with mss.mss() as sct:
        # Get all monitors
        monitors = sct.monitors
        
        print("\nAvailable screens:")
        print("0. All screens combined")
        for i, monitor in enumerate(monitors[1:], 1):  # Skip the first one (all screens combined)
            print(f"{i}. Screen {i} - {monitor['width']}x{monitor['height']} at ({monitor['left']}, {monitor['top']})")
        
        while True:
            try:
                choice = int(input(f"\nSelect screen (0-{len(monitors)-1}): "))
                if 0 <= choice < len(monitors):
                    selected_monitor = monitors[choice]
                    break
                else:
                    print("Invalid choice. Please try again.")
            except ValueError:
                print("Please enter a valid number.")
        
        print(f"Screen recording started (Multithreaded GPU). Press ESC to exit, T to toggle display mode.")
        print(f"Recording screen: {selected_monitor['width']}x{selected_monitor['height']}")
        print("Hover over detection boxes or text labels for interactive effects!")
        print("Text labels have priority - hover over them to select overlapping boxes!")
        
        # Display mode: 0 = boxes+labels, 1 = boxes only, 2 = no display
        display_mode = 0
        mode_names = ["Boxes + Labels", "Boxes Only", "No Display"]
        print(f"Display mode: {mode_names[display_mode]}")
        
        window_name = f"{model_name} Screen Detection (Multithreaded)"
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, mouse_callback)
        
        # Initialize threaded inference
        threaded_inference = ThreadedInference(model, device)
        threaded_inference.start()
        
        frame_id = 0
        current_results = None
        current_frame = None
        fps_counter = 0
        fps_start_time = time.time()
        fps = 0.0  # Initialize fps variable
        
        try:
            while True:
                # Capture the screen
                screenshot = sct.grab(selected_monitor)
                
                # Convert to numpy array and then to BGR format for OpenCV
                frame = np.array(screenshot)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                
                # Submit frame for inference (non-blocking)
                if threaded_inference.submit_frame(frame.copy(), frame_id):
                    frame_id += 1
                
                # Try to get latest inference result
                result = threaded_inference.get_result()
                if result is not None:
                    current_results, result_frame_id, inference_time = result
                    current_frame = frame
                    
                # Display current frame with latest results
                if current_frame is not None and current_results is not None:
                    annotated_frame = draw_custom_results(current_frame, current_results, display_mode, window_name)
                else:
                    annotated_frame = frame  # Show raw frame while waiting for first result
                
                # Resize frame if it's too large for display
                height, width = annotated_frame.shape[:2]
                if width > 1920 or height > 1080:
                    scale = min(1920/width, 1080/height)
                    new_width = int(width * scale)
                    new_height = int(height * scale)
                    annotated_frame = cv2.resize(annotated_frame, (new_width, new_height))
                    # Update mouse coordinates for resized display
                    global mouse_x, mouse_y
                    mouse_x = int(mouse_x * scale)
                    mouse_y = int(mouse_y * scale)
                
                # Calculate and display FPS and system info
                fps_counter += 1
                if fps_counter % 30 == 0:  # Update FPS every 30 frames
                    current_time = time.time()
                    fps = 30 / (current_time - fps_start_time)
                    fps_start_time = current_time
                
                # Display performance info
                cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                
                # Show GPU/system usage every 60 frames
                if fps_counter % 60 == 0 and device == 'cuda':
                    gpu_info = get_gpu_info()
                    sys_info = get_system_info()
                    
                    if gpu_info['available']:
                        # GPU Memory usage
                        cv2.putText(annotated_frame, f"GPU Mem: {gpu_info['memory_used']:.1f}/{gpu_info['memory_total']:.1f}GB ({gpu_info['memory_percent']:.0f}%)", 
                                   (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        
                        # GPU utilization and temperature if available
                        if gpu_info['gpu_util'] is not None:
                            cv2.putText(annotated_frame, f"GPU Usage: {gpu_info['gpu_util']}%", 
                                       (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        
                        if gpu_info['temperature'] is not None:
                            temp_color = (0, 255, 0) if gpu_info['temperature'] < 70 else (0, 165, 255) if gpu_info['temperature'] < 80 else (0, 0, 255)
                            cv2.putText(annotated_frame, f"GPU Temp: {gpu_info['temperature']}°C", 
                                       (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, temp_color, 2)
                    
                    # CPU and RAM usage
                    if 'error' not in sys_info:
                        cv2.putText(annotated_frame, f"CPU: {sys_info['cpu_percent']:.0f}% | RAM: {sys_info['memory_percent']:.0f}%", 
                                   (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                
                cv2.imshow(window_name, annotated_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC key
                    break
                elif key == ord('t') or key == ord('T'):  # T key
                    display_mode = (display_mode + 1) % 3
                    print(f"Display mode: {mode_names[display_mode]}")
                    
        finally:
            threaded_inference.stop()
        
        cv2.destroyAllWindows()

def get_file_choice():
    """Get file choice from user"""
    data_dir = "data"
    if os.path.exists(data_dir):
        # Look for common image and video formats
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.webp']
        video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.wmv', '*.flv']
        
        files = []
        for ext in image_extensions + video_extensions:
            files.extend(glob.glob(os.path.join(data_dir, "**", ext), recursive=True))
        
        if files:
            print("\nAvailable files:")
            for i, file in enumerate(files, 1):
                print(f"{i}. {file}")
            
            while True:
                try:
                    choice = int(input(f"\nEnter file number (1-{len(files)}): "))
                    if 1 <= choice <= len(files):
                        return files[choice - 1]
                    else:
                        print("Invalid choice. Please try again.")
                except ValueError:
                    print("Please enter a valid number.")
        else:
            print(f"No image or video files found in {data_dir} directory.")
    
    # If no files found or data directory doesn't exist, ask for manual input
    file_path = input("Enter the full path to your image/video file: ").strip()
    return file_path if file_path else None

def main():
    print(f"\n{model_name} Object Detection System")
    print("=" * 50)
    print("Choose detection mode:")
    print("1. Live camera detection")
    print("2. Process video file")
    print("3. Process image file")
    print("4. Screen recording detection")
    
    while True:
        try:
            choice = input("\nEnter your choice (1-4): ").strip()
            
            if choice == '1':
                process_live_camera()
                break
            elif choice == '2':
                file_path = get_file_choice()
                if file_path and os.path.exists(file_path):
                    process_video_file(file_path)
                else:
                    print("File not found or invalid path.")
                break
            elif choice == '3':
                file_path = get_file_choice()
                if file_path and os.path.exists(file_path):
                    process_image_file(file_path)
                else:
                    print("File not found or invalid path.")
                break
            elif choice == '4':
                process_screen_recording()
                break
            else:
                print("Invalid choice. Please enter 1, 2, 3, or 4.")
        except KeyboardInterrupt:
            print("\nExiting...")
            break

if __name__ == "__main__":
    main()
