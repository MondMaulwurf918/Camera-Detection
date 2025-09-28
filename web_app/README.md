# 🎥 Live Camera Detection Web App

A modern web-based real-time object detection system using YOLO and Flask. This application provides a beautiful web interface for live camera detection with adjustable confidence thresholds and real-time statistics.

## ✨ Features

- **Real-time Detection**: Live camera feed with YOLO object detection
- **Modern UI**: Beautiful, responsive web interface with dark theme
- **Adjustable Confidence**: Dynamic confidence threshold slider (0-100%)
- **Live Statistics**: Real-time detection counts, average confidence, and uptime
- **Interactive Controls**: Start/stop detection with visual feedback
- **Detection List**: Live list of current detections with confidence scores
- **Cross-platform**: Works on Windows, macOS, and Linux

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Webcam connected to your computer
- CUDA-compatible GPU (optional, for better performance)

### Installation

1. **Navigate to the web app directory:**
   ```bash
   cd web_app
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   python app.py
   ```

4. **Open your browser and visit:**
   ```
   http://localhost:5000
   ```

## 🎮 Usage

### Starting Detection

1. Click the **"▶️ Start Detection"** button
2. Allow camera access when prompted by your browser
3. The video feed will appear with real-time object detection
4. Detected objects will be highlighted with bounding boxes and labels

### Adjusting Confidence

- Use the **confidence threshold slider** to filter detections
- Higher values (70-90%) show only high-confidence detections
- Lower values (30-50%) show more detections but may include false positives
- The current threshold is displayed in real-time

### Monitoring Statistics

The dashboard shows:
- **Total Detections**: Cumulative count of all detections
- **Average Confidence**: Mean confidence score of all detections
- **Unique Classes**: Number of different object types detected
- **Uptime**: How long detection has been running

## 🛠️ Configuration

### Model Selection

The app automatically downloads and uses YOLOv8n by default. To use a different model:

1. Place your model file in the `../models/` directory
2. Update the model path in `app.py`:
   ```python
   detector = WebCameraDetector("../models/your-model.pt")
   ```

### Camera Settings

Default camera settings in `app.py`:
```python
self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
self.camera.set(cv2.CAP_PROP_FPS, 30)
```

### Network Configuration

To access from other devices on your network:
```python
socketio.run(app, host='0.0.0.0', port=5000, debug=False)
```

## 📁 Project Structure

```
web_app/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── templates/
│   └── index.html        # Main web interface
└── static/
    ├── css/
    │   └── style.css     # Modern styling
    └── js/
        └── app.js        # Frontend JavaScript
```

## 🔧 API Endpoints

- `GET /` - Main web interface
- `GET /video_feed` - Video streaming endpoint
- `POST /start_detection` - Start camera detection
- `POST /stop_detection` - Stop camera detection
- `POST /set_confidence` - Update confidence threshold
- `GET /get_detections` - Get current detections (JSON)

## 🎨 Customization

### Styling

Edit `static/css/style.css` to customize:
- Colors and themes
- Layout and spacing
- Animations and effects

### Detection Visualization

Modify the `process_frame` method in `app.py` to customize:
- Bounding box colors
- Label formatting
- Detection filtering logic

## 🐛 Troubleshooting

### Camera Issues

- **Camera not detected**: Check if another application is using the camera
- **Permission denied**: Ensure browser has camera permissions
- **Poor performance**: Try reducing resolution or FPS in camera settings

### Model Issues

- **Model not loading**: Check if the model file exists and is valid
- **Slow inference**: Consider using a smaller model (YOLOv8n vs YOLOv8x)
- **CUDA errors**: Ensure CUDA drivers are properly installed

### Network Issues

- **Can't access from other devices**: Check firewall settings
- **Slow streaming**: Reduce video quality or check network bandwidth

## 📊 Performance Tips

1. **Use GPU acceleration**: Install CUDA for faster inference
2. **Optimize resolution**: Lower resolution = better performance
3. **Adjust confidence**: Higher thresholds reduce processing load
4. **Close other apps**: Free up system resources

## 🔒 Security Notes

- The app runs on localhost by default for security
- To expose publicly, implement proper authentication
- Consider HTTPS for production deployments
- Validate all user inputs in production

## 📝 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Feel free to submit issues, feature requests, and pull requests to improve this application!

---

**Enjoy real-time object detection! 🚀**
