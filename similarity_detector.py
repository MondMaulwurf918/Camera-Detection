import os
import cv2
import numpy as np
import sys
import threading
import queue
import time
import math
from pathlib import Path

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

# Download and install required packages
try:
    from ultralytics import YOLO
except ImportError:
    import subprocess
    print("Installing ultralytics package...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics"])
    from ultralytics import YOLO

try:
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.cluster import DBSCAN
except ImportError:
    import subprocess
    print("Installing scikit-learn for similarity analysis...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn"])
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.cluster import DBSCAN

try:
    import torch
    import torchvision.transforms as transforms
    from torchvision.models import resnet50
except ImportError:
    import subprocess
    print("Installing torch and torchvision for feature extraction...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "torch", "torchvision"])
    import torch
    import torchvision.transforms as transforms
    from torchvision.models import resnet50

# Disable YOLO verbose logging
import logging
import warnings

logging.getLogger('ultralytics').setLevel(logging.ERROR)
logging.getLogger('ultralytics.engine.results').setLevel(logging.ERROR)
logging.getLogger('ultralytics.engine.predictor').setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning)
os.environ['YOLO_VERBOSE'] = 'False'

try:
    from ultralytics.utils import SETTINGS
    SETTINGS['verbose'] = False
except:
    pass

class FeatureExtractor:
    """Extract features from detected objects using ResNet50"""
    def __init__(self, device='cuda'):
        self.device = device
        # Load pre-trained ResNet50 for feature extraction
        self.model = resnet50(pretrained=True)
        self.model = torch.nn.Sequential(*list(self.model.children())[:-1])  # Remove final classification layer
        self.model.eval()
        self.model.to(device)
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def extract_features(self, image_crop):
        """Extract features from an image crop"""
        try:
            # Preprocess the image
            if len(image_crop.shape) == 3 and image_crop.shape[2] == 3:
                # Convert BGR to RGB
                image_crop = cv2.cvtColor(image_crop, cv2.COLOR_BGR2RGB)
            
            # Transform and add batch dimension
            input_tensor = self.transform(image_crop).unsqueeze(0).to(self.device)
            
            # Extract features
            with torch.no_grad():
                features = self.model(input_tensor)
                features = features.flatten().cpu().numpy()
            
            return features
        except Exception as e:
            print(f"Error extracting features: {e}")
            return None

class SimilarityDetector:
    """Main similarity detection system"""
    def __init__(self, model_path, device='cuda'):
        self.device = device
        self.yolo_model = YOLO(model_path)
        self.yolo_model.to(device)
        
        self.feature_extractor = FeatureExtractor(device)
        
        # Reference database
        self.reference_features = []
        self.reference_labels = []
        self.reference_images = []
        
        # Enhanced multi-reference support
        self.person_groups = {}  # Group references by person name
        
        # Similarity threshold
        self.similarity_threshold = 0.75
        
        # Self-learning parameters
        self.learning_enabled = True
        self.learning_threshold = 0.85  # Only learn from high-confidence matches
        self.learning_dir = Path("reference_images/learned")
        self.learning_dir.mkdir(parents=True, exist_ok=True)
        self.detection_counter = 0
        
        # Track all detectable classes (no restrictions)
    
    def add_reference(self, image_path, label="target"):
        """Add a reference image to the database"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                print(f"Could not load image: {image_path}")
                return False
            
            print(f"Processing reference image: {image_path}")
            print(f"Image size: {image.shape[1]}x{image.shape[0]}")
            
            # Run YOLO detection on reference image
            results = self.yolo_model(image, device=self.device, verbose=False)[0]
            
            if results.boxes is None or len(results.boxes) == 0:
                print(f"No objects detected in reference image: {image_path}")
                print("Tip: Make sure the image contains detectable objects (any YOLO class)")
                return False
            
            # Extract features for each detected object
            boxes = results.boxes.xyxy.cpu().numpy()
            classes = results.boxes.cls.cpu().numpy()
            names = results.names
            
            added_count = 0
            for i, (box, class_id) in enumerate(zip(boxes, classes)):
                class_name = names[int(class_id)]
                
                # Process ALL detected objects (no class restrictions)
                # Crop the detected object
                x1, y1, x2, y2 = map(int, box)
                crop = image[y1:y2, x1:x2]
                
                if crop.size > 0:
                    # Extract features
                    features = self.feature_extractor.extract_features(crop)
                    
                    if features is not None:
                        full_label = f"{label}_{class_name}_{i}"
                        self.reference_features.append(features)
                        self.reference_labels.append(full_label)
                        self.reference_images.append(crop.copy())
                        
                        # Group by person/object name for ensemble matching
                        person_key = f"{label}_{class_name}"
                        if person_key not in self.person_groups:
                            self.person_groups[person_key] = []
                        self.person_groups[person_key].append(len(self.reference_features) - 1)
                        
                        added_count += 1
            
            print(f"Added {added_count} reference objects from {image_path}")
            return added_count > 0
            
        except Exception as e:
            print(f"Error adding reference: {e}")
            return False
    
    def find_similarities(self, frame):
        """Find similar objects in the current frame"""
        try:
            # Run YOLO detection
            results = self.yolo_model(frame, device=self.device, verbose=False)[0]
            
            if results.boxes is None or len(results.boxes) == 0:
                return []
            
            # Extract detection data
            boxes = results.boxes.xyxy.cpu().numpy()
            classes = results.boxes.cls.cpu().numpy()
            confidences = results.boxes.conf.cpu().numpy()
            names = results.names
            
            similarities = []
            
            for i, (box, class_id, conf) in enumerate(zip(boxes, classes, confidences)):
                class_name = names[int(class_id)]
                
                # Process ALL detected objects (no class restrictions)
                # Crop the detected object (needed for both similarity and learning)
                x1, y1, x2, y2 = map(int, box)
                crop = frame[y1:y2, x1:x2]
                
                if crop.size == 0:
                    continue
                
                # If no reference features, run in detection-only mode but still save crops for learning
                if len(self.reference_features) == 0:
                    # Save for self-learning if enabled and high confidence detection
                    if self.learning_enabled and conf >= 0.8:  # Use detection confidence for learning threshold
                        self.save_detection_for_learning_detectiononly(crop, class_name, conf)
                    
                    similarities.append({
                        'box': box,
                        'class': class_name,
                        'confidence': conf,
                        'similarity': 0.0,
                        'match_label': 'detection_only',
                        'crop': crop  # Include crop for display
                    })
                    continue
                
                # For similarity mode, extract features
                features = self.feature_extractor.extract_features(crop)
                
                if features is not None:
                    # Enhanced multi-reference matching
                    best_match = self.find_best_match(features, class_name)
                    
                    if best_match and best_match['similarity'] >= self.similarity_threshold:
                        # Save for self-learning if high confidence
                        if best_match['similarity'] >= self.learning_threshold:
                            self.save_detection_for_learning(crop, best_match['label'], 
                                                            best_match['similarity'], class_name)
                        
                        similarities.append({
                                'box': box,
                                'class': class_name,
                                'confidence': conf,
                                'similarity': best_match['similarity'],
                                'match_label': best_match['label'],
                                'crop': crop,
                                'match_count': best_match['match_count']
                            })
            
            return similarities
            
        except Exception as e:
            print(f"Error finding similarities: {e}")
            return []
    
    def find_best_match(self, features, target_class):
        """Enhanced matching with multi-reference support"""
        best_overall_match = None
        best_overall_similarity = 0
        
        # Check each person/object group
        for person_key, ref_indices in self.person_groups.items():
            # Only compare with same class objects
            if target_class not in person_key:
                continue
                
            similarities_for_person = []
            
            # Calculate similarity with all references for this person
            for ref_idx in ref_indices:
                ref_features = self.reference_features[ref_idx]
                ref_label = self.reference_labels[ref_idx]
                
                similarity = cosine_similarity([features], [ref_features])[0][0]
                similarities_for_person.append({
                    'similarity': similarity,
                    'label': ref_label,
                    'person_key': person_key
                })
            
            if similarities_for_person:
                # Use ensemble approach: average of top similarities
                similarities_for_person.sort(key=lambda x: x['similarity'], reverse=True)
                
                # Take average of top 3 matches (or all if less than 3)
                top_matches = similarities_for_person[:min(3, len(similarities_for_person))]
                avg_similarity = sum(match['similarity'] for match in top_matches) / len(top_matches)
                
                # Boost score based on number of supporting references
                confidence_boost = min(0.1, len(similarities_for_person) * 0.02)
                final_similarity = min(1.0, avg_similarity + confidence_boost)
                
                if final_similarity > best_overall_similarity:
                    best_overall_similarity = final_similarity
                    best_overall_match = {
                        'similarity': final_similarity,
                        'label': person_key,
                        'match_count': len(similarities_for_person)
                    }
        
        return best_overall_match
    
    def save_detection_for_learning(self, crop, match_label, similarity_score, class_name):
        """Save high-confidence detections for self-learning"""
        if not self.learning_enabled or similarity_score < self.learning_threshold:
            return False
        
        try:
            # Create person-specific directory
            person_name = match_label.split('_')[0]
            person_dir = self.learning_dir / person_name
            person_dir.mkdir(exist_ok=True)
            
            # Generate unique filename with timestamp and similarity score
            import datetime
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.detection_counter += 1
            filename = f"{person_name}_{class_name}_{timestamp}_{self.detection_counter:04d}_sim{similarity_score:.3f}.jpg"
            
            save_path = person_dir / filename
            
            # Save the crop
            success = cv2.imwrite(str(save_path), crop)
            
            if success:
                print(f"💡 Learned: Saved {filename} (similarity: {similarity_score:.3f})")
                
                # Add to current reference database for immediate use
                features = self.feature_extractor.extract_features(crop)
                if features is not None:
                    full_label = f"{person_name}_{class_name}_{self.detection_counter}"
                    self.reference_features.append(features)
                    self.reference_labels.append(full_label)
                    self.reference_images.append(crop.copy())
                    
                    # Update person groups
                    person_key = f"{person_name}_{class_name}"
                    if person_key not in self.person_groups:
                        self.person_groups[person_key] = []
                    self.person_groups[person_key].append(len(self.reference_features) - 1)
                    
                    return True
            
        except Exception as e:
            print(f"Error saving detection for learning: {e}")
        
        return False
    
    def save_detection_for_learning_detectiononly(self, crop, class_name, confidence):
        """Save detections for learning in detection-only mode"""
        if not self.learning_enabled:
            return False
        
        try:
            # Create class-specific directory for detection-only learning
            class_dir = self.learning_dir / f"detected_{class_name}"
            class_dir.mkdir(exist_ok=True)
            
            # Generate unique filename with timestamp and confidence
            import datetime
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.detection_counter += 1
            filename = f"detected_{class_name}_{timestamp}_{self.detection_counter:04d}_conf{confidence:.3f}.jpg"
            
            save_path = class_dir / filename
            
            # Save the crop
            success = cv2.imwrite(str(save_path), crop)
            
            if success:
                print(f"📸 Captured: {filename} (confidence: {confidence:.3f})")
                return True
            
        except Exception as e:
            print(f"Error saving detection: {e}")
        
        return False
    
    def toggle_learning(self):
        """Toggle self-learning on/off"""
        self.learning_enabled = not self.learning_enabled
        status = "enabled" if self.learning_enabled else "disabled"
        print(f"Self-learning {status}")
        return self.learning_enabled

def draw_similarity_results(frame, similarities, show_crops=True):
    """Draw similarity detection results on frame"""
    annotated_frame = frame.copy()
    
    for idx, sim in enumerate(similarities):
        box = sim['box']
        x1, y1, x2, y2 = map(int, box)
        
        # Color based on similarity score
        similarity_score = sim['similarity']
        if sim['match_label'] == 'detection_only':
            color = (255, 0, 0)  # Blue for detection-only mode
        elif similarity_score >= 0.9:
            color = (0, 255, 0)  # Green for high similarity
        elif similarity_score >= 0.8:
            color = (0, 255, 255)  # Yellow for medium similarity
        else:
            color = (0, 165, 255)  # Orange for low similarity
        
        # Draw bounding box
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 3)
        
        # Draw label
        if sim['match_label'] == 'detection_only':
            label = f"{sim['class'].upper()}: {sim['confidence']:.2f}"
        else:
            match_count = sim.get('match_count', 1)
            label = f"MATCH: {sim['match_label'].split('_')[0]} ({similarity_score:.2f}) [{match_count}x]"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        
        # Background for label
        cv2.rectangle(annotated_frame, (x1, y1 - label_size[1] - 10), 
                     (x1 + label_size[0], y1), color, -1)
        
        # Label text
        cv2.putText(annotated_frame, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        # Show crop in corner if enabled
        if show_crops and 'crop' in sim and sim['crop'] is not None:
            crop = sim['crop']
            crop_height, crop_width = crop.shape[:2]
            
            # Resize crop for display
            display_size = 100
            if crop_height > 0 and crop_width > 0:
                scale = display_size / max(crop_height, crop_width)
                new_width = int(crop_width * scale)
                new_height = int(crop_height * scale)
                crop_resized = cv2.resize(crop, (new_width, new_height))
                
                # Position in top-right corner
                y_offset = idx * (display_size + 10)
                x_offset = annotated_frame.shape[1] - display_size - 10
                
                if y_offset + new_height < annotated_frame.shape[0] and x_offset >= 0:
                    annotated_frame[y_offset:y_offset+new_height, x_offset:x_offset+new_width] = crop_resized
                    
                    # Border around crop
                    cv2.rectangle(annotated_frame, (x_offset-2, y_offset-2), 
                                 (x_offset+new_width+2, y_offset+new_height+2), color, 2)
    
    return annotated_frame

def setup_reference_database():
    """Setup reference database from images with folder selection"""
    print("\n" + "="*60)
    print("Similarity Detection - Reference Setup")
    print("="*60)
    
    # Check for reference images directory
    ref_dir = Path("reference_images")
    if not ref_dir.exists():
        ref_dir.mkdir()
        print(f"Created {ref_dir} directory")
        print("Please add reference images to this directory and run again.")
        print("You can organize them in subfolders like:")
        print("  📁 reference_images/")
        print("     ├── 📁 person1/")
        print("     ├── 📁 person2/")
        print("     └── 📁 suspects/")
        return None
    
    # Check for subdirectories
    subdirs = [d for d in ref_dir.iterdir() if d.is_dir()]
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    
    # Get images from root directory
    root_images = []
    for ext in image_extensions:
        root_images.extend(list(ref_dir.glob(f"*{ext}")))
        root_images.extend(list(ref_dir.glob(f"*{ext.upper()}")))
    
    if subdirs:
        print("📁 Available reference sources:")
        print("0. All images (root + all folders)")
        
        if root_images:
            print(f"1. Root directory only ({len(root_images)} images)")
            folder_start_idx = 2
        else:
            folder_start_idx = 1
        
        # List subdirectories with image counts
        folder_options = []
        for i, subdir in enumerate(subdirs, folder_start_idx):
            folder_images = []
            for ext in image_extensions:
                folder_images.extend(list(subdir.glob(f"*{ext}")))
                folder_images.extend(list(subdir.glob(f"*{ext.upper()}")))
            
            if folder_images:
                print(f"{i}. {subdir.name}/ ({len(folder_images)} images)")
                folder_options.append((subdir, folder_images))
        
        if not folder_options and not root_images:
            print("No images found in any directory!")
            print("You can still run in detection-only mode (no similarity matching)")
            return []  # Return empty list instead of None
        
        # User selection
        while True:
            try:
                max_choice = folder_start_idx + len(folder_options) - 1
                choice = input(f"\nSelect reference source (0-{max_choice}): ").strip()
                choice_num = int(choice)
                
                if choice_num == 0:
                    # All images
                    all_images = root_images.copy()
                    for subdir, folder_images in folder_options:
                        all_images.extend(folder_images)
                    return all_images
                elif choice_num == 1 and root_images:
                    # Root directory only
                    return root_images
                elif folder_start_idx <= choice_num <= max_choice:
                    # Specific folder
                    folder_idx = choice_num - folder_start_idx
                    selected_folder, selected_images = folder_options[folder_idx]
                    print(f"Selected folder: {selected_folder.name}/")
                    return selected_images
                else:
                    print("Invalid choice.")
            except ValueError:
                print("Please enter a valid number.")
            except KeyboardInterrupt:
                return None
    
    else:
        # No subdirectories, use root images
        if not root_images:
            print(f"No reference images found in {ref_dir}")
            print("You can still run in detection-only mode (no similarity matching)")
            print("To add references later, organize them in subfolders:")
            print("  📁 reference_images/")
            print("     ├── 📁 person1/")
            print("     ├── 📁 person2/")
            print("     └── 📁 suspects/")
            return []  # Return empty list for detection-only mode
        
        print(f"Found {len(root_images)} reference images in root directory:")
        for i, img_path in enumerate(root_images, 1):
            print(f"{i}. {img_path.name}")
        
        return root_images

def main():
    print("Similarity Detection System")
    print("="*50)
    
    # Load YOLO model
    model_files = []
    models_dir = Path("models")
    if models_dir.exists():
        model_files = list(models_dir.glob("*.pt"))
    
    if not model_files:
        print("No YOLO models found in models directory!")
        print("Please run the main detection script first to download models.")
        return
    
    print("Available models:")
    for i, model_path in enumerate(model_files, 1):
        size = model_path.stat().st_size / (1024*1024)
        print(f"{i}. {model_path.name} ({size:.1f}MB)")
    
    while True:
        try:
            choice = input(f"\nSelect model (1-{len(model_files)}): ").strip()
            if choice.isdigit() and 1 <= int(choice) <= len(model_files):
                selected_model = model_files[int(choice) - 1]
                break
            else:
                print("Invalid choice.")
        except KeyboardInterrupt:
            return
    
    # Check GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    # Initialize similarity detector
    print(f"Loading {selected_model.name}...")
    detector = SimilarityDetector(str(selected_model), device)
    print("✓ Model loaded successfully!")
    
    # Setup reference database
    ref_images = setup_reference_database()
    if ref_images is None:
        return
    
    # Add reference images (if any)
    if ref_images:
        print("\nAdding reference images to database...")
        for img_path in ref_images:
            label = img_path.stem  # Use filename as label
            detector.add_reference(str(img_path), label)
    else:
        print("\nNo reference images to add - running in detection-only mode")
    
    if len(detector.reference_features) == 0:
        if ref_images:  # Had reference images but no objects detected
            print("No reference objects detected! Please check your reference images.")
            print("\nOptions:")
            print("1. Continue anyway (detection only mode - no similarity matching)")
            print("2. Exit and fix reference images")
            
            while True:
                try:
                    choice = input("\nEnter your choice (1-2): ").strip()
                    if choice == '1':
                        print("Running in detection-only mode...")
                        break
                    elif choice == '2':
                        return
                    else:
                        print("Invalid choice. Please enter 1 or 2.")
                except KeyboardInterrupt:
                    return
        else:  # No reference images at all
            print("Running in detection-only mode (no similarity matching)")
            print("The system will detect and track all objects but won't match similarities")
    
    print(f"✓ Reference database ready with {len(detector.reference_features)} objects")
    
    # Detection mode selection
    print("\n" + "="*50)
    print("Choose detection mode:")
    print("1. Live camera detection")
    print("2. Process video file")
    print("3. Process image file")
    print("4. Screen recording detection")
    
    while True:
        try:
            choice = input("\nEnter your choice (1-4): ").strip()
            if choice in ['1', '2', '3', '4']:
                break
            else:
                print("Invalid choice. Please enter 1-4.")
        except KeyboardInterrupt:
            return
    
    # Set similarity threshold
    while True:
        try:
            threshold = input(f"\nSimilarity threshold (0.1-1.0) [default: {detector.similarity_threshold}]: ").strip()
            if not threshold:
                break
            threshold = float(threshold)
            if 0.1 <= threshold <= 1.0:
                detector.similarity_threshold = threshold
                break
            else:
                print("Please enter a value between 0.1 and 1.0")
        except ValueError:
            print("Please enter a valid number")
        except KeyboardInterrupt:
            return
    
    print(f"Similarity threshold set to: {detector.similarity_threshold}")
    
    # Run detection based on choice
    if choice == '1':
        run_live_camera_similarity(detector)
    elif choice == '2':
        run_video_similarity(detector)
    elif choice == '3':
        run_image_similarity(detector)
    elif choice == '4':
        run_screen_similarity(detector)

def run_live_camera_similarity(detector):
    """Run similarity detection on live camera"""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print("\nLive similarity detection started.")
    print("Controls:")
    print("  ESC = Exit")
    print("  SPACE = Pause/Resume")
    print("  L = Toggle self-learning")
    print("Color coding:")
    print("  Green = High similarity (>0.9)")
    print("  Yellow = Medium similarity (>0.8)")
    print("  Orange = Low similarity (>threshold)")
    print(f"Self-learning: {'ON' if detector.learning_enabled else 'OFF'} (threshold: {detector.learning_threshold})")
    
    window_name = "Similarity Detection - Live Camera"
    cv2.namedWindow(window_name)
    
    fps_counter = 0
    fps_start_time = time.time()
    fps = 0.0
    paused = False
    
    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Could not read frame")
                    break
                
                # Find similarities
                similarities = detector.find_similarities(frame)
                
                # Draw results
                annotated_frame = draw_similarity_results(frame, similarities)
                
                # Add FPS and info
                fps_counter += 1
                if fps_counter % 30 == 0:
                    current_time = time.time()
                    fps = 30 / (current_time - fps_start_time)
                    fps_start_time = current_time
                
                cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.putText(annotated_frame, f"Matches: {len(similarities)}", (10, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(annotated_frame, f"Threshold: {detector.similarity_threshold:.2f}", (10, 110), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow(window_name, annotated_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == 32:  # SPACE
                paused = not paused
                print(f"{'Paused' if paused else 'Resumed'}")
            elif key == ord('l') or key == ord('L'):  # L key
                detector.toggle_learning()
    
    finally:
        cap.release()
        cv2.destroyAllWindows()

def run_video_similarity(detector):
    """Run similarity detection on video file"""
    # Get video file
    video_path = input("Enter video file path: ").strip().strip('"')
    if not os.path.exists(video_path):
        print("Video file not found!")
        return
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video file")
        return
    
    print(f"\nProcessing video: {video_path}")
    print("Press ESC to exit, SPACE to pause/resume")
    
    window_name = "Similarity Detection - Video"
    cv2.namedWindow(window_name)
    
    paused = False
    
    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("End of video reached")
                    break
                
                # Find similarities
                similarities = detector.find_similarities(frame)
                
                # Draw results
                annotated_frame = draw_similarity_results(frame, similarities)
                
                # Add info
                cv2.putText(annotated_frame, f"Matches: {len(similarities)}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow(window_name, annotated_frame)
            
            key = cv2.waitKey(30) & 0xFF
            if key == 27:  # ESC
                break
            elif key == 32:  # SPACE
                paused = not paused
    
    finally:
        cap.release()
        cv2.destroyAllWindows()

def run_image_similarity(detector):
    """Run similarity detection on image file"""
    # Get image file
    image_path = input("Enter image file path: ").strip().strip('"')
    if not os.path.exists(image_path):
        print("Image file not found!")
        return
    
    frame = cv2.imread(image_path)
    if frame is None:
        print("Error: Could not load image")
        return
    
    print(f"\nProcessing image: {image_path}")
    
    # Find similarities
    similarities = detector.find_similarities(frame)
    
    # Draw results
    annotated_frame = draw_similarity_results(frame, similarities)
    
    # Add info
    cv2.putText(annotated_frame, f"Matches: {len(similarities)}", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    print(f"Found {len(similarities)} similar objects")
    for i, sim in enumerate(similarities):
        print(f"{i+1}. {sim['class']} - Similarity: {sim['similarity']:.3f} - Match: {sim['match_label']}")
    
    window_name = "Similarity Detection - Image"
    cv2.namedWindow(window_name)
    cv2.imshow(window_name, annotated_frame)
    
    print("Press any key to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def run_screen_similarity(detector):
    """Run similarity detection on screen recording"""
    with mss.mss() as sct:
        monitors = sct.monitors
        
        print("\nAvailable screens:")
        for i, monitor in enumerate(monitors):
            if i == 0:
                print(f"0. All screens combined")
            else:
                print(f"{i}. Screen {i} - {monitor['width']}x{monitor['height']} at ({monitor['left']}, {monitor['top']})")
        
        while True:
            try:
                choice = int(input(f"\nSelect screen (0-{len(monitors)-1}): "))
                if 0 <= choice < len(monitors):
                    selected_monitor = monitors[choice]
                    break
                else:
                    print("Invalid choice.")
            except ValueError:
                print("Please enter a valid number.")
            except KeyboardInterrupt:
                return
        
        print(f"\nScreen similarity detection started.")
        print("Controls:")
        print("  ESC = Exit")
        print("  L = Toggle self-learning")
        print(f"Recording screen: {selected_monitor['width']}x{selected_monitor['height']}")
        print(f"Self-learning: {'ON' if detector.learning_enabled else 'OFF'} (threshold: {detector.learning_threshold})")
        
        window_name = "Similarity Detection - Screen"
        cv2.namedWindow(window_name)
        
        fps_counter = 0
        fps_start_time = time.time()
        fps = 0.0
        
        try:
            while True:
                # Capture screen
                screenshot = sct.grab(selected_monitor)
                frame = np.array(screenshot)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                
                # Find similarities
                similarities = detector.find_similarities(frame)
                
                # Draw results
                annotated_frame = draw_similarity_results(frame, similarities)
                
                # Resize if too large
                height, width = annotated_frame.shape[:2]
                if width > 1920 or height > 1080:
                    scale = min(1920/width, 1080/height)
                    new_width = int(width * scale)
                    new_height = int(height * scale)
                    annotated_frame = cv2.resize(annotated_frame, (new_width, new_height))
                
                # Add FPS and info
                fps_counter += 1
                if fps_counter % 30 == 0:
                    current_time = time.time()
                    fps = 30 / (current_time - fps_start_time)
                    fps_start_time = current_time
                
                cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.putText(annotated_frame, f"Matches: {len(similarities)}", (10, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                cv2.imshow(window_name, annotated_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    break
                elif key == ord('l') or key == ord('L'):  # L key
                    detector.toggle_learning()
        
        finally:
            cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
