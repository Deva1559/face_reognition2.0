"""
Flask Web Application for Face Recognition
Real-time face recognition with webcam streaming to web browser
"""

from flask import Flask, render_template, Response, jsonify
from deepface import DeepFace
import cv2
import pickle
import numpy as np
from pathlib import Path
import json

app = Flask(__name__)

# Global variables
known_encodings = []
known_names = []
face_cascade = None
recognition_active = True

def load_known_faces():
    """Load the trained face encodings from pickle file."""
    global known_encodings, known_names
    
    encodings_file = Path("face_encodings.pkl")
    
    if not encodings_file.exists():
        print("Error: face_encodings.pkl not found!")
        return False
    
    print("Loading face encodings...")
    with open(encodings_file, "rb") as f:
        data = pickle.load(f)
    
    known_encodings = data["encodings"]
    known_names = data["names"]
    
    print(f"Loaded {len(known_encodings)} face encodings")
    print(f"Known people: {set(known_names)}")
    
    return True

def cosine_similarity(embedding1, embedding2):
    """Calculate cosine similarity between two embeddings."""
    embedding1 = np.array(embedding1)
    embedding2 = np.array(embedding2)
    return np.dot(embedding1, embedding2) / (np.linalg.norm(embedding1) * np.linalg.norm(embedding2))

def find_best_match_voting(current_embedding, top_k=10):
    """
    Find the best match using voting from top K similar faces.
    """
    similarities = []
    
    for known_embedding, known_name in zip(known_encodings, known_names):
        similarity = cosine_similarity(current_embedding, known_embedding)
        similarities.append((similarity, known_name))
    
    # Sort by similarity (highest first)
    similarities.sort(reverse=True, key=lambda x: x[0])
    
    # Get top K matches
    top_matches = similarities[:top_k]
    
    # Voting: count occurrences of each name in top K
    vote_counts = {}
    for sim, name in top_matches:
        if sim > 0.4:  # Only count if similarity is above threshold
            vote_counts[name] = vote_counts.get(name, 0) + sim
    
    if not vote_counts:
        return "Unknown", 0
    
    # Get name with highest vote
    best_name = max(vote_counts, key=vote_counts.get)
    best_confidence = vote_counts[best_name] / top_k
    
    return best_name, best_confidence

def generate_frames():
    """Generate video frames with face recognition."""
    global face_cascade
    
    # Initialize camera
    camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # Lower resolution
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_FPS, 30)
    
    # Load face detector
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    frame_count = 0
    recognized_faces = []
    
    while True:
        success, frame = camera.read()
        if not success:
            break
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces every 3rd frame
        if frame_count % 3 == 0:
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        # Process every 15th frame for recognition (reduced from 8)
        if frame_count % 15 == 0 and recognition_active:
            recognized_faces = []
            
            for (x, y, w, h) in faces:
                try:
                    # Add padding around face
                    padding = int(h * 0.2)
                    y1 = max(0, y - padding)
                    y2 = min(frame.shape[0], y + h + padding)
                    x1 = max(0, x - padding)
                    x2 = min(frame.shape[1], x + w + padding)
                    
                    # Extract face ROI
                    face_roi = frame[y1:y2, x1:x2]
                    
                    # Resize face for faster processing (smaller = faster)
                    face_roi = cv2.resize(face_roi, (112, 112))
                    
                    # Enhance contrast
                    face_roi = cv2.convertScaleAbs(face_roi, alpha=1.2, beta=10)
                    
                    # Get embedding
                    embedding_objs = DeepFace.represent(
                        img_path=face_roi,
                        model_name="Facenet512",
                        enforce_detection=False
                    )
                    
                    if len(embedding_objs) > 0:
                        current_embedding = embedding_objs[0]["embedding"]
                        
                        # Find best match
                        best_match_name, confidence = find_best_match_voting(
                            current_embedding, 
                            top_k=10
                        )
                        
                        if confidence > 0.55:
                            recognized_faces.append({
                                'bbox': (x, y, w, h),
                                'name': best_match_name,
                                'confidence': confidence * 100
                            })
                        else:
                            recognized_faces.append({
                                'bbox': (x, y, w, h),
                                'name': 'Unknown',
                                'confidence': 0
                            })
                    else:
                        recognized_faces.append({
                            'bbox': (x, y, w, h),
                            'name': 'Unknown',
                            'confidence': 0
                        })
                except:
                    recognized_faces.append({
                        'bbox': (x, y, w, h),
                        'name': 'Unknown',
                        'confidence': 0
                    })
        
        # Draw results on frame
        for face_info in recognized_faces:
            x, y, w, h = face_info['bbox']
            name = face_info['name']
            confidence = face_info['confidence']
            
            # Choose color based on recognition
            if name == "Unknown":
                color = (0, 0, 255)  # Red
                label = "Unknown"
            else:
                color = (0, 255, 0)  # Green
                label = f"{name} ({confidence:.1f}%)"
            
            # Draw rectangle
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            # Draw label background
            cv2.rectangle(frame, (x, y+h), (x+w, y+h+30), color, cv2.FILLED)
            
            # Draw label text
            cv2.putText(frame, label, (x + 6, y+h+20), 
                       cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
        
        # Add info text
        cv2.putText(frame, f"Faces Detected: {len(faces)}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        frame_count += 1
        
        # Encode frame to JPEG with lower quality for faster streaming
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 60]  # Lower quality = faster
        _, buffer = cv2.imencode('.jpg', frame, encode_param)
        frame = buffer.tobytes()
        
        # Yield frame in byte format
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    
    camera.release()

@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Video streaming route."""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def status():
    """Return system status."""
    flag_file = Path('training_in_progress.txt')
    training_in_progress = flag_file.exists()
    training_person = ''
    
    if training_in_progress:
        try:
            with open(flag_file, 'r') as f:
                training_person = f.read().strip()
        except:
            pass
    
    return jsonify({
        'encodings_loaded': len(known_encodings),
        'known_people': list(set(known_names)),
        'recognition_active': recognition_active,
        'training_in_progress': training_in_progress,
        'training_person': training_person
    })

@app.route('/toggle_recognition')
def toggle_recognition():
    """Toggle face recognition on/off."""
    global recognition_active
    recognition_active = not recognition_active
    return jsonify({'recognition_active': recognition_active})

@app.route('/clear_training_flag', methods=['POST'])
def clear_training_flag():
    """Manually clear stuck training flag file."""
    try:
        flag_file = Path('training_in_progress.txt')
        if flag_file.exists():
            flag_file.unlink()
            return jsonify({
                'success': True,
                'message': 'Training flag cleared successfully!'
            })
        else:
            return jsonify({
                'success': True,
                'message': 'No training flag found (already clear)'
            })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error clearing flag: {str(e)}'
        })

@app.route('/upload', methods=['POST'])
def upload_image():
    """Handle image upload for new person."""
    try:
        from flask import request
        import os
        
        if 'image' not in request.files:
            return jsonify({'success': False, 'message': 'No image file provided'})
        
        file = request.files['image']
        person_name = request.form.get('person_name', '').strip()
        
        if not person_name:
            return jsonify({'success': False, 'message': 'Person name is required'})
        
        if file.filename == '':
            return jsonify({'success': False, 'message': 'No file selected'})
        
        # Create person folder if it doesn't exist
        person_folder = Path('dataset') / person_name
        person_folder.mkdir(parents=True, exist_ok=True)
        
        # Count existing images
        existing_images = len(list(person_folder.glob('*.jpg')))
        
        # Save uploaded image
        filename = f"{person_name}_{existing_images + 1}.jpg"
        filepath = person_folder / filename
        file.save(str(filepath))
        
        return jsonify({
            'success': True, 
            'message': f'Image saved successfully for {person_name}',
            'image_count': existing_images + 1
        })
        
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

@app.route('/train_model', methods=['POST'])
def train_model():
    """Train/retrain the model with current dataset using background subprocess."""
    try:
        from flask import request
        import subprocess
        import sys
        import threading
        
        person_name = request.form.get('person_name', '').strip()
        
        if not person_name:
            return jsonify({
                'success': False,
                'message': 'Person name is required for training.'
            })
        
        # Check if person folder exists
        person_folder = Path('dataset') / person_name
        if not person_folder.exists():
            return jsonify({
                'success': False,
                'message': f'No images found for {person_name}. Please upload images first.'
            })
        
        # Check if training is already in progress
        flag_file = Path('training_in_progress.txt')
        if flag_file.exists():
            # Check if flag file is stale (older than 5 minutes)
            import time
            file_age = time.time() - flag_file.stat().st_mtime
            if file_age > 300:  # 5 minutes in seconds
                # Remove stale flag file
                flag_file.unlink()
                print(f"⚠️ Removed stale training flag file (age: {file_age:.0f}s)")
            else:
                return jsonify({
                    'success': False,
                    'message': 'Training is already in progress. Please wait...'
                })
        
        def run_training():
            """Run training in background thread with real-time output."""
            import sys
            try:
                print(f"\n🚀 Starting background training for: {person_name}", flush=True)
                
                # Create training flag
                with open(flag_file, 'w') as f:
                    f.write(person_name)
                
                print("📝 Flag file created, running train_model.py...", flush=True)
                print("="*60, flush=True)
                
                # Run training script as subprocess with real-time output
                process = subprocess.Popen(
                    [sys.executable, 'train_model.py'],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    cwd=Path(__file__).parent
                )
                
                # Stream output in real-time
                for line in process.stdout:
                    print(line, end='', flush=True)
                
                # Wait for process to complete
                return_code = process.wait()
                
                print("="*60, flush=True)
                print(f"✅ TRAINING COMPLETED (exit code: {return_code})", flush=True)
                print("="*60 + "\n", flush=True)
                
                # Reload face encodings after training
                if return_code == 0:
                    print("📥 Reloading face encodings...", flush=True)
                    load_known_faces()
                    print("✓ Face encodings reloaded successfully!\n", flush=True)
                else:
                    print(f"❌ Training failed with exit code {return_code}\n", flush=True)
                
            except Exception as e:
                print(f"❌ Background training error: {e}", flush=True)
                import traceback
                traceback.print_exc()
            finally:
                # Remove training flag
                if flag_file.exists():
                    print("🧹 Removing training flag file...", flush=True)
                    flag_file.unlink()
                    print("✓ Training flag removed\n", flush=True)
        
        # Start training in background thread
        training_thread = threading.Thread(target=run_training, daemon=True)
        training_thread.start()
        
        return jsonify({
            'success': True,
            'message': f'Training started in background for {person_name}. This will take 30-60 seconds. Check the terminal for progress.',
            'status': 'training_started'
        })
        
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

def train_face_recognition_model_web(person_name=None):
    """
    Train the face recognition model (web version).
    If person_name is provided, only train that person's images.
    Returns True on success, False on failure.
    """
    global known_encodings, known_names
    
    print(f"\n{'='*50}")
    print("Starting training from web interface...")
    print(f"{'='*50}\n")
    
    try:
        from PIL import Image, ImageEnhance
    except ImportError:
        print("Error: PIL/Pillow not installed")
        return False
    
    def augment_image_web(image_path):
        """Apply data augmentation to an image."""
        augmented_images = []
        
        img = cv2.imread(str(image_path))
        if img is None:
            return augmented_images
        
        # Add original
        augmented_images.append(img)
        
        # Flip
        flipped = cv2.flip(img, 1)
        augmented_images.append(flipped)
        
        # Brightness
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        enhancer = ImageEnhance.Brightness(pil_img)
        
        bright_img = enhancer.enhance(1.3)
        augmented_images.append(cv2.cvtColor(np.array(bright_img), cv2.COLOR_RGB2BGR))
        
        dark_img = enhancer.enhance(0.7)
        augmented_images.append(cv2.cvtColor(np.array(dark_img), cv2.COLOR_RGB2BGR))
        
        # Contrast
        enhancer = ImageEnhance.Contrast(pil_img)
        contrast_img = enhancer.enhance(1.3)
        augmented_images.append(cv2.cvtColor(np.array(contrast_img), cv2.COLOR_RGB2BGR))
        
        # Rotations
        height, width = img.shape[:2]
        center = (width // 2, height // 2)
        
        matrix = cv2.getRotationMatrix2D(center, 5, 1.0)
        rotated_5 = cv2.warpAffine(img, matrix, (width, height))
        augmented_images.append(rotated_5)
        
        matrix = cv2.getRotationMatrix2D(center, -5, 1.0)
        rotated_neg5 = cv2.warpAffine(img, matrix, (width, height))
        augmented_images.append(rotated_neg5)
        
        return augmented_images
    
    # Initialize or reload encodings
    new_encodings = []
    new_names = []
    
    dataset_path = Path("dataset")
    person_folders = [f for f in dataset_path.iterdir() if f.is_dir()]
    
    # If person_name specified, only train that person
    if person_name:
        person_folders = [f for f in person_folders if f.name == person_name]
    
    print(f"Training for {len(person_folders)} person(s)...")
    
    for person_folder in person_folders:
        person = person_folder.name
        print(f"\nProcessing: {person}")
        
        image_files = list(person_folder.glob("*.jpg"))
        print(f"  Found {len(image_files)} images")
        
        processed = 0
        
        for idx, image_path in enumerate(image_files):
            if idx % 15 != 0:
                continue
            
            try:
                augmented_imgs = augment_image_web(image_path)
                
                for aug_img in augmented_imgs:
                    try:
                        embedding_objs = DeepFace.represent(
                            img_path=aug_img,
                            model_name="Facenet512",
                            enforce_detection=False
                        )
                        
                        if len(embedding_objs) > 0:
                            embedding = embedding_objs[0]["embedding"]
                            new_encodings.append(embedding)
                            new_names.append(person)
                            processed += 1
                    except:
                        pass
                
                if processed % 10 == 0:
                    print(f"  Processed {processed} augmented images...", end='\r')
            except:
                pass
        
        print(f"  ✓ Completed: {processed} images")
    
    # If training specific person, merge with existing encodings
    if person_name:
        # Remove old encodings for this person
        filtered_encodings = []
        filtered_names = []
        for enc, name in zip(known_encodings, known_names):
            if name != person_name:
                filtered_encodings.append(enc)
                filtered_names.append(name)
        
        # Add new encodings
        known_encodings = filtered_encodings + new_encodings
        known_names = filtered_names + new_names
    else:
        # Full retrain
        known_encodings = new_encodings
        known_names = new_names
    
    # Save to pickle
    try:
        data = {
            "encodings": known_encodings,
            "names": known_names
        }
        
        with open("face_encodings.pkl", "wb") as f:
            pickle.dump(data, f)
        
        print(f"\n{'='*50}")
        print("Training Complete!")
        print(f"Total encodings: {len(known_encodings)}")
        print(f"Known people: {set(known_names)}")
        print(f"{'='*50}\n")
        
        return True
        
    except Exception as e:
        print(f"Error saving encodings: {e}")
        return False

if __name__ == '__main__':
    # Load face encodings
    if load_known_faces():
        print("\nStarting Flask web server...")
        print("Open your browser and go to: http://localhost:5000")
        print("Press Ctrl+C to stop the server\n")
        app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
    else:
        print("Failed to load face encodings. Please run train_model.py first.")
