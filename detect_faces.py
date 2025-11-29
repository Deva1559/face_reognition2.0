"""
Real-time Face Detection and Recognition
This script uses the webcam to detect and identify people from the trained dataset.
"""

from deepface import DeepFace
import cv2
import pickle
import numpy as np
from pathlib import Path

def load_known_faces():
    """Load the trained face encodings from pickle file."""
    encodings_file = Path("face_encodings.pkl")
    
    if not encodings_file.exists():
        print("Error: face_encodings.pkl not found!")
        print("Please run train_model.py first to create the encodings.")
        return None, None
    
    print("Loading face encodings...")
    with open(encodings_file, "rb") as f:
        data = pickle.load(f)
    
    print(f"Loaded {len(data['encodings'])} face encodings")
    print(f"Known people: {set(data['names'])}")
    
    return data["encodings"], data["names"]

def cosine_similarity(embedding1, embedding2):
    """Calculate cosine similarity between two embeddings."""
    embedding1 = np.array(embedding1)
    embedding2 = np.array(embedding2)
    return np.dot(embedding1, embedding2) / (np.linalg.norm(embedding1) * np.linalg.norm(embedding2))

def find_best_match_voting(current_embedding, known_encodings, known_names, top_k=5):
    """
    Find the best match using voting from top K similar faces.
    This improves accuracy by considering multiple matches.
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

def recognize_faces_live():
    """
    Capture video from webcam and perform real-time face recognition.
    """
    # Load known faces
    known_encodings, known_names = load_known_faces()
    
    if known_encodings is None:
        return
    
    # Initialize webcam
    print("\nInitializing webcam...")
    video_capture = cv2.VideoCapture(0)
    
    if not video_capture.isOpened():
        print("Error: Could not open webcam!")
        return
    
    print("Webcam initialized successfully!")
    print("\nStarting face recognition...")
    print("Press 'q' to quit")
    print("-" * 50)
    
    # Load face detector
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    # Variables for processing
    frame_count = 0
    recognized_faces = []
    
    while True:
        # Capture frame-by-frame
        ret, frame = video_capture.read()
        
        if not ret:
            print("Error: Failed to capture frame")
            break
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        # Process every 8th frame for recognition (performance optimization)
        if frame_count % 8 == 0:
            recognized_faces = []
            
            for (x, y, w, h) in faces:
                try:
                    # Add padding around face for better recognition
                    padding = int(h * 0.2)
                    y1 = max(0, y - padding)
                    y2 = min(frame.shape[0], y + h + padding)
                    x1 = max(0, x - padding)
                    x2 = min(frame.shape[1], x + w + padding)
                    
                    # Extract face ROI with padding
                    face_roi = frame[y1:y2, x1:x2]
                    
                    # Preprocess: enhance contrast
                    face_roi = cv2.convertScaleAbs(face_roi, alpha=1.2, beta=10)
                    
                    # Get embedding for the detected face
                    embedding_objs = DeepFace.represent(
                        img_path=face_roi,
                        model_name="Facenet512",  # Using same model as training
                        enforce_detection=False
                    )
                    
                    if len(embedding_objs) > 0:
                        current_embedding = embedding_objs[0]["embedding"]
                        
                        # Use voting-based matching for better accuracy
                        best_match_name, confidence = find_best_match_voting(
                            current_embedding, 
                            known_encodings, 
                            known_names,
                            top_k=10  # Consider top 10 matches
                        )
                        
                        # Threshold for recognition (stricter threshold)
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
                color = (0, 0, 255)  # Red for unknown
                label = "Unknown"
            else:
                color = (0, 255, 0)  # Green for known person
                label = f"{name} ({confidence:.1f}%)"
            
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            # Draw label background
            cv2.rectangle(frame, (x, y+h), (x+w, y+h+30), color, cv2.FILLED)
            
            # Draw label text
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, label, (x + 6, y+h+20), font, 0.5, (255, 255, 255), 1)
        
        # Display instructions
        cv2.putText(frame, "Press 'q' to quit", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display the resulting frame
        cv2.imshow('Face Recognition -  Project', frame)
        
        frame_count += 1
        
        # Quit on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nQuitting...")
            break
    
    # Release resources
    video_capture.release()
    cv2.destroyAllWindows()
    print("Webcam released. Goodbye!")

if __name__ == "__main__":
    recognize_faces_live()
