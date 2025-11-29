"""
Simple script to add a new person to the face recognition system
This runs independently to avoid threading issues with the web server
"""

import cv2
import os
from pathlib import Path
import shutil

def add_new_person():
    """Interactive script to add a new person."""
    print("\n" + "="*60)
    print("  ADD NEW PERSON TO FACE RECOGNITION SYSTEM")
    print("="*60 + "\n")
    
    # Get person name
    while True:
        person_name = input("Enter the person's name: ").strip()
        if person_name:
            break
        print("❌ Name cannot be empty. Please try again.\n")
    
    # Create folder
    dataset_path = Path("dataset")
    person_folder = dataset_path / person_name
    
    if person_folder.exists():
        print(f"\n⚠️  Folder for '{person_name}' already exists.")
        choice = input("Add more images to this person? (y/n): ").strip().lower()
        if choice != 'y':
            print("Cancelled.")
            return
    else:
        person_folder.mkdir(parents=True, exist_ok=True)
        print(f"\n✅ Created folder: {person_folder}")
    
    # Count existing images
    existing_images = len(list(person_folder.glob('*.jpg')))
    print(f"📊 Existing images: {existing_images}")
    
    # Capture images from webcam
    print("\n📸 CAPTURE IMAGES FROM WEBCAM")
    print("-" * 60)
    print("Instructions:")
    print("  • Press SPACE to capture an image")
    print("  • Press Q to quit and finish")
    print("  • Capture 5-10 images from different angles")
    print("-" * 60)
    
    input("\nPress ENTER to start the camera...")
    
    # Initialize camera
    camera = cv2.VideoCapture(0)
    
    if not camera.isOpened():
        print("❌ Error: Could not open webcam!")
        return
    
    captured_count = 0
    image_number = existing_images + 1
    
    print("\n🎥 Camera active! Follow the instructions above.\n")
    
    while True:
        ret, frame = camera.read()
        if not ret:
            print("❌ Error reading from camera")
            break
        
        # Display instructions on frame
        cv2.putText(frame, "Press SPACE to capture | Q to quit", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Captured: {captured_count}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Show frame
        cv2.imshow('Capture Images - Face Recognition', frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord(' '):  # Space bar - capture
            filename = f"{person_name}_{image_number}.jpg"
            filepath = person_folder / filename
            cv2.imwrite(str(filepath), frame)
            print(f"  ✅ Captured: {filename}")
            captured_count += 1
            image_number += 1
            
        elif key == ord('q') or key == ord('Q'):  # Q - quit
            break
    
    camera.release()
    cv2.destroyAllWindows()
    
    print(f"\n{'='*60}")
    print(f"  CAPTURE COMPLETE!")
    print(f"{'='*60}")
    print(f"📸 Images captured: {captured_count}")
    print(f"📁 Total images for {person_name}: {existing_images + captured_count}")
    print(f"💾 Saved to: {person_folder}")
    print(f"{'='*60}\n")
    
    if captured_count > 0:
        print("🚀 Next Steps:")
        print(f"  1. Stop the web server (Ctrl+C)")
        print(f"  2. Run: python train_model.py")
        print(f"  3. Restart web server: python app.py")
        print(f"  4. Test recognition on the website!\n")
        
        choice = input("Train the model now? (y/n): ").strip().lower()
        if choice == 'y':
            print("\n" + "="*60)
            print("  TRAINING MODEL")
            print("="*60 + "\n")
            
            # Import and run training
            import sys
            sys.path.append(str(Path(__file__).parent))
            from train_model import train_face_recognition_model
            
            train_face_recognition_model()
            
            print("\n✅ Training complete! You can now use the web interface.")
            print("   If the server is running, it will load the new model automatically.\n")
    else:
        print("⚠️  No images captured. Person not added.\n")

if __name__ == "__main__":
    try:
        add_new_person()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user. Exiting...\n")
    except Exception as e:
        print(f"\n❌ Error: {e}\n")
