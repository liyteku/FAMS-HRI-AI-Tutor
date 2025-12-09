import cv2
import time
import os
from dotenv import load_dotenv
from detectors.face_detector import FaceDetector
from logic.tutor_brain import TutorBrain
from logic.content_manager import ContentManager
from logic.session_manager import SessionManager
from logic.gemini_client import GeminiClient

def main():
    # Load environment variables
    load_dotenv()
    
    # Get API KEY
    api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key:
        print("\n" + "!"*50)
        print("WARNING: GEMINI_API_KEY not found in .env")
        print("!"*50)
        api_key = input("Please enter your Gemini API Key (or press Enter to skip AI Report): ").strip()
        
    if not api_key:
        print("No API Key provided. AI Reporting will be DISABLED.\n")
        api_key = None
    else:
        print("API Key loaded successfully.\n")

    cap = cv2.VideoCapture(0)
    detector = FaceDetector()
    brain = TutorBrain()
    
    # Load content from text file
    content_mgr = ContentManager("lesson.txt")
    session_mgr = SessionManager(content_mgr)
    gemini = GeminiClient(api_key)
    
    p_time = 0
    
    print("Starting camera feed... Press 's' to START session, 'q' to QUIT.")
    
    session_started = False

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue

        # Process the image
        results = detector.process(image)
        
        # Draw landmarks
        detector.draw_landmarks(image, results)
        
        # Get head pose
        pitch, yaw, roll = detector.get_head_pose(image, results)
        
        # Get mouth ratio
        mouth_ratio = detector.get_mouth_ratio(image, results)
        
        # Get brow ratio (Legacy, but keeping for debug if needed, or remove)
        brow_ratio = detector.get_brow_ratio(image, results)
        
        # Get Brow-Eye Distance (New Calibration Logic)
        brow_eye_dist = detector.get_brow_eye_distance(image, results)
        
        # Update Brain
        state = brain.update(pitch, yaw, roll, mouth_ratio, brow_ratio, brow_eye_dist)
        
        # Update Session
        session_status, current_content = session_mgr.update(state)
        
        # Display Info
        if pitch is not None:
            cv2.putText(image, f"Pitch: {int(pitch)}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        if mouth_ratio is not None:
             cv2.putText(image, f"Mouth: {mouth_ratio:.2f}", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
             
        if brow_eye_dist is not None:
             cv2.putText(image, f"Brow-Eye: {brow_eye_dist:.3f}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
            
        # Display Content & Status
        
        # Display Content & Status
        if session_started:
            if session_status == "PAUSED":
                cv2.putText(image, "PAUSED - FOCUS REQUIRED", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                # Check if user is back to neutral/understanding to resume?
                # For simplicity, let's auto-resume if state becomes UNDERSTANDING or NEUTRAL
                if state in ["NEUTRAL", "UNDERSTANDING"]:
                    session_mgr.resume_session()
       
        # Display State (Big Text)
        color = (0, 255, 0)
        if "CALIBRATING" in state:
            color = (0, 255, 255) # Yellow
        elif "WAITING" in state:
             color = (128, 128, 128) # Gray
        elif "CONFUSED" in state:
            color = (0, 0, 255) # Red
        elif "DISTRACTED" in state:
            color = (0, 165, 255) # Orange
        elif "SURPRISE" in state:
            color = (255, 0, 255) # Magenta
        elif "WANT_TO_SPEAK" in state:
            color = (255, 255, 0) # Cyan
            
        cv2.putText(image, f"State: {state}", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

        # Display Content (Subtitles) - Ensure visibility
        if session_started and current_content:
             # Text with background outline for better visibility
             cv2.putText(image, f"{current_content}", (20, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4) # Outline
             cv2.putText(image, f"{current_content}", (20, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2) # Text

        # UI Prompts (Instructions)
        if not session_started:
            if "CALIBRATING" in state:
                 cv2.putText(image, "Keep Face Neutral...", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            elif "CALIBRATION_DONE" in state or brain.calibration_complete:
                 cv2.putText(image, "Calibration Complete. Press 's' to Start", (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                 cv2.putText(image, "Press 'c' to Calibrate", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        
        # Progress Bar (Top Right)
        if session_started:
            progress = session_mgr.get_progress()
            cv2.putText(image, f"Progress: {int(progress)}%", (image.shape[1] - 220, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow('AI Tutor', image)
        
        key = cv2.waitKey(5) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
             if not session_started:
                 brain.start_calibration()
        elif key == ord('s'):
            # Only allow start if Calibration is DONE
            if brain.calibration_complete:
                if not session_started:
                    session_mgr.start_session()
                    session_started = True
            else:
                print("Press 'c' to Calibrate first!")
            
    cap.release()
    cv2.destroyAllWindows()
    
    if session_started:
        print("Generating Report...")
        logs = session_mgr.get_logs()
        report = gemini.generate_report(logs)
        print("\n" + "="*30)
        print("AI TUTOR REPORT")
        print("="*30)
        print(report)
        print("="*30)

if __name__ == "__main__":
    main()
