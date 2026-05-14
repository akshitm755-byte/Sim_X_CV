import cv2
import os
import numpy as np
from ultralytics import YOLO
from utils import SimpleTracker, create_json_output

# --- CONFIGURATION ---
MODEL_PATH = 'yolov8n.pt'
VIDEO_PATH = r"C:\Users\Sarode\Desktop\sih\WhatsApp Video 2025-09-18 at 21.36.07_553fc590.mp4"
OUTPUT_JSON_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "road_data.json")

# MOCK GPS and IMU data for the prototype
MOCK_CAMERA_POSE = {
    'latitude': 18.5204,
    'longitude': 73.8567,
    'altitude': 560
}

# --- MAIN EXECUTION SCRIPT ---
def run_pipeline():
    """
    Runs the full Phase 1 pipeline from video input to JSON output.
    """
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("Error: Could not open video file.")
        return

    tracker = SimpleTracker()
    all_tracked_data = []

    print("Running pipeline. Processing video frames...")
    
    # Get video properties for accurate timestamping
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Calculate timestamp for the current frame
        frame_timestamp = round(frame_count / fps, 2)
        frame_count += 1

        results = model(frame, verbose=False, conf=0.5)
        detections = []
        for result in results:
            for box in result.boxes:
                x_min, y_min, x_max, y_max = [int(v) for v in box.xyxy[0]]
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = model.names[class_id]
                
                if class_name in ['car', 'truck', 'bus', 'motorcycle', 'person']:
                    detections.append({
                        'bbox': [x_min, y_min, x_max, y_max],
                        'class_name': class_name,
                        'confidence': confidence
                    })

        tracked_objects = tracker.update(detections, frame_timestamp)
        all_tracked_data.extend(tracked_objects)

        for obj in tracked_objects:
            x1, y1, x2, y2 = obj['bbox']
            label = f"ID:{obj['track_id']} {obj['class_name']}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            # Display the timestamp on the frame itself
            cv2.putText(frame, f"Time: {frame_timestamp:.2f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow('Pipeline', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    
    print("\nProcessing complete. Generating final JSON output...")
    create_json_output(all_tracked_data, MOCK_CAMERA_POSE, OUTPUT_JSON_FILE)
    print("Pipeline finished successfully.")

if __name__ == "__main__":
    run_pipeline()