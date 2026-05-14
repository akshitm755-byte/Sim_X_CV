import cv2
import numpy as np
import json
from datetime import datetime

# --- Placeholders for real-world functionality ---
def get_3d_coordinates_from_2d(bbox, camera_pose):
    """
    Mocks the VIO and geo-conversion process to get 3D coordinates.
    Args:
        bbox (list): [x_min, y_min, x_max, y_max] from the detected object.
        camera_pose (dict): Dictionary with 'latitude', 'longitude', 'altitude'.
    Returns:
        list: [lat, lon, z] for the object's estimated position.
    """
    _, y_center, _, _ = bbox
    simulated_depth = 100 - (y_center / 720) * 50
    lat = camera_pose['latitude'] + (bbox[0] / 100000)
    lon = camera_pose['longitude'] + (bbox[1] / 100000)
    return [lat, lon, simulated_depth]

# --- Object Tracking (Simplified Logic) ---
class SimpleTracker:
    def __init__(self):
        self.next_id = 0
        self.tracked_objects = {}

    def update(self, detections, timestamp):
        assigned_detections = []
        if not self.tracked_objects:
            for det in detections:
                det['track_id'] = self.next_id
                det['timestamp'] = timestamp # Added timestamp here
                self.tracked_objects[self.next_id] = det
                self.next_id += 1
                assigned_detections.append(det)
        else:
            for det in detections:
                is_reidentified = False
                for obj_id, obj_data in self.tracked_objects.items():
                    iou = self.calculate_iou(det['bbox'], obj_data['bbox'])
                    if iou > 0.5:
                        det['track_id'] = obj_id
                        det['timestamp'] = timestamp # Added timestamp here
                        self.tracked_objects[obj_id] = det
                        is_reidentified = True
                        assigned_detections.append(det)
                        break
                if not is_reidentified:
                    det['track_id'] = self.next_id
                    det['timestamp'] = timestamp # Added timestamp here
                    self.tracked_objects[self.next_id] = det
                    self.next_id += 1
                    assigned_detections.append(det)
        return assigned_detections

    def calculate_iou(self, box1, box2):
        x_min_1, y_min_1, x_max_1, y_max_1 = box1
        x_min_2, y_min_2, x_max_2, y_max_2 = box2
        x_min_intersect = max(x_min_1, x_min_2)
        y_min_intersect = max(y_min_1, y_min_2)
        x_max_intersect = min(x_max_1, x_max_2)
        y_max_intersect = min(y_max_1, y_max_2)
        intersection_area = max(0, x_max_intersect - x_min_intersect) * max(0, y_max_intersect - y_min_intersect)
        box1_area = (x_max_1 - x_min_1) * (y_max_1 - y_min_1)
        box2_area = (x_max_2 - x_min_2) * (y_max_2 - y_min_2)
        union_area = box1_area + box2_area - intersection_area
        return intersection_area / union_area if union_area > 0 else 0

def create_json_output(tracked_data, camera_pose, output_filename):
    """
    Formats the processed data into a JSON file.
    Args:
        tracked_data (list): List of dictionaries with tracked object info.
        camera_pose (dict): Dictionary with 'latitude', 'longitude', 'altitude'.
        output_filename (str): The name of the JSON file to save.
    """
    json_output = {
        "timestamp_generated": datetime.now().isoformat(),
        "camera_pose": camera_pose,
        "detections": []
    }
    
    for obj in tracked_data:
        json_output['detections'].append({
            "track_id": obj['track_id'],
            "delay_obj": obj['class_name'],
            "timestamp": obj['timestamp'], # Added timestamp here
            "location": get_3d_coordinates_from_2d(obj['bbox'], camera_pose),
            "confidence": obj['confidence']
        })
        
    with open(output_filename, 'w') as f:
        json.dump(json_output, f, indent=4)
        print(f"JSON output saved to {output_filename}")