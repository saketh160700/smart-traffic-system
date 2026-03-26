# detector.py
from ultralytics import YOLO
import cv2
import numpy as np
import math

class SimpleTracker:
    def __init__(self, distance_threshold=70, max_frames_to_skip=15):
        self.tracks = {} 
        self.next_id = 1
        self.distance_threshold = distance_threshold
        self.max_frames_to_skip = max_frames_to_skip

    def update(self, bboxes, classes):
        assigned_ids = []
        if len(bboxes) == 0:
            for tid in list(self.tracks.keys()):
                self.tracks[tid]['frames_missing'] += 1
                if self.tracks[tid]['frames_missing'] > self.max_frames_to_skip:
                    del self.tracks[tid]
            return []

        input_centroids = []
        for box in bboxes:
            cx = (box[0] + box[2]) / 2.0
            cy = (box[1] + box[3]) / 2.0
            input_centroids.append((cx, cy))
            
        used_tracks = set()
        
        for i, (icx, icy) in enumerate(input_centroids):
            best_track_id = None
            best_dist = self.distance_threshold
            
            for tid, tdata in self.tracks.items():
                if tid in used_tracks: continue
                tcx, tcy = tdata['centroid']
                dist = math.hypot(icx - tcx, icy - tcy)
                if dist < best_dist and tdata['class'] == classes[i]:
                    best_dist = dist
                    best_track_id = tid
            
            if best_track_id is not None:
                self.tracks[best_track_id]['centroid'] = (icx, icy)
                self.tracks[best_track_id]['frames_missing'] = 0
                used_tracks.add(best_track_id)
                assigned_ids.append(best_track_id)
            else:
                self.tracks[self.next_id] = {'centroid': (icx, icy), 'frames_missing': 0, 'class': classes[i]}
                assigned_ids.append(self.next_id)
                self.next_id += 1
                
        for tid in list(self.tracks.keys()):
            if tid not in used_tracks:
                self.tracks[tid]['frames_missing'] += 1
                if self.tracks[tid]['frames_missing'] > self.max_frames_to_skip:
                    del self.tracks[tid]
                    
        return assigned_ids

class TrafficDetector:
    def __init__(self, vehicle_model_path, emergency_model_path):
        """
        Initializes the object detector with TWO YOLO models.
        """
        self.vehicle_model = YOLO(vehicle_model_path)
        self.emergency_model = YOLO(emergency_model_path)

        # Create isolated trackers for each lane to prevent threading collision
        self.lane_trackers = {1: SimpleTracker(), 2: SimpleTracker(), 3: SimpleTracker(), 4: SimpleTracker()}

        # --- Vehicle Model Config (COCO base) ---
        self.vehicle_model.classes_to_detect = [2, 3, 5, 7] # car, motorcycle, bus, truck
        self.vehicle_class_names = {
            2: 'Car',
            3: 'Motorcycle',
            5: 'Bus',
            7: 'Truck'
        }
        
        # --- Emergency Model Config (Custom) ---
        self.emergency_model.classes_to_detect = [0] # 'emergency_vehicle'
        self.emergency_class_names = {
            0: 'Emergency' # Shortened for display label
        }
        
        self.emergency_threshold = 0.65 # Increased threshold to reduce false positives

        # --- Plotting Config ---
        all_names = list(self.vehicle_class_names.values()) + list(self.emergency_class_names.values())
        self.colors = np.random.uniform(0, 255, size=(len(all_names), 3))
        self.class_name_to_color_index = {name: i for i, name in enumerate(all_names)}

        print("Vehicle and Emergency models loaded successfully.")

    def yolo2bbox(self, bboxes):
        """Converts YOLO format to [xmin, ymin, xmax, ymax]"""
        xmin, ymin = bboxes[0] - bboxes[2] / 2, bboxes[1] - bboxes[3] / 2
        xmax, ymax = bboxes[0] + bboxes[2] / 2, bboxes[1] + bboxes[3] / 2
        return xmin, ymin, xmax, ymax

    def plot_box(self, image, bboxes, labels, confs):
        """Draws boxes and labels on the image."""
        h, w, _ = image.shape
        for box_num, box in enumerate(bboxes):
            x1, y1, x2, y2 = self.yolo2bbox(box)
            xmin, ymin, xmax, ymax = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
            
            class_name = labels[box_num]
            
            # Use raw class name for color lookup and display
            color = self.colors[self.class_name_to_color_index[class_name]]

            cv2.rectangle(image, (xmin, ymin), (xmax, ymax), color=color, thickness=2)

            font_scale = min(1, max(3, int(w / 500)))
            font_thickness = min(2, max(10, int(w / 50)))
            
            # Only display the class name, no confidence or ID
            cv2.putText(image, class_name, (xmin + 1, ymin - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness)
        return image
    
    def process_frame(self, frame, lane_id=1):
        """
        Processes a frame and returns detailed counts and emergency status.
        :return: A tuple containing:
                 - bboxes_to_plot: List of boxes.
                 - labels_to_plot: List of labels.
                 - confs_to_plot: List of confidences.
                 - emergency_detected: Boolean (True if emergency vehicle high conf).
                 - detailed_counts: Dict of vehicle counts {'Car': X, 'Bus': Y, ...}
        """
        
        # --- FPS OPTIMIZATION: Shrink inference resolution ---
        # Resize to 320x180 to significantly speed up inference (4x fewer pixels)
        # Because we extract boxes as relative percentages (0.0 to 1.0), 
        # the smaller visual size does not affect the final high-res plotting! 
        inference_frame = cv2.resize(frame, (320, 180))
            
        bboxes_to_plot = []
        labels_to_plot = []
        confs_to_plot = []
        
        # This dictionary will hold the counts for THIS frame
        detailed_counts = {'Car': 0, 'Bus': 0, 'Truck': 0, 'Motorcycle': 0, 'Emergency': 0}
        emergency_detected = False
        
        # Note: We must use the INFERENCE frame dimensions to calculate relative box size!
        frame_height, frame_width = inference_frame.shape[:2]

        # 1. Run detection for standard vehicles
        vehicle_results = self.vehicle_model(
            inference_frame, 
            classes=self.vehicle_model.classes_to_detect, 
            verbose=False
        )
        
        for det in vehicle_results[0].boxes:
            cls = int(det.cls[0].item())
            class_name = self.vehicle_class_names[cls]
            detailed_counts[class_name] += 1
            
            xywh = det.xywh[0].cpu().numpy()
            bboxes_to_plot.append([
                xywh[0] / frame_width, xywh[1] / frame_height,
                xywh[2] / frame_width, xywh[3] / frame_height
            ])
            labels_to_plot.append(class_name)
            confs_to_plot.append(det.conf[0].item())

        # 2. Run detection for emergency vehicles (police, fire, ambulance)
        emergency_results = self.emergency_model(
            inference_frame, 
            classes=self.emergency_model.classes_to_detect, 
            verbose=False
        )
        
        for det in emergency_results[0].boxes:
            conf = det.conf[0].item() # Get the confidence score
            xywh = det.xywh[0].cpu().numpy()
            
            # Calculate the relative area of the bounding box
            box_width, box_height = xywh[2] / frame_width, xywh[3] / frame_height
            box_area = box_width * box_height
            
            # Apply Strict Filtering:
            # 1. Must pass higher confidence threshold
            # 2. Must be significantly large (ambulances are big) - eliminates distant misclassified cars
            # 3. Must have a reasonable aspect ratio (not too skinny/flat)
            if conf >= self.emergency_threshold and box_area > 0.05:
                # Aspect ratio check (width / height)
                aspect_ratio = box_width / box_height
                if 0.5 < aspect_ratio < 2.5: 
                    emergency_detected = True
                    detailed_counts['Emergency'] += 1
                    
                    cls = int(det.cls[0].item())
                    class_name = self.emergency_class_names[cls]
                    bboxes_to_plot.append([box_width, box_height, box_width, box_height]) # This is incorrect, fixing it below
                    bboxes_to_plot[-1] = [
                        xywh[0] / frame_width, xywh[1] / frame_height,
                        xywh[2] / frame_width, xywh[3] / frame_height
                    ]
                    labels_to_plot.append(class_name)
                    confs_to_plot.append(conf)
                
        # Update tracking (Implicitly used to eliminate flicker for the logic, but we don't need to append the ID to the visible label)
        tracker = self.lane_trackers.get(lane_id, self.lane_trackers[1])
        assigned_ids = tracker.update(bboxes_to_plot, labels_to_plot)

        # We no longer plot here, we return the raw boxes to be plotted on live frames
        return bboxes_to_plot, labels_to_plot, confs_to_plot, emergency_detected, detailed_counts