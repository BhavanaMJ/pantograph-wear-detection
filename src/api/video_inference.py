import cv2
import torch
import numpy as np
from PIL import Image
from src.api.inference import PantographClassifier
import tempfile
import os

def process_video(video_path, classifier: PantographClassifier, frame_interval=30):
    """
    Processes a video file, extracting frames at the specified interval,
    running them through the classifier, and returning a timeline of health statuses.
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video file {video_path}")
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or np.isnan(fps):
        fps = 30.0 # Default fallback
        
    results = []
    frame_count = 0
    
    # We will process in batches to maximize GPU utilization
    batch_frames = []
    batch_timestamps = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_count % frame_interval == 0:
            # Convert OpenCV BGR to RGB PIL Image
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            
            timestamp_sec = frame_count / fps
            
            batch_frames.append(img)
            batch_timestamps.append(timestamp_sec)
            
            # Process in batches of 4 (VRAM constraint)
            if len(batch_frames) >= 4:
                _process_batch(classifier, batch_frames, batch_timestamps, results)
                batch_frames = []
                batch_timestamps = []
                
        frame_count += 1
        
    # Process any remaining frames
    if len(batch_frames) > 0:
        _process_batch(classifier, batch_frames, batch_timestamps, results)
        
    cap.release()
    
    # Aggregate results for a summary
    summary = _generate_summary(results)
    
    return {
        "timeline": results,
        "summary": summary
    }

def _process_batch(classifier, images, timestamps, results_list):
    """Helper to process a batch of PIL images through the classifier"""
    tensors = [classifier.transform(img) for img in images]
    batch_tensor = torch.stack(tensors).to(classifier.device)
    
    with torch.no_grad():
        outputs = classifier.model(batch_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confs, preds = torch.max(probabilities, 1)
        
    for i in range(len(preds)):
        class_name = classifier.class_names[preds[i].item()]
        results_list.append({
            'timestamp_sec': round(timestamps[i], 2),
            'class': class_name,
            'confidence': round(confs[i].item(), 3),
            'health_status': classifier.map_health_status(class_name)
        })

def _generate_summary(timeline):
    """Generates an overall summary from the video timeline"""
    if not timeline:
        return {"overall_health": "Unknown", "warning": "No frames processed"}
        
    counts = {"Healthy": 0, "Moderate Wear": 0, "Severe Wear/Inspection Required": 0}
    for res in timeline:
        counts[res['health_status']] += 1
        
    # If ANY frame shows severe wear, the overall status should probably flag it
    if counts["Severe Wear/Inspection Required"] > 0:
        overall = "Severe Wear/Inspection Required"
    elif counts["Moderate Wear"] > len(timeline) * 0.2: # more than 20% frames show moderate
        overall = "Moderate Wear"
    else:
        overall = "Healthy"
        
    return {
        "overall_health": overall,
        "frame_breakdown": counts
    }
