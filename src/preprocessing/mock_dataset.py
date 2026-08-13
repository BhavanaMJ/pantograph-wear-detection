import os
import cv2
import numpy as np
import random
from pathlib import Path

CLASSES = ["Healthy", "Moderate_Wear", "Severe_Wear", "Broken", "Arc_Damaged"]

def create_synthetic_pantograph(width=640, height=640, wear_class_idx=0):
    # Background (sky-like)
    img = np.ones((height, width, 3), dtype=np.uint8) * 200
    img = cv2.addWeighted(img, 0.7, np.random.randint(0, 255, (height, width, 3), dtype=np.uint8), 0.3, 0)
    
    # Draw pantograph structure
    cv2.line(img, (width//2, height), (width//2, height//2), (100, 100, 100), 20)
    cv2.line(img, (width//2, height//2), (width//4, int(height*0.3)), (100, 100, 100), 15)
    cv2.line(img, (width//2, height//2), (3*width//4, int(height*0.3)), (100, 100, 100), 15)
    
    # Draw carbon strip
    strip_w = 400
    strip_h = 30
    strip_x = width // 2 - strip_w // 2
    strip_y = int(height * 0.3) - strip_h
    
    color = (50, 50, 50)
    
    # Modulate strip based on wear class
    if wear_class_idx == 0: # Healthy
        cv2.rectangle(img, (strip_x, strip_y), (strip_x + strip_w, strip_y + strip_h), color, -1)
    elif wear_class_idx == 1: # Moderate
        cv2.rectangle(img, (strip_x, strip_y), (strip_x + strip_w, strip_y + strip_h), color, -1)
        # Add some wear lines
        for _ in range(5):
            x = random.randint(strip_x, strip_x + strip_w)
            cv2.line(img, (x, strip_y), (x, strip_y + strip_h), (150, 150, 150), 2)
    elif wear_class_idx == 2: # Severe
        cv2.rectangle(img, (strip_x, strip_y), (strip_x + strip_w, strip_y + strip_h), color, -1)
        for _ in range(15):
            x = random.randint(strip_x, strip_x + strip_w)
            y = random.randint(strip_y, strip_y + strip_h)
            cv2.circle(img, (x, y), random.randint(2, 6), (150, 150, 150), -1)
    elif wear_class_idx == 3: # Broken
        cv2.rectangle(img, (strip_x, strip_y), (strip_x + int(strip_w*0.4), strip_y + strip_h), color, -1)
        cv2.rectangle(img, (strip_x + int(strip_w*0.6), strip_y), (strip_x + strip_w, strip_y + strip_h), color, -1)
        # Bounding box still covers the whole original expected area
    elif wear_class_idx == 4: # Arc Damaged
        cv2.rectangle(img, (strip_x, strip_y), (strip_x + strip_w, strip_y + strip_h), color, -1)
        # Burn mark
        burn_x = random.randint(strip_x + 20, strip_x + strip_w - 20)
        cv2.circle(img, (burn_x, strip_y + strip_h//2), 15, (0, 0, 255), -1)
        
    # Calculate YOLO format bbox: x_center, y_center, width, height (normalized)
    bbox_x_center = (strip_x + strip_w / 2.0) / width
    bbox_y_center = (strip_y + strip_h / 2.0) / height
    bbox_w = strip_w / float(width)
    bbox_h = strip_h / float(height)
    
    label = f"{wear_class_idx} {bbox_x_center} {bbox_y_center} {bbox_w} {bbox_h}\n"
    
    return img, label

def generate_dataset(base_dir, num_train=1000, num_val=300, num_test=200):
    base = Path(base_dir)
    splits = {"train": num_train, "val": num_val, "test": num_test}
    
    for split, count in splits.items():
        img_dir = base / "images" / split
        lbl_dir = base / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Generating {count} images for {split}...")
        for i in range(count):
            cls_idx = random.randint(0, len(CLASSES)-1)
            img, label = create_synthetic_pantograph(wear_class_idx=cls_idx)
            
            img_name = f"synth_{split}_{i:04d}.jpg"
            lbl_name = f"synth_{split}_{i:04d}.txt"
            
            cv2.imwrite(str(img_dir / img_name), img)
            with open(lbl_dir / lbl_name, 'w') as f:
                f.write(label)

if __name__ == "__main__":
    generate_dataset("datasets/pantograph")
    print("Synthetic dataset generated successfully.")
