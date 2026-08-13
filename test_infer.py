from ultralytics import YOLO
import cv2
import os

model = YOLO(r'runs\detect\outputs\pantograph_training\weights\best.pt')

test_dir = r"datasets\realistic_panto\images\train"
images = os.listdir(test_dir)

for img_name in images:
    if not img_name.endswith(('.jpg', '.png')):
        continue
    img_path = os.path.join(test_dir, img_name)
    img = cv2.imread(img_path)
    
    results = model(img, conf=0.01)
    
    print(f"--- {img_name} ---")
    for box in results[0].boxes:
        conf = float(box.conf[0])
        cls_idx = int(box.cls[0])
        print(f"Class: {cls_idx}, Conf: {conf:.4f}, Box: {box.xyxy[0].tolist()}")
    if len(results[0].boxes) == 0:
        print("NO DETECTIONS")
