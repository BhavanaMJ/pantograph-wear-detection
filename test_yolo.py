from ultralytics import YOLO
import cv2
import os

model_path = r'runs\detect\outputs\pantograph_training\weights\best.pt'
model = YOLO(model_path)

images_to_test = [
    r'datasets\image collection1\0002.png',
    r'datasets\image collection1\d1.png',
    r'datasets\image collection1\worn panto.png'
]

os.makedirs('scratch/yolo_test', exist_ok=True)

for img_path in images_to_test:
    img = cv2.imread(img_path)
    if img is None:
        continue
    
    # Run inference with a reasonable confidence
    results = model(img, conf=0.5, iou=0.45)
    
    # Save the plotted image
    res_plotted = results[0].plot()
    out_path = os.path.join('scratch', 'yolo_test', os.path.basename(img_path))
    cv2.imwrite(out_path, res_plotted)
    print(f"Saved {out_path} with {len(results[0].boxes)} detections.")
