import torch
import torchvision.transforms as transforms
from PIL import Image
import os
import io

class PantographClassifier:
    def __init__(self, model_path, device=None):
        self.device = device if device else torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        
        # Load the EfficientNet-B3 architecture
        from src.models.efficientnet import create_efficientnet_b3
        self.model = create_efficientnet_b3(num_classes=4, device=self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # 4 Classes
        self.class_names = ['excess_wear', 'groove_wear', 'low_wear', 'solid']
        
        # Standard testing transforms (without Sobel)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
    def map_health_status(self, class_name):
        mapping = {
            'solid': 'Healthy',
            'low_wear': 'Moderate Wear',
            'groove_wear': 'Moderate Wear',
            'excess_wear': 'Severe Wear/Inspection Required'
        }
        return mapping.get(class_name, 'Unknown')
        
    def predict_image(self, image_bytes):
        """Predict wear on a single image byte stream."""
        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            conf, pred = torch.max(probabilities, 0)
            
        class_idx = pred.item()
        confidence = conf.item()
        class_name = self.class_names[class_idx]
        
        return {
            'class': class_name,
            'confidence': confidence,
            'health_status': self.map_health_status(class_name)
        }
        
    def predict_batch(self, image_bytes_list):
        """Predict on a batch of images for efficient throughput."""
        tensors = []
        for img_bytes in image_bytes_list:
            img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
            tensors.append(self.transform(img))
            
        batch_tensor = torch.stack(tensors).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(batch_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confs, preds = torch.max(probabilities, 1)
            
        results = []
        for i in range(len(preds)):
            class_name = self.class_names[preds[i].item()]
            results.append({
                'class': class_name,
                'confidence': confs[i].item(),
                'health_status': self.map_health_status(class_name)
            })
            
        return results

class TwoStagePipeline:
    def __init__(self, yolo_path, clf_path, device=None):
        self.device = device if device else ('cuda:0' if torch.cuda.is_available() else 'cpu')
        
        print("Loading YOLOv8 Localization Model...")
        from ultralytics import YOLO
        self.detector = YOLO(yolo_path)
        
        print("Loading EfficientNet-B3 Classification Model...")
        self.classifier = PantographClassifier(clf_path, device=self.device)
        
    def predict(self, image_bytes, conf_threshold=0.15):
        import cv2
        import numpy as np
        
        # 1. Decode Image
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode image")
            
        h_img, w_img = img.shape[:2]
        
        # 2. Stage 1: Localization
        results = self.detector(img, conf=conf_threshold, iou=0.45)
        
        boxes = results[0].boxes
        if len(boxes) == 0:
            clf_result = self.classifier.predict_image(image_bytes)
            return {
                "box": None,
                "classification": clf_result
            }
            
        # Get the box with the highest confidence
        best_box = max(boxes, key=lambda b: float(b.conf[0]))
        x1, y1, x2, y2 = best_box.xyxy[0].tolist()
        det_conf = float(best_box.conf[0])
        
        # 3. Stage 2: Crop and Classify
        x1_i, y1_i, x2_i, y2_i = int(x1), int(y1), int(x2), int(y2)
        
        pad = 20
        y1_p = max(0, y1_i - pad)
        y2_p = min(h_img, y2_i + pad)
        x1_p = max(0, x1_i - pad)
        x2_p = min(w_img, x2_i + pad)
        
        crop = img[y1_p:y2_p, x1_p:x2_p]
        
        from PIL import Image
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop_pil = Image.fromarray(crop_rgb)
        
        tensor = self.classifier.transform(crop_pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.classifier.model(tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            conf, predicted = torch.max(probabilities, 1)
            
        class_idx = predicted.item()
        class_name = self.classifier.class_names[class_idx]
        health = self.classifier.map_health_status(class_name)
        
        x_pct = (x1 / w_img) * 100
        y_pct = (y1 / h_img) * 100
        w_pct = ((x2 - x1) / w_img) * 100
        h_pct = ((y2 - y1) / h_img) * 100
        
        return {
            "box": {
                "x": x_pct,
                "y": y_pct,
                "w": w_pct,
                "h": h_pct,
                "localization_confidence": round(det_conf, 3)
            },
            "classification": {
                "class": class_name,
                "confidence": round(conf.item(), 3),
                "health_status": health
            }
        }
