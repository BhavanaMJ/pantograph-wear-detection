import os
import cv2
from pathlib import Path
from ultralytics import YOLO
import yaml

def get_config(config_path="configs/inference_config.yaml"):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

class PantographPredictor:
    def __init__(self, config_path="configs/inference_config.yaml"):
        self.config = get_config(config_path)
        # For demonstration purposes, if weights/best.pt doesn't exist, we'll try to find one in outputs
        weights_path = Path(self.config.get("weights", "models/best.pt"))
        if not weights_path.exists():
            # Fallback to the training output if possible
            fallback = Path("outputs/pantograph_training/weights/best.pt")
            if fallback.exists():
                weights_path = fallback
            else:
                # If training hasn't finished, use yolov8n.pt as placeholder
                print(f"Warning: {weights_path} not found. Using pretrained yolov8n.pt for demonstration.")
                weights_path = Path("yolov8n.pt")
                
        self.model = YOLO(str(weights_path))
        self.conf = self.config.get("confidence", 0.5)
        self.iou = self.config.get("iou", 0.45)
        
        self.output_dir = Path("outputs/predictions")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def predict_image(self, image_path: str):
        path = Path(image_path)
        if not path.exists():
            print(f"Error: {path} does not exist.")
            return None
            
        print(f"Predicting on image: {path.name}")
        results = self.model.predict(
            source=str(path),
            conf=self.conf,
            iou=self.iou,
            save=True,
            project=str(self.output_dir),
            name="images",
            exist_ok=True
        )
        return results
        
    def predict_folder(self, folder_path: str):
        path = Path(folder_path)
        if not path.is_dir():
            print(f"Error: {path} is not a directory.")
            return None
            
        print(f"Predicting on folder: {path.name}")
        results = self.model.predict(
            source=str(path),
            conf=self.conf,
            iou=self.iou,
            save=True,
            project=str(self.output_dir),
            name="folder_results",
            exist_ok=True
        )
        return results

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run YOLO inference on pantograph images.")
    parser.add_argument("--source", type=str, required=True, help="Path to image or folder.")
    args = parser.parse_args()
    
    predictor = PantographPredictor()
    source_path = Path(args.source)
    if source_path.is_file():
        predictor.predict_image(args.source)
    elif source_path.is_dir():
        predictor.predict_folder(args.source)
