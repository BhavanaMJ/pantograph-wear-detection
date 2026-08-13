import os
from pathlib import Path
from ultralytics import YOLO
import yaml

def get_config(config_path="configs/train_config.yaml"):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def train():
    # Load configuration
    config = get_config()
    
    # Initialize YOLOv8 model
    model_name = config.get("model", "yolov8n.pt")
    print(f"Initializing YOLO model with weights: {model_name}")
    model = YOLO(model_name)
    
    # Training parameters
    epochs = config.get("epochs", 50)
    batch = config.get("batch", 16)
    imgsz = config.get("imgsz", 640)
    project = config.get("project", "outputs")
    name = config.get("name", "pantograph_training")
    
    data_yaml = config.get("dataset_yaml", "datasets/pantograph/dataset.yaml")
    if not Path(data_yaml).exists():
        print(f"Creating {data_yaml} from data_config.yaml...")
        data_config = get_config("configs/data_config.yaml")
        yaml_content = {
            "path": os.path.abspath(data_config.get("dataset_path", "datasets/pantograph")),
            "train": data_config.get("train", "images/train"),
            "val": data_config.get("val", "images/val"),
            "test": data_config.get("test", "images/test"),
            "names": {i: name for i, name in enumerate(data_config.get("classes", []))}
        }
        Path("datasets/pantograph").mkdir(parents=True, exist_ok=True)
        with open(data_yaml, 'w') as f:
            yaml.dump(yaml_content, f, sort_keys=False)
            
    print(f"Starting training for {epochs} epochs, batch size {batch}...")
    
    # Train the model
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        project=project,
        name=name,
        device=0, # Try using first GPU
        exist_ok=True
    )
    
    print("Training completed.")
    return results

if __name__ == "__main__":
    train()
