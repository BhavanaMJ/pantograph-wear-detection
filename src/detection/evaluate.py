from pathlib import Path
from ultralytics import YOLO
import yaml

def get_config(config_path="configs/inference_config.yaml"):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def evaluate_model():
    config = get_config()
    weights_path = Path(config.get("weights", "outputs/pantograph_training/weights/best.pt"))
    
    if not weights_path.exists():
        fallback = Path("outputs/pantograph_training/weights/best.pt")
        if fallback.exists():
            weights_path = fallback
        else:
            print(f"Error: Model weights not found at {weights_path}")
            return
            
    print(f"Loading model {weights_path} for evaluation...")
    model = YOLO(str(weights_path))
    
    data_yaml = "datasets/pantograph/dataset.yaml"
    if not Path(data_yaml).exists():
        print(f"Error: {data_yaml} not found.")
        return
        
    print("Starting evaluation on test set...")
    metrics = model.val(
        data=data_yaml,
        split="test",
        project="outputs",
        name="evaluation",
        exist_ok=True
    )
    
    print("\n--- Evaluation Results ---")
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    
    # Save a summary report
    report_path = Path("outputs/reports/evaluation_summary.txt")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, 'w') as f:
        f.write("Pantograph Wear Detection - Evaluation Report\n")
        f.write("="*45 + "\n")
        f.write(f"Model: {weights_path.name}\n")
        f.write(f"mAP@0.5: {metrics.box.map50:.4f}\n")
        f.write(f"mAP@0.5:0.95: {metrics.box.map:.4f}\n")
        
    print(f"Report saved to {report_path}")
    
if __name__ == "__main__":
    evaluate_model()
