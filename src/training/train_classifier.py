import torch
import os
import argparse
from src.data.dataset import load_full_dataset, get_transforms
from src.data.splits import generate_manifest_and_splits, get_dataloaders
from src.models.mobilenet import create_mobilenet_v2
from src.training.trainer import train_classifier
from src.evaluation.metrics import evaluate_model
import random
import numpy as np

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def main():
    parser = argparse.ArgumentParser(description="Train Pantograph Classifier")
    parser.add_argument('--exp_id', type=str, default='EXP-001', help='Experiment ID')
    parser.add_argument('--model', type=str, default='mobilenet', help='Model to train')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size (keep small for RTX 3050)')
    parser.add_argument('--epochs', type=int, default=30, help='Max epochs')
    parser.add_argument('--use_sobel', type=bool, default=False, help='Apply Sobel edge detection')
    args = parser.parse_args()
    
    set_seed(42)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    data_dir = os.path.join('datasets', 'pantograph')
    manifest_path = os.path.join('outputs', 'reports', 'dataset_manifest.csv')
    
    # 1. Dataset & Splits
    print("Loading dataset & generating splits...")
    full_dataset = load_full_dataset(data_dir)
    train_idx, val_idx, test_idx = generate_manifest_and_splits(
        data_dir, manifest_path, test_size=0.15, val_size=0.15
    )
    
    train_transform, test_transform = get_transforms(use_sobel=args.use_sobel)
    train_loader, val_loader, test_loader = get_dataloaders(
        full_dataset, train_idx, val_idx, test_idx, train_transform, test_transform, batch_size=args.batch_size
    )
    
    class_names = full_dataset.classes
    num_classes = len(class_names)
    print(f"Classes: {class_names}")
    
    # 2. Model
    if args.model == 'mobilenet':
        from src.models.mobilenet import create_mobilenet_v2
        model = create_mobilenet_v2(num_classes, dropout=0.3, device=device)
    elif args.model == 'efficientnet':
        from src.models.efficientnet import create_efficientnet_b3
        model = create_efficientnet_b3(num_classes, dropout=0.4, device=device)
    else:
        raise ValueError(f"Model {args.model} not implemented yet")
        
    # 3. Training
    best_model_path, history = train_classifier(
        model, train_loader, val_loader, 
        experiment_id=args.exp_id, 
        device=device,
        max_epochs=args.epochs,
        patience=10
    )
    
    # 4. Evaluation
    print("Loading best model for testing...")
    model.load_state_dict(torch.load(best_model_path))
    
    output_dir = os.path.join('experiments', args.exp_id)
    evaluate_model(model, test_loader, class_names, device, output_dir)
    print("Training pipeline completed!")

if __name__ == '__main__':
    main()
