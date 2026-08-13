import torch
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch import nn, optim
from torch.utils.data import DataLoader, Subset
from torchvision import models
import timm
import cv2 
import numpy as np
from PIL import Image
import random
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import StratifiedKFold
import seaborn as sns
import time
import os
from collections import defaultdict
# --------------------------------------------------
# Define the Sobel Edge Detection Transform
class SobelEdgeDetectionTransform:
    def __call__(self, img):
        img = np.array(img)
        sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        sobel = np.hypot(sobel_x, sobel_y)
        sobel = np.uint8(255 * sobel / sobel.max())
        return Image.fromarray(sobel)


# Augmentation for small dataset
transform_train = transforms.Compose([
    SobelEdgeDetectionTransform(),
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)),
])

transform_test = transforms.Compose([
    SobelEdgeDetectionTransform(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Load dataset
print("Loading dataset from 'rail_pantograph_data_relabled'...")
full_dataset = ImageFolder(root='rail_pantograph_data_relabled', transform=None)

print(f"\nDataset classes: {full_dataset.classes}")
print(f"Class to index mapping: {full_dataset.class_to_idx}")
print(f"Total images: {len(full_dataset)}")

# Class names
CLASS_NAMES = ['Excess wear', 'Groove wear', 'Low wear', 'Solid']

# Device setup
if torch.backends.mps.is_available():
    device = torch.device('mps')
    print("\nUsing M1 GPU (MPS)")
elif torch.cuda.is_available():
    device = torch.device('cuda:0')
    print("\nUsing CUDA GPU")
else:
    device = torch.device('cpu')
    print("\nUsing CPU")

# Create output directories
output_dir = 'pretrained_models_cnn_transformer_results_on_relabeled_data'
os.makedirs(output_dir, exist_ok=True)
os.makedirs(os.path.join(output_dir, 'models'), exist_ok=True)
os.makedirs(os.path.join(output_dir, 'confusion_matrices'), exist_ok=True)



# Model definitions

def create_mobilenet_v2(num_classes, dropout=0.3):
    """MobileNetV2 with enhanced regularization"""
    try:
        model = models.mobilenet_v2(weights=None)
    except:
        model = models.mobilenet_v2(pretrained=False)
    
    pretrained_path = 'pretrained_models/mobilenet_v2-7ebf99e0.pth'
    if os.path.exists(pretrained_path):
        print(f"Load pretrained weights from {pretrained_path}")
        state_dict = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)
    
    # Enhanced classifier with dropout
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(model.last_channel, num_classes)
    )
    return model


def create_shufflenet_v2(num_classes, dropout=0.3):
    """ShuffleNetV2 with enhanced regularization"""
    model = models.shufflenet_v2_x1_0(weights=None)
    
    pretrained_path = 'pretrained_models/shufflenetv2_x1-5666bf0f80.pth'
    if os.path.exists(pretrained_path):
        print(f"Load pretrained weights from {pretrained_path}")
        state_dict = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)
    
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes)
    )
    return model


def create_efficientnet_b3(num_classes, dropout=0.4):
    """EfficientNet-B3 with strong regularization"""
    pretrained_path = 'pretrained_models/efficientnet_b3_rwightman-b3899882.pth'
    model = timm.create_model('efficientnet_b3', pretrained=False, num_classes=num_classes, drop_rate=dropout)
    
    if os.path.exists(pretrained_path):
        print(f"Load pretrained weights from {pretrained_path}")
        state_dict = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)
    
    return model


def create_deit_tiny(num_classes, dropout=0.5):
    """DeiT-Tiny with VERY STRONG regularization for small datasets"""
    pretrained_path = 'pretrained_models/deit_tiny_patch16_224-a1311bcf.pth'
    model = timm.create_model('deit_tiny_patch16_224', pretrained=False, num_classes=num_classes, drop_rate=dropout)
    
    if os.path.exists(pretrained_path):
        print(f"Load pretrained weights from {pretrained_path}")
        state_dict = torch.load(pretrained_path, map_location=device)
        # Only load backbone, not classifier
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict and 'head' not in k}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict, strict=False)
    
    return model


def create_swin_tiny(num_classes, dropout=0.5):
    """Swin-Tiny with VERY STRONG regularization"""
    pretrained_path = 'pretrained_models/swin_tiny_patch4_window7_224.pth'
    model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=False, num_classes=num_classes, drop_rate=dropout)
    
    if os.path.exists(pretrained_path):
        print(f"Load pretrained weights from {pretrained_path}")
        state_dict = torch.load(pretrained_path, map_location=device)
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict and 'head' not in k}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict, strict=False)
    
    return model


# Training with K-Fold Cross-Validation

def plot_confusion_matrix(y_true, y_pred, class_names, title, save_path):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    accuracy = np.trace(cm) / np.sum(cm)
    return accuracy, cm


def train_one_epoch(model, train_loader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    val_loss = running_loss / len(val_loader)
    val_acc = 100 * correct / total
    return val_loss, val_acc


def train_kfold(model_creator, model_name, dataset, n_splits=5, max_epochs=100, patience=15):
    """Train model using K-Fold Cross-Validation"""
    print(f"\n{'='*70}")
    print(f"K-FOLD CROSS-VALIDATION: {model_name}")
    print(f"{'='*70}")
    
    # Get labels for stratification
    labels = [label for _, label in dataset.samples]
    
    # K-Fold Cross-Validation
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    fold_results = []
    all_predictions = []
    all_true_labels = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        print(f"\n{'-'*70}")
        print(f"FOLD {fold + 1}/{n_splits}")
        print(f"{'-'*70}")
        
        # Clear cache
        if device.type == 'mps':
            torch.mps.empty_cache()
        elif device.type == 'cuda':
            torch.cuda.empty_cache()
        
        # Create datasets with appropriate transforms
        train_dataset = Subset(full_dataset, train_idx)
        val_dataset = Subset(full_dataset, val_idx)
        
        # Apply transforms
        train_dataset.dataset.transform = transform_train
        val_dataset.dataset.transform = transform_test
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
        
        # Create model
        model = model_creator(num_classes=4).to(device)
        
        # Configure optimizer based on model type
        if 'deit' in model_name.lower() or 'swin' in model_name.lower():
            optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.05)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-7)
        else:
            optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, 
                                                             patience=5, verbose=True, min_lr=1e-7)
        
        criterion = nn.CrossEntropyLoss()
        
        # Training loop
        best_val_acc = 0.0
        best_model_state = None
        epochs_no_improve = 0
        
        for epoch in range(max_epochs):
            train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_acc = validate(model, val_loader, criterion, device)
            
            # Update scheduler
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_acc)
            else:
                scheduler.step()
            
            if epoch % 10 == 0 or val_acc > best_val_acc:
                print(f"Epoch [{epoch+1}/{max_epochs}] Train Loss: {train_loss:.4f}, "
                      f"Train Acc: {train_acc:.2f}%, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            
            # Early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = model.state_dict().copy()
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
            
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break
        
        # Load best model
        model.load_state_dict(best_model_state)
        
        # Evaluate on validation set
        model.eval()
        fold_preds = []
        fold_labels = []
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                fold_preds.extend(predicted.cpu().numpy())
                fold_labels.extend(labels.cpu().numpy())
        
        all_predictions.extend(fold_preds)
        all_true_labels.extend(fold_labels)
        
        fold_acc = 100 * np.sum(np.array(fold_preds) == np.array(fold_labels)) / len(fold_labels)
        fold_results.append({
            'fold': fold + 1,
            'accuracy': fold_acc,
            'best_epoch': epoch + 1 - epochs_no_improve,
            'predictions': fold_preds,
            'true_labels': fold_labels
        })
        
        print(f"\nFold {fold + 1} Best Accuracy: {fold_acc:.2f}%")
    
    # Calculate overall statistics
    mean_acc = np.mean([r['accuracy'] for r in fold_results])
    std_acc = np.std([r['accuracy'] for r in fold_results])
    
    print(f"\n{'='*70}")
    print(f"CROSS-VALIDATION RESULTS FOR {model_name}")
    print(f"{'='*70}")
    print(f"Mean Accuracy: {mean_acc:.2f}% ± {std_acc:.2f}%")
    print(f"\nPer-fold accuracies:")
    for r in fold_results:
        print(f"  Fold {r['fold']}: {r['accuracy']:.2f}%")
    
    # Generate overall confusion matrix
    cm_path = os.path.join(output_dir, 'confusion_matrices', f'{model_name.lower()}_kfold.png')
    overall_acc, cm = plot_confusion_matrix(all_true_labels, all_predictions, CLASS_NAMES,
                                           f'{model_name} K-Fold CV', cm_path)
    
    print(f"\nConfusion Matrix:")
    print(cm)
    print(f"\nClassification Report:")
    print(classification_report(all_true_labels, all_predictions, target_names=CLASS_NAMES, digits=4))
    
    return {
        'model_name': model_name,
        'mean_accuracy': mean_acc,
        'std_accuracy': std_acc,
        'fold_results': fold_results,
        'overall_cm': cm
    }

# --------------------------------------------------
if __name__ == "__main__":
    # Set random seeds
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    # Models to compare - Start with best performers
    models_to_compare = [
        (create_mobilenet_v2, "MobileNetV2"),
        (create_shufflenet_v2, "ShuffleNetV2"),
        (create_efficientnet_b3, "EfficientNet-B3"),
        (create_deit_tiny, "DeiT-Tiny"),
        (create_swin_tiny, "Swin-Tiny"),
    ]
    
    results = []
    
    # K-Fold parameters
    N_SPLITS = 5  # 5-fold CV
    MAX_EPOCHS = 100
    PATIENCE = 15
    
    for model_creator, model_name in models_to_compare:
        try:
            result = train_kfold(
                model_creator, model_name, full_dataset,
                n_splits=N_SPLITS,
                max_epochs=MAX_EPOCHS,
                patience=PATIENCE
            )
            results.append(result)
        except Exception as e:
            print(f"\nError training {model_name}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    # Final summary
    print(f"\n{'='*70}")
    print("K-FOLD CROSS-VALIDATION SUMMARY")
    print(f"{'='*70}")
    
    for result in sorted(results, key=lambda x: x['mean_accuracy'], reverse=True):
        print(f"{result['model_name']}: {result['mean_accuracy']:.2f}% ± {result['std_accuracy']:.2f}%")
    
    # Save summary
    if results:
        summary_path = os.path.join(output_dir, 'kfold_summary.txt')
        with open(summary_path, 'w') as f:
            f.write("K-FOLD CROSS-VALIDATION RESULTS\n")
            f.write("="*70 + "\n\n")
            for result in sorted(results, key=lambda x: x['mean_accuracy'], reverse=True):
                f.write(f"{result['model_name']}: {result['mean_accuracy']:.2f}% ± {result['std_accuracy']:.2f}%\n")
                for fold_r in result['fold_results']:
                    f.write(f"  Fold {fold_r['fold']}: {fold_r['accuracy']:.2f}%\n")
                f.write("\n")
# --------------------------------------------------

# --------------------------------------------------
