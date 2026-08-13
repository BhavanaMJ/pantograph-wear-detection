import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder
from src.preprocessing.sobel import SobelEdgeDetectionTransform
import os

def get_transforms(use_sobel=True):
    """
    Returns the training and testing transformations.
    Includes aggressive data augmentation for small dataset handling.
    """
    base_train = [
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
    ]
    
    base_test = [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    
    if use_sobel:
        base_train.insert(0, SobelEdgeDetectionTransform())
        base_test.insert(0, SobelEdgeDetectionTransform())
        
    return transforms.Compose(base_train), transforms.Compose(base_test)

def load_full_dataset(data_dir, use_sobel=True):
    """
    Loads the full dataset from the provided directory without applying splits yet.
    """
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")
        
    # By default we load without transforms, transforms are applied to subsets during training
    dataset = ImageFolder(root=data_dir, transform=None)
    return dataset
