import os
import hashlib
import csv
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
import torch
import numpy as np

def compute_file_hash(filepath):
    """Compute MD5 hash of a file."""
    hasher = hashlib.md5()
    with open(filepath, 'rb') as f:
        buf = f.read()
        hasher.update(buf)
    return hasher.hexdigest()

def generate_manifest_and_splits(dataset_dir, output_manifest_path, test_size=0.15, val_size=0.15, random_seed=42):
    """
    Scans the dataset directory, creates a manifest, handles duplicates,
    and returns deterministic train/val/test indices.
    """
    os.makedirs(os.path.dirname(output_manifest_path), exist_ok=True)
    
    classes = sorted(os.listdir(dataset_dir))
    
    file_records = []
    hash_set = set()
    global_idx = 0
    valid_indices = []
    labels = []
    
    for cls_idx, cls_name in enumerate(classes):
        cls_dir = os.path.join(dataset_dir, cls_name)
        if not os.path.isdir(cls_dir):
            continue
            
        for filename in sorted(os.listdir(cls_dir)):
            if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
                
            filepath = os.path.join(cls_dir, filename)
            file_hash = compute_file_hash(filepath)
            
            is_duplicate = file_hash in hash_set
            hash_set.add(file_hash)
            
            # Using basic image dimensions read (Pillow could be used for more robustness)
            # Storing basic metadata for manifest
            file_records.append({
                'filename': filename,
                'source_dataset': 'rail_pantograph_data_relabled',
                'class': cls_name,
                'hash': file_hash,
                'duplicate': is_duplicate,
                'global_idx': global_idx
            })
            
            if not is_duplicate:
                valid_indices.append(global_idx)
                labels.append(cls_idx)
                
            global_idx += 1

    # Deterministic splits
    # First split into train_val and test
    train_val_idx, test_idx, train_val_labels, _ = train_test_split(
        valid_indices, labels, test_size=test_size, random_state=random_seed, stratify=labels
    )
    
    # Then split train_val into train and val
    val_ratio = val_size / (1.0 - test_size) # Adjust ratio for the remaining subset
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=val_ratio, random_state=random_seed, stratify=train_val_labels
    )
    
    # Write manifest
    # Update split information in records
    train_set = set(train_idx)
    val_set = set(val_idx)
    test_set = set(test_idx)
    
    with open(output_manifest_path, 'w', newline='') as csvfile:
        fieldnames = ['filename', 'source_dataset', 'class', 'hash', 'duplicate', 'split']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for record in file_records:
            split_name = 'duplicate/ignored'
            if record['global_idx'] in train_set:
                split_name = 'train'
            elif record['global_idx'] in val_set:
                split_name = 'val'
            elif record['global_idx'] in test_set:
                split_name = 'test'
                
            writer.writerow({
                'filename': record['filename'],
                'source_dataset': record['source_dataset'],
                'class': record['class'],
                'hash': record['hash'],
                'duplicate': record['duplicate'],
                'split': split_name
            })
            
    print(f"Manifest written to {output_manifest_path}")
    print(f"Total Unique Images: {len(valid_indices)}")
    print(f"Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")
    
    return train_idx, val_idx, test_idx

def get_dataloaders(full_dataset, train_idx, val_idx, test_idx, train_transform, test_transform, batch_size=8):
    """
    Given the full ImageFolder dataset and index splits, returns PyTorch DataLoaders.
    """
    train_subset = Subset(full_dataset, train_idx)
    val_subset = Subset(full_dataset, val_idx)
    test_subset = Subset(full_dataset, test_idx)
    
    # Apply transforms dynamically by overriding __getitem__ using a wrapper or applying to the base dataset
    # In PyTorch, applying transforms to Subsets properly requires a wrapper class
    class DatasetWrapper(torch.utils.data.Dataset):
        def __init__(self, subset, transform=None):
            self.subset = subset
            self.transform = transform
            
        def __getitem__(self, index):
            x, y = self.subset[index]
            if self.transform:
                x = self.transform(x)
            return x, y
            
        def __len__(self):
            return len(self.subset)
            
    train_ds = DatasetWrapper(train_subset, train_transform)
    val_ds = DatasetWrapper(val_subset, test_transform)
    test_ds = DatasetWrapper(test_subset, test_transform)
    
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, val_loader, test_loader
