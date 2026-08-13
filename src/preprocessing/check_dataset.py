import os
from pathlib import Path
from PIL import Image
import json

class DatasetValidator:
    def __init__(self, dataset_dir: str):
        self.dataset_dir = Path(dataset_dir)
        self.valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        
    def validate(self):
        print(f"Validating dataset in: {self.dataset_dir}")
        stats = {
            "total_files": 0,
            "valid_images": 0,
            "invalid_extension": 0,
            "corrupt_files": 0,
            "dimensions": {},
            "missing_labels": 0
        }
        
        image_dir = self.dataset_dir / "images"
        label_dir = self.dataset_dir / "labels"
        
        if not image_dir.exists():
            print("No 'images' directory found.")
            return stats
            
        for split in ['train', 'val', 'test']:
            split_img_dir = image_dir / split
            split_lbl_dir = label_dir / split
            
            if not split_img_dir.exists():
                continue
                
            for file_path in split_img_dir.rglob('*'):
                if file_path.is_file():
                    stats["total_files"] += 1
                    
                    if file_path.suffix.lower() not in self.valid_extensions:
                        stats["invalid_extension"] += 1
                        continue
                        
                    try:
                        # Verify image can be opened and isn't corrupt
                        with Image.open(file_path) as img:
                            img.verify()
                        with Image.open(file_path) as img:
                            # Read dimensions
                            dim = f"{img.width}x{img.height}"
                            stats["dimensions"][dim] = stats["dimensions"].get(dim, 0) + 1
                            
                        stats["valid_images"] += 1
                        
                        # Check corresponding label
                        if split_lbl_dir.exists():
                            label_path = split_lbl_dir / (file_path.stem + ".txt")
                            if not label_path.exists():
                                stats["missing_labels"] += 1
                                
                    except Exception as e:
                        print(f"Corrupt image detected: {file_path}")
                        stats["corrupt_files"] += 1
                        
        print("\nValidation Complete:")
        print(json.dumps(stats, indent=4))
        return stats

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Check dataset integrity.")
    parser.add_argument("--dataset", type=str, default="datasets/pantograph", help="Dataset directory to check.")
    args = parser.parse_args()
    
    validator = DatasetValidator(args.dataset)
    validator.validate()
