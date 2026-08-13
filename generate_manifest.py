from src.data.splits import generate_manifest_and_splits
import os

print("Generating dataset manifest and generating splits...")
manifest_path = os.path.join('outputs', 'reports', 'dataset_manifest.csv')
train_idx, val_idx, test_idx = generate_manifest_and_splits(
    dataset_dir=os.path.join('datasets', 'pantograph'),
    output_manifest_path=manifest_path,
    test_size=0.15,
    val_size=0.15,
    random_seed=42
)
print("Done!")
