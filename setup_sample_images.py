import os
import shutil
import glob
import requests

def setup_sample_images():
    output_dir = "sample_images"
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    
    classes = ['excess_wear', 'groove_wear', 'low_wear', 'solid']
    target_per_class = 3 # Gather 3 images per class for variety
    
    print(f"Evaluating dataset to find the best {target_per_class} demo images per class...")
    
    for cls in classes:
        folder = os.path.join('datasets', 'pantograph', cls)
        images = glob.glob(os.path.join(folder, '*.jpg')) + glob.glob(os.path.join(folder, '*.png'))
        
        found_images = []
        
        for img_path in images:
            if len(found_images) >= target_per_class:
                break
                
            try:
                with open(img_path, 'rb') as f:
                    response = requests.post('http://127.0.0.1:5000/predict', files={'image': f})
                    
                if response.status_code == 200:
                    result = response.json()['classification']
                    
                    # We want high confidence correct predictions
                    if result['class'] == cls and result['confidence'] > 0.95:
                        found_images.append((img_path, result['confidence']))
                        
            except Exception as e:
                pass
                
        for i, (best_image, best_conf) in enumerate(found_images):
            ext = os.path.splitext(best_image)[1]
            
            if cls == 'excess_wear': prefix = 'severe_wear_'
            elif cls == 'groove_wear': prefix = 'moderate_wear_groove_'
            elif cls == 'low_wear': prefix = 'moderate_wear_low_'
            else: prefix = 'healthy_solid_'
            
            dest = os.path.join(output_dir, f"{prefix}{i+1}_{os.path.basename(best_image)}")
            shutil.copy2(best_image, dest)
            print(f"Added {dest} (Confidence: {best_conf:.3f})")

if __name__ == '__main__':
    setup_sample_images()
    print("\nsample_images/ directory is ready with multiple options for the demo!")
