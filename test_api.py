import os
import requests
import random
import glob

def test_images_for_demo():
    print("Finding working images for the demo...")
    classes = ['excess_wear', 'groove_wear', 'low_wear', 'solid']
    demo_images = {}
    
    for cls in classes:
        folder = os.path.join('datasets', 'pantograph', cls)
        images = glob.glob(os.path.join(folder, '*.jpg')) + glob.glob(os.path.join(folder, '*.png'))
        
        # Shuffle to pick random ones
        random.shuffle(images)
        
        for img_path in images:
            try:
                with open(img_path, 'rb') as f:
                    response = requests.post('http://127.0.0.1:5000/predict', files={'image': f})
                    
                if response.status_code == 200:
                    result = response.json()['classification']
                    if result['class'] == cls and result['confidence'] > 0.8:
                        demo_images[cls] = img_path
                        print(f"Found good demo image for {cls}: {img_path} (Confidence: {result['confidence']:.2f})")
                        break
            except Exception as e:
                pass
                
    print("\n--- RECOMMENDED DEMO IMAGES ---")
    for cls, path in demo_images.items():
        print(f"[{cls}]: {os.path.basename(path)}")

if __name__ == '__main__':
    test_images_for_demo()
