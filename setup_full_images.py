import os
import shutil
import glob

def setup_full_images():
    output_dir = "full_image_samples"
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    
    # We will pick 5 images from the image collection1 folder
    # which contains full uncropped images showing the train lines, strings etc.
    source_dir = os.path.join('datasets', 'image collection1')
    images = glob.glob(os.path.join(source_dir, '*.png')) + glob.glob(os.path.join(source_dir, '*.jpg'))
    
    if not images:
        print("No images found in image collection1.")
        return
        
    # Just take up to 6 diverse ones
    selected = images[:6]
    
    for idx, img_path in enumerate(selected):
        dest = os.path.join(output_dir, f"full_panto_{idx+1}_{os.path.basename(img_path)}")
        shutil.copy2(img_path, dest)
        print(f"Added {dest}")

if __name__ == '__main__':
    setup_full_images()
    print("\nfull_image_samples/ directory is ready for the demo!")
