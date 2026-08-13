import cv2
import numpy as np
from PIL import Image

class SobelEdgeDetectionTransform:
    """
    Applies Sobel Edge Detection to an image, converting it to an edge map.
    This was proposed in the external research repository to enhance carbon strip wear features.
    """
    def __call__(self, img):
        # Convert PIL image to numpy array
        img_np = np.array(img)
        
        # Apply Sobel filters
        sobel_x = cv2.Sobel(img_np, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(img_np, cv2.CV_64F, 0, 1, ksize=3)
        
        # Calculate hypotenuse
        sobel = np.hypot(sobel_x, sobel_y)
        sobel = np.uint8(255 * sobel / sobel.max())
        
        # Return as PIL image
        return Image.fromarray(sobel)
