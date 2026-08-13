from src.api.inference import PantographClassifier
import os

model_path = os.path.join('experiments', 'EXP-003', 'best_model.pth')
classifier = PantographClassifier(model_path=model_path)

with open(r'datasets\pantograph\solid\image_0195.jpg', 'rb') as f:
    img_bytes = f.read()

try:
    print(classifier.predict_image(img_bytes))
except Exception as e:
    import traceback
    traceback.print_exc()
