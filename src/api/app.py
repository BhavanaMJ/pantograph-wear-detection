from flask import Flask, request, jsonify
from flask_cors import CORS
from src.api.inference import TwoStagePipeline, PantographClassifier
import os

app = Flask(__name__)
CORS(app)

print("Loading Two-Stage (Localization + Classification) Engine...")
yolo_path = os.path.join('runs', 'detect', 'outputs', 'pantograph_training', 'weights', 'best.pt')
clf_path = os.path.join('experiments', 'EXP-003', 'best_model.pth')

if not os.path.exists(yolo_path) or not os.path.exists(clf_path):
    print("Warning: Models not found.")
    pipeline = None
    classifier = None
else:
    pipeline = TwoStagePipeline(yolo_path=yolo_path, clf_path=clf_path)
    classifier = pipeline.classifier # For video compatibility
    print("Models loaded successfully.")

@app.route('/predict', methods=['POST'])
def predict():
    if not pipeline:
        return jsonify({"error": "Pipeline not loaded"}), 500
        
    if 'image' not in request.files:
        return jsonify({"error": "No image provided"}), 400
        
    file = request.files['image']
    img_bytes = file.read()
    
    try:
        # Lower confidence allows YOLO to detect the pantograph on never-before-seen full images, 
        # while taking the top 1 box prevents noise.
        result = pipeline.predict(img_bytes, conf_threshold=0.10)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/predict_video', methods=['POST'])
def predict_video():
    if not classifier:
        return jsonify({"error": "Model not loaded"}), 500
        
    if 'video' not in request.files:
        return jsonify({"error": "No video provided"}), 400
        
    file = request.files['video']
    
    # Save video to temp file
    import tempfile
    import os
    from src.api.video_inference import process_video
    
    temp_fd, temp_path = tempfile.mkstemp(suffix='.mp4')
    os.close(temp_fd)
    
    try:
        file.save(temp_path)
        # Process every 30th frame (1 frame per second roughly)
        result = process_video(temp_path, classifier, frame_interval=30)
        return jsonify({"video_classification": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == '__main__':
    print("Starting Pantograph Backend API on port 5000...")
    app.run(port=5000, debug=False)
