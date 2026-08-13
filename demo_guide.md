# 🎤 Pantograph Wear Detection - Demo Guide

This guide contains the exact talking points and flow you should use when presenting the Pantograph Wear Detection project.

## 🎯 The Core Problem (Introduction)
* "Railway pantographs sit on top of trains and collect power from overhead lines. The carbon strip on the pantograph wears down over time."
* "If the carbon strip breaks or wears down too much, it can tear down the entire overhead wire system, costing millions of dollars in repairs and causing massive delays."
* "Currently, humans have to visually inspect these on roofs or cameras. **Our solution automates this using Deep Learning.**"

## 🧠 Our Architecture (The "How It Works")
* "We didn't just build a simple image classifier. We built a robust **Two-Stage Pipeline** to handle real-world railway camera feeds."
* **Stage 1 (Localization):** "First, we trained a custom YOLOv8 model. Its only job is to scan a wide, noisy image of a train and draw a tight bounding box around the pantograph structure."
* **Stage 2 (Classification):** "Second, we dynamically crop that bounding box and feed it into our highly-accurate EfficientNet-B3 model. This model analyzes the microscopic textures of the carbon strip and classifies it as Healthy, Moderate Wear, or Severe Wear."

## 💻 Live Demonstration Steps

*Make sure your backend API is running (`python src/api/app.py`) and you have `dashboard/index.html` open in your browser.*

### Demo 1: Full Image Pipeline (The "Real World" Test)
1. Tell the audience: *"Let's see what happens when the camera captures a full wide-shot of a train."*
2. Click **Upload Image / Video** in the UI.
3. Navigate to the `full_image_samples/` folder.
4. Select `full_panto_1_0002.png` (or any image in that folder).
5. **Talking Point:** Point out how the UI instantly draws a bounding box on the roof. Explain: *"The YOLO model successfully found the pantograph amidst the background noise, cropped it, and our EfficientNet model instantly assessed its severity."*

### Demo 2: Perfect Classification Accuracy (The "Edge Cases")
1. Tell the audience: *"Let's look at how accurately the model distinguishes between different types of damage."*
2. Navigate to the `sample_images/` folder.
3. Upload `severe_wear_1_image205.jpg`. 
   - **Talking Point:** *"Notice the deep cracks and chunks missing. The model flags this immediately as Severe Wear / Inspection Required with 100% confidence."*
4. Upload `moderate_wear_groove_1_image207.jpg`.
   - **Talking Point:** *"Here, a groove is beginning to form, but it hasn't structurally failed yet. The model correctly identifies this as Moderate Wear, meaning maintenance should be scheduled soon."*
5. Upload `healthy_solid_1_image1.jpg`.
   - **Talking Point:** *"This is a brand new, solid carbon strip. The model clears it as Healthy."*

### Demo 3: Video Inference (Optional but impressive)
1. Tell the audience: *"Since real-world systems use video feeds, our architecture is built to process `.mp4` video files as well, analyzing frames chronologically to provide an aggregate safety score for the whole video timeline."*
2. *(If you have a video, upload it. Otherwise, just mention the capability).*

## 📊 Summary
* "By combining Localization and Classification, we have built a highly deployable AI system that can operate autonomously on real railway camera feeds, dramatically improving safety and saving maintenance costs."
