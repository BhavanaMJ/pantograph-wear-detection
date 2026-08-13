document.addEventListener('DOMContentLoaded', () => {
    const uploadBtn = document.getElementById('upload-btn');
    const fileUpload = document.getElementById('file-upload');
    const mainImage = document.getElementById('main-image');
    const viewer = document.getElementById('image-viewer');
    const list = document.querySelector('.detections-list');
    
    // Convert health status to CSS class mapping
    function getTypeClass(healthStatus) {
        if (healthStatus.includes("Severe")) return "severe";
        if (healthStatus.includes("Moderate")) return "moderate";
        return "healthy";
    }

    function renderClassification(data) {
        document.querySelectorAll('.classification-overlay, .bbox, .bbox-label').forEach(e => e.remove());
        if (!data) return;

        const classification = data.classification || data;
        const box = data.box;
        const typeClass = getTypeClass(classification.health_status);
        
        // Update left sidebar
        list.innerHTML = `
            <div class="detection-card alert-${typeClass}">
                <div class="card-title">
                    <span class="dot dot-${typeClass}"></span>
                    ${classification.health_status}
                </div>
                <div class="card-score">Class: ${classification.class}</div>
                <div class="card-score">Confidence: ${(classification.confidence * 100).toFixed(1)}%</div>
            </div>
        `;
        
        if (box) {
            // Draw Bounding Box with classification label attached
            const rect = mainImage.getBoundingClientRect();
            const ratio = Math.min(rect.width / mainImage.naturalWidth, rect.height / mainImage.naturalHeight);
            const renderWidth = mainImage.naturalWidth * ratio;
            const renderHeight = mainImage.naturalHeight * ratio;
            const xOffset = (rect.width - renderWidth) / 2;
            const yOffset = (rect.height - renderHeight) / 2;
            
            const top = yOffset + (box.y / 100) * renderHeight;
            const left = xOffset + (box.x / 100) * renderWidth;
            const width = (box.w / 100) * renderWidth;
            const height = (box.h / 100) * renderHeight;
            
            const boxEl = document.createElement('div');
            boxEl.className = `bbox ${typeClass}`;
            boxEl.style.top = top + 'px';
            boxEl.style.left = left + 'px';
            boxEl.style.width = width + 'px';
            boxEl.style.height = height + 'px';
            
            if (typeClass === 'severe') boxEl.style.borderColor = '#e74c3c';
            else if (typeClass === 'moderate') boxEl.style.borderColor = '#f1c40f';
            else boxEl.style.borderColor = '#2ecc71';
            
            const label = document.createElement('div');
            label.className = `bbox-label ${typeClass}`;
            label.textContent = `${classification.health_status} (${(classification.confidence * 100).toFixed(0)}%)`;
            if (typeClass === 'severe') label.style.backgroundColor = '#e74c3c';
            else if (typeClass === 'moderate') label.style.backgroundColor = '#f1c40f';
            else label.style.backgroundColor = '#2ecc71';
            
            boxEl.appendChild(label);
            viewer.appendChild(boxEl);
            
            document.getElementById('detail-count').textContent = '1 (Localized Crop)';
        } else {
            // Fallback to full image overlay
            const overlay = document.createElement('div');
            overlay.className = `classification-overlay alert-${typeClass}`;
            overlay.innerHTML = `
                <h2>${classification.health_status}</h2>
                <p>${classification.class} (${(classification.confidence * 100).toFixed(1)}%)</p>
            `;
            overlay.style.position = 'absolute';
            overlay.style.top = '10%';
            overlay.style.left = '50%';
            overlay.style.transform = 'translate(-50%, 0)';
            overlay.style.padding = '15px 30px';
            overlay.style.borderRadius = '10px';
            overlay.style.boxShadow = '0 4px 15px rgba(0,0,0,0.5)';
            overlay.style.textAlign = 'center';
            overlay.style.color = '#fff';
            overlay.style.zIndex = '10';
            overlay.style.backdropFilter = 'blur(10px)';
            
            if (typeClass === 'severe') overlay.style.backgroundColor = 'rgba(231, 76, 60, 0.8)';
            else if (typeClass === 'moderate') overlay.style.backgroundColor = 'rgba(241, 196, 15, 0.8)';
            else overlay.style.backgroundColor = 'rgba(46, 204, 113, 0.8)';

            viewer.appendChild(overlay);
            
            document.getElementById('detail-count').textContent = '1 (Full Image)';
        }
    }

    uploadBtn.addEventListener('click', () => {
        fileUpload.click();
    });

    fileUpload.addEventListener('change', async (e) => {
        const file = e.target.files[0];
        if (file) {
            const isVideo = file.type.startsWith('video/');
            const reader = new FileReader();
            
            reader.onload = (event) => {
                if (!isVideo) {
                    mainImage.src = event.target.result;
                    mainImage.style.display = 'block';
                } else {
                    mainImage.src = ''; // Clear image for video
                    // Optional: Setup HTML5 Video player overlay here, omitted for brevity
                }
                
                document.getElementById('detail-name').textContent = file.name;
                document.querySelectorAll('.classification-overlay').forEach(e => e.remove());
                list.innerHTML = `<div style="padding: 12px; color: #a0a0a0;">Running inference on ${isVideo ? 'video' : 'image'}...</div>`;
            };
            reader.readAsDataURL(file);

            const formData = new FormData();
            
            try {
                const startTime = performance.now();
                let response;
                
                if (isVideo) {
                    formData.append('video', file);
                    response = await fetch('http://localhost:5000/predict_video', {
                        method: 'POST',
                        body: formData
                    });
                } else {
                    formData.append('image', file);
                    response = await fetch('http://localhost:5000/predict', {
                        method: 'POST',
                        body: formData
                    });
                }
                
                if (response.ok) {
                    const data = await response.json();
                    const endTime = performance.now();
                    const inferenceTime = ((endTime - startTime) / 1000).toFixed(3);
                    
                    document.querySelector('.status-right span:last-child').textContent = `Inference Time: ${inferenceTime}s`;
                    
                    if (data.classification) {
                        renderClassification(data.classification);
                    } else if (data.video_classification) {
                        // Render video summary
                        const summary = data.video_classification.summary;
                        renderClassification({
                            health_status: summary.overall_health,
                            class: 'Aggregated Video Result',
                            confidence: 1.0
                        });
                        document.getElementById('detail-count').textContent = `Processed ${data.video_classification.timeline.length} frames`;
                    }
                } else {
                    list.innerHTML = '<div style="padding: 12px; color: #e74c3c;">Backend API Error</div>';
                }
            } catch (err) {
                list.innerHTML = '<div style="padding: 12px; color: #e74c3c;">Failed to connect to Backend Server</div>';
            }
        }
    });

    mainImage.onload = () => {
        document.getElementById('detail-res').textContent = `${mainImage.naturalWidth} x ${mainImage.naturalHeight}`;
    };
});
