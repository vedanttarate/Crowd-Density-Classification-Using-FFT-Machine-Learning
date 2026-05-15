import os
import io
import base64
import numpy as np
import cv2
import joblib
from flask import Flask, request, jsonify, render_template

def extract_fft_features(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    gray = cv2.resize(gray, (256, 256))
    blur = cv2.GaussianBlur(gray, (0, 0), 2)
    clahe_obj = cv2.createCLAHE(clipLimit=0.02 * 255, tileGridSize=(8, 8))
    enhanced = clahe_obj.apply(blur)
    edges = cv2.Canny(enhanced, 50, 150).astype(np.float64)

    F = np.fft.fft2(edges)
    Fshift = np.fft.fftshift(F)
    magnitude = np.log1p(np.abs(Fshift))

    spectral_energy = np.sum(magnitude ** 2)
    rows, cols = magnitude.shape
    crow, ccol = rows // 2, cols // 2
    Y_g, X_g = np.ogrid[:rows, :cols]
    dist = np.sqrt((X_g - ccol) ** 2 + (Y_g - crow) ** 2)
    high_freq_ratio = np.sum(magnitude[dist > 40] ** 2) / (np.sum(magnitude ** 2) + 1e-10)
    p = magnitude.ravel() / (magnitude.sum() + 1e-10)
    spectral_entropy = -np.sum(p * np.log2(p + 1e-10))
    variance_feature = np.var(magnitude)
    edge_density = np.sum(edges > 0) / edges.size

    return (np.array([spectral_energy, high_freq_ratio, spectral_entropy,
                      variance_feature, edge_density]),
            gray, blur, enhanced, edges, magnitude)

app = Flask(__name__)
MODEL_PATH = "crowd_density_model.pkl"

# Load model at startup
model_data = None
if os.path.exists(MODEL_PATH):
    model_data = joblib.load(MODEL_PATH)
    print(f"Model loaded: {MODEL_PATH}")
else:
    print(f"WARNING: '{MODEL_PATH}' not found. Run pipeline.py first.")

def img_to_base64(img, cmap=None):
    if cmap == 'jet':
        img_norm = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        img_color = cv2.applyColorMap(img_norm, cv2.COLORMAP_JET)
        _, buffer = cv2.imencode('.jpg', img_color)
    else:
        if len(img.shape) == 2 or img.dtype == np.float64:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        _, buffer = cv2.imencode('.jpg', img)
    return base64.b64encode(buffer).decode('utf-8')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model_data is None:
        return jsonify({"error": "Model not loaded. Please run pipeline.py first to generate the model."}), 500

    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    try:
        # Read image from request
        in_memory_file = io.BytesIO()
        file.save(in_memory_file)
        data = np.frombuffer(in_memory_file.getvalue(), dtype=np.uint8)
        img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)

        if img_bgr is None:
            return jsonify({"error": "Failed to decode image"}), 400

        # Extract features
        features, gray, blur, enhanced, edges, magnitude = extract_fft_features(img_bgr)
        
        # Predict
        feat_norm = model_data["scaler"].transform(features.reshape(1, -1))
        label = int(model_data["model"].predict(feat_norm)[0])

        # Generate base64 images for frontend
        steps = {
            "Original": img_to_base64(img_bgr),
            "Grayscale": img_to_base64(gray),
            "Gaussian Blur": img_to_base64(blur),
            "CLAHE": img_to_base64(enhanced),
            "Canny Edges": img_to_base64(edges),
            "FFT Magnitude": img_to_base64(magnitude, cmap='jet')
        }

        # Normalize features for charting
        feat_names = ["Spectral Energy", "High Freq Ratio", "Spectral Entropy", "Variance", "Edge Density"]
        feat_normalized = features / (features.max() + 1e-10)
        features_data = [{"name": n, "value": float(v), "norm": float(nv)} for n, v, nv in zip(feat_names, features, feat_normalized)]

        return jsonify({
            "success": True,
            "prediction": "HIGH DENSITY" if label == 1 else "LOW DENSITY",
            "prediction_code": label,
            "features": features_data,
            "steps": steps
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
