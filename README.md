# Crowd Density Classification Using FFT & Machine Learning

A complete pipeline and modern web application for classifying crowd density (High vs. Low) from images using Fast Fourier Transform (FFT) feature extraction and Machine Learning models.

## Overview
This project uses the **ShanghaiTech Dataset** to train a machine learning model capable of distinguishing between high-density and low-density crowd images. Instead of using heavy deep learning networks (like CNNs) directly on raw pixels, this project extracts mathematical features from the frequency domain using **2D Fast Fourier Transform (FFT)**.

## Key Features
- **FFT Feature Extraction:** Extracts Spectral Energy, High-Frequency Ratio, Spectral Entropy, Variance, and Edge Density to quantify crowd textures.
- **Multiple ML Models Evaluated:** Evaluates Support Vector Machines (SVM), Random Forest, K-Nearest Neighbors (KNN), Decision Trees, Naive Bayes, and Neural Networks.
- **Interactive Web Interface:** A modern, beautiful web frontend built with HTML/CSS/JS and a Python Flask backend. Features glassmorphism UI, drag-and-drop uploads, and dynamic visualizations of preprocessing steps.
- **Preprocessing Visualization:** Visualizes steps like Grayscale conversion, Gaussian Blur, CLAHE enhancement, Canny Edge Detection, and the 2D FFT Magnitude Spectrum.

## Project Structure
- `pipeline.py`: The core training script. Extracts features, trains multiple models, evaluates their accuracy, and saves the best model (`crowd_density_model.pkl`).
- `web_app.py`: The Flask server that serves the modern web interface and provides the API endpoint for real-time predictions.
- `static/` & `templates/`: Contains the styling, JavaScript logic, and HTML layout for the frontend.
- `ShanghaiTech/`: The dataset directory containing high and low-density images.

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/vedanttarate/Crowd-Density-Classification-Using-FFT-Machine-Learning.git
   cd Crowd-Density-Classification-Using-FFT-Machine-Learning
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   # On Windows
   .\venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   pip install Flask
   ```

4. **Train the Model (Optional):**
   *(If you want to retrain the model, make sure the `ShanghaiTech` dataset is present in the root folder).*
   ```bash
   python pipeline.py
   ```

5. **Run the Web App:**
   ```bash
   python web_app.py
   ```
   Open your browser and navigate to `http://localhost:5000` to interact with the classifier.
