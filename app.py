"""
CROWD DENSITY CLASSIFIER — GUI
Upload an image → see preprocessing steps → get prediction
"""

import tkinter as tk
from tkinter import filedialog, messagebox
import threading
import os
import numpy as np
import cv2
import joblib
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageTk

MODEL_PATH = "crowd_density_model.pkl"

# ============================================================
#  FEATURE EXTRACTION (same as pipeline.py)
# ============================================================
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

# ============================================================
#  GUI
# ============================================================
class CrowdDensityApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Crowd Density Classifier")
        self.root.geometry("1100x750")
        self.root.configure(bg="#1e1e2e")

        self.model_data = None
        self._build_ui()
        self._load_model()

    def _build_ui(self):
        # ── Header ──
        tk.Label(self.root, text="🔍 Crowd Density Classifier",
                 font=("Helvetica", 20, "bold"), bg="#1e1e2e", fg="#cdd6f4").pack(pady=(15, 5))
        tk.Label(self.root, text="FFT + ML Pipeline  |  ShanghaiTech Dataset",
                 font=("Helvetica", 10), bg="#1e1e2e", fg="#a6adc8").pack()

        # ── Buttons ──
        btn_frame = tk.Frame(self.root, bg="#1e1e2e")
        btn_frame.pack(pady=12)
        tk.Button(btn_frame, text="📂  Upload Image", font=("Helvetica", 12, "bold"),
                  bg="#89b4fa", fg="#1e1e2e", relief="flat", padx=20, pady=8,
                  command=self._upload_image).pack(side="left", padx=10)
        tk.Button(btn_frame, text="🔮  Predict", font=("Helvetica", 12, "bold"),
                  bg="#a6e3a1", fg="#1e1e2e", relief="flat", padx=20, pady=8,
                  command=self._predict).pack(side="left", padx=10)
        tk.Button(btn_frame, text="🗑  Clear", font=("Helvetica", 12, "bold"),
                  bg="#f38ba8", fg="#1e1e2e", relief="flat", padx=20, pady=8,
                  command=self._clear).pack(side="left", padx=10)

        # ── Result label ──
        self.result_var = tk.StringVar(value="Upload an image and click Predict")
        self.result_label = tk.Label(self.root, textvariable=self.result_var,
                                     font=("Helvetica", 16, "bold"),
                                     bg="#1e1e2e", fg="#cdd6f4")
        self.result_label.pack(pady=5)

        # ── Feature table ──
        self.feat_var = tk.StringVar(value="")
        tk.Label(self.root, textvariable=self.feat_var,
                 font=("Courier", 9), bg="#1e1e2e", fg="#a6adc8",
                 justify="left").pack()

        # ── Matplotlib canvas for preprocessing steps ──
        self.fig, self.axes = plt.subplots(2, 4, figsize=(13, 5))
        self.fig.patch.set_facecolor("#1e1e2e")
        for ax in self.axes.ravel():
            ax.axis("off")
            ax.set_facecolor("#1e1e2e")
        plt.tight_layout(pad=1.5)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=5)

        # ── Status bar ──
        self.status_var = tk.StringVar(value="Ready")
        tk.Label(self.root, textvariable=self.status_var,
                 font=("Helvetica", 9), bg="#313244", fg="#a6adc8",
                 anchor="w", relief="sunken").pack(fill="x", side="bottom")

        self.img_bgr = None

    def _load_model(self):
        if os.path.exists(MODEL_PATH):
            self.model_data = joblib.load(MODEL_PATH)
            self.status_var.set(f"Model loaded: {MODEL_PATH}")
        else:
            self.status_var.set("⚠  Model not found — run pipeline.py first")
            messagebox.showwarning("Model Missing",
                                   f"'{MODEL_PATH}' not found.\nRun pipeline.py first to train and save the model.")

    def _upload_image(self):
        path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")]
        )
        if not path:
            return
        self.img_bgr = cv2.imread(path)
        if self.img_bgr is None:
            messagebox.showerror("Error", "Could not read image.")
            return
        self.result_var.set("Image loaded — click Predict")
        self.result_label.config(fg="#cdd6f4")
        self.feat_var.set("")
        self._show_original(self.img_bgr)
        self.status_var.set(f"Loaded: {os.path.basename(path)}")

    def _show_original(self, img_bgr):
        for ax in self.axes.ravel():
            ax.cla(); ax.axis("off"); ax.set_facecolor("#1e1e2e")
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        self.axes[0, 0].imshow(rgb)
        self.axes[0, 0].set_title("Original", color="white", fontsize=9)
        self.canvas.draw()

    def _predict(self):
        if self.img_bgr is None:
            messagebox.showinfo("No Image", "Please upload an image first.")
            return
        if self.model_data is None:
            messagebox.showerror("No Model", "Model not loaded. Run pipeline.py first.")
            return
        self.status_var.set("Processing…")
        self.root.update_idletasks()
        threading.Thread(target=self._run_prediction, daemon=True).start()

    def _run_prediction(self):
        features, gray, blur, enhanced, edges, magnitude = extract_fft_features(self.img_bgr)
        feat_norm = self.model_data["scaler"].transform(features.reshape(1, -1))
        label = self.model_data["model"].predict(feat_norm)[0]

        self.root.after(0, lambda: self._update_ui(label, features, gray, blur, enhanced, edges, magnitude))

    def _update_ui(self, label, features, gray, blur, enhanced, edges, magnitude):
        if label == 1:
            self.result_var.set("🔴  Prediction: HIGH DENSITY")
            self.result_label.config(fg="#f38ba8")
        else:
            self.result_var.set("🟢  Prediction: LOW DENSITY")
            self.result_label.config(fg="#a6e3a1")

        feat_names = ["Spectral Energy", "High Freq Ratio", "Spectral Entropy", "Variance", "Edge Density"]
        lines = "  ".join(f"{n}: {v:.4f}" for n, v in zip(feat_names, features))
        self.feat_var.set(lines)

        # Preprocessing subplots
        steps = [
            (cv2.cvtColor(self.img_bgr, cv2.COLOR_BGR2RGB), "Original",          None),
            (gray,                                           "Grayscale",         "gray"),
            (blur,                                           "Gaussian (σ=2)",    "gray"),
            (enhanced,                                       "CLAHE",             "gray"),
            (enhanced.astype(np.float64) / 255.0,           "Normalized",        "gray"),
            (edges,                                          "Canny Edges",       "gray"),
            (magnitude,                                      "FFT Magnitude",     "jet"),
        ]
        axes_flat = self.axes.ravel()
        for ax in axes_flat:
            ax.cla(); ax.axis("off"); ax.set_facecolor("#1e1e2e")

        for ax, (img, title, cmap) in zip(axes_flat, steps):
            ax.imshow(img, cmap=cmap)
            ax.set_title(title, color="white", fontsize=8)

        # Last subplot: feature bar
        ax_feat = axes_flat[-1]
        ax_feat.axis("on")
        ax_feat.set_facecolor("#313244")
        feat_names_short = ["Sp.Energy", "HF Ratio", "Entropy", "Variance", "Edge Den."]
        colors = ["#f38ba8" if label == 1 else "#a6e3a1"] * 5
        ax_feat.barh(feat_names_short, features / (features.max() + 1e-10), color=colors)
        ax_feat.set_title("Feature Values (norm.)", color="white", fontsize=8)
        ax_feat.tick_params(colors="white", labelsize=7)
        for spine in ax_feat.spines.values():
            spine.set_edgecolor("#585b70")

        self.fig.tight_layout(pad=1.5)
        self.canvas.draw()
        self.status_var.set("Done.")

    def _clear(self):
        self.img_bgr = None
        self.result_var.set("Upload an image and click Predict")
        self.result_label.config(fg="#cdd6f4")
        self.feat_var.set("")
        for ax in self.axes.ravel():
            ax.cla(); ax.axis("off"); ax.set_facecolor("#1e1e2e")
        self.canvas.draw()
        self.status_var.set("Cleared.")

# ============================================================
#  ENTRY POINT
# ============================================================
if __name__ == "__main__":
    root = tk.Tk()
    app = CrowdDensityApp(root)
    root.mainloop()
