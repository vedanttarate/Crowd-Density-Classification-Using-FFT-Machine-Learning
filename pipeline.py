"""
CROWD DENSITY CLASSIFICATION USING FFT + MULTIPLE ML MODELS + ANN
End-to-end pipeline (Python equivalent of MATLAB script)
"""

import os
import glob
import numpy as np
import cv2
import joblib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, precision_recall_fscore_support

# ============================================================
#  DATASET PATHS
# ============================================================
DATASET = "ShanghaiTech"
HIGH_TRAIN = os.path.join(DATASET, "high_density", "train_data")
LOW_TRAIN  = os.path.join(DATASET, "low_density",  "train_data")
HIGH_TEST  = os.path.join(DATASET, "high_density", "test_data")
LOW_TEST   = os.path.join(DATASET, "low_density",  "test_data")

# ============================================================
#  FEATURE EXTRACTION
# ============================================================
def extract_fft_features(img_path):
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gray = cv2.resize(gray, (256, 256))
    blur = cv2.GaussianBlur(gray, (0, 0), 2)
    clahe = cv2.createCLAHE(clipLimit=0.02 * 255, tileGridSize=(8, 8))
    enhanced = clahe.apply(blur)
    edges = cv2.Canny(enhanced, 50, 150).astype(np.float64)

    F = np.fft.fft2(edges)
    Fshift = np.fft.fftshift(F)
    magnitude = np.log1p(np.abs(Fshift))

    spectral_energy = np.sum(magnitude ** 2)

    rows, cols = magnitude.shape
    crow, ccol = rows // 2, cols // 2
    Y_g, X_g = np.ogrid[:rows, :cols]
    dist = np.sqrt((X_g - ccol) ** 2 + (Y_g - crow) ** 2)
    high_mask = dist > 40
    high_freq_ratio = np.sum(magnitude[high_mask] ** 2) / (np.sum(magnitude ** 2) + 1e-10)

    p = magnitude.ravel() / (magnitude.sum() + 1e-10)
    spectral_entropy = -np.sum(p * np.log2(p + 1e-10))

    variance_feature = np.var(magnitude)
    edge_density = np.sum(edges > 0) / edges.size

    return np.array([spectral_energy, high_freq_ratio, spectral_entropy,
                     variance_feature, edge_density])

# ============================================================
#  STAGE 1: PREPROCESSING PIPELINE DEMO
# ============================================================
def stage1_preprocessing_demo():
    print("\n===========================================")
    print("  STAGE 1: PREPROCESSING PIPELINE DEMO")
    print("===========================================\n")

    files = sorted(glob.glob(os.path.join(HIGH_TRAIN, "*.jpg")))
    if not files:
        print("No demo image found. Skipping.")
        return

    original = cv2.imread(files[0])
    original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (256, 256))
    blur = cv2.GaussianBlur(resized, (0, 0), 2)
    clahe_obj = cv2.createCLAHE(clipLimit=0.02 * 255, tileGridSize=(8, 8))
    enhanced = clahe_obj.apply(blur)
    norm_img = enhanced.astype(np.float64) / 255.0
    edges = cv2.Canny(enhanced, 50, 150)
    fft_mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(edges.astype(np.float64)))))

    fig, axes = plt.subplots(3, 3, figsize=(15, 10))
    fig.suptitle("Preprocessing Pipeline", fontsize=14, fontweight="bold")
    steps = [
        (original_rgb, f"Step 0: Original\n{original.shape[0]}x{original.shape[1]}x{original.shape[2]}", None),
        (gray,         "Step 1: Grayscale\n0.2989R+0.5870G+0.1140B",                                      "gray"),
        (resized,      "Step 2: Resized 256×256",                                                          "gray"),
        (blur,         "Step 3: Gaussian Filter (σ=2)",                                                    "gray"),
        (enhanced,     "Step 4: CLAHE Enhanced",                                                           "gray"),
        (norm_img,     f"Step 5: Normalized [0,1]\nMin={norm_img.min():.3f} Max={norm_img.max():.3f}",    "gray"),
        (edges,        "Step 6: Canny Edge Detection",                                                     "gray"),
        (fft_mag,      "Step 7: 2D FFT Magnitude Spectrum",                                               "jet"),
    ]
    for ax, (img, title, cmap) in zip(axes.ravel(), steps):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.axis("off")
    axes.ravel()[-1].axis("off")
    plt.tight_layout()
    plt.savefig("stage1_preprocessing.png", dpi=100)
    plt.show()

    # CLAHE histogram comparison
    fig2, axes2 = plt.subplots(2, 2, figsize=(10, 8))
    fig2.suptitle("Effect of CLAHE on Contrast", fontsize=13, fontweight="bold")
    axes2[0, 0].imshow(resized, cmap="gray"); axes2[0, 0].set_title("Before CLAHE"); axes2[0, 0].axis("off")
    axes2[0, 1].hist(resized.ravel(), bins=256, color="gray"); axes2[0, 1].set_title("Histogram – Before CLAHE")
    axes2[0, 1].set_xlabel("Pixel Intensity"); axes2[0, 1].set_ylabel("Count"); axes2[0, 1].grid(True)
    axes2[1, 0].imshow(enhanced, cmap="gray"); axes2[1, 0].set_title("After CLAHE"); axes2[1, 0].axis("off")
    axes2[1, 1].hist(enhanced.ravel(), bins=256, color="gray"); axes2[1, 1].set_title("Histogram – After CLAHE")
    axes2[1, 1].set_xlabel("Pixel Intensity"); axes2[1, 1].set_ylabel("Count"); axes2[1, 1].grid(True)
    plt.tight_layout()
    plt.savefig("stage1_clahe_histogram.png", dpi=100)
    plt.show()

# ============================================================
#  STAGE 2: LOAD IMAGES & EXTRACT FEATURES
# ============================================================
def load_features(path, label):
    files = sorted(glob.glob(os.path.join(path, "*.jpg")))
    X, Y = [], []
    for f in files:
        X.append(extract_fft_features(f))
        Y.append(label)
        print(f"  [{'HIGH' if label == 1 else 'LOW'}] {os.path.basename(f)}")
    return np.array(X), np.array(Y)

def stage2_feature_extraction():
    print("\n===========================================")
    print("  STAGE 2: FEATURE EXTRACTION")
    print("===========================================\n")
    print("Processing HIGH density training images...")
    Xh, Yh = load_features(HIGH_TRAIN, 1)
    print("Processing LOW density training images...")
    Xl, Yl = load_features(LOW_TRAIN, 0)
    X_train = np.vstack([Xh, Xl])
    Y_train = np.concatenate([Yh, Yl])
    return X_train, Y_train

# ============================================================
#  STAGE 3: FEATURE COMPARISON & TREND ANALYSIS
# ============================================================
FEAT_NAMES = ["Spectral Energy", "High Freq Ratio", "Spectral Entropy", "Variance", "Edge Density"]

def stage3_feature_analysis(X_train, Y_train):
    print("\n===========================================")
    print("  STAGE 3: FEATURE COMPARISON & TRENDS")
    print("===========================================\n")

    hi = X_train[Y_train == 1]
    lo = X_train[Y_train == 0]
    hi_mean, hi_std = hi.mean(0), hi.std(0)
    lo_mean, lo_std = lo.mean(0), lo.std(0)

    print(f"{'Feature':<22}  {'High Mean':>12}  {'High Std':>12}  {'Low Mean':>12}  {'Low Std':>12}")
    print("-" * 70)
    for k, name in enumerate(FEAT_NAMES):
        print(f"{name:<22}  {hi_mean[k]:>12.4f}  {hi_std[k]:>12.4f}  {lo_mean[k]:>12.4f}  {lo_std[k]:>12.4f}")

    # Bar chart
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("Feature Comparison: High vs Low Crowd Density", fontsize=14, fontweight="bold")
    for k, (ax, name) in enumerate(zip(axes.ravel(), FEAT_NAMES)):
        vals = [hi_mean[k], lo_mean[k]]
        errs = [hi_std[k],  lo_std[k]]
        bars = ax.bar([0, 1], vals, color=[[0.85, 0.2, 0.2], [0.2, 0.5, 0.85]])
        ax.errorbar([0, 1], vals, yerr=errs, fmt="k.", linewidth=1.5, capsize=8)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["High Density", "Low Density"])
        ax.set_title(name, fontweight="bold"); ax.set_ylabel("Mean Value"); ax.grid(True)
        for j, (v, e) in enumerate(zip(vals, errs)):
            ax.text(j, v + e * 0.15 + max(vals) * 0.04, f"{v:.4f}", ha="center", fontsize=8, fontweight="bold")
    ax_info = axes.ravel()[-1]; ax_info.axis("off")
    ax_info.text(0.05, 0.80, "Feature Trend Summary", fontsize=12, fontweight="bold", transform=ax_info.transAxes)
    ax_info.text(0.05, 0.65, f"High density images: {len(hi)}", fontsize=10, transform=ax_info.transAxes)
    ax_info.text(0.05, 0.50, f"Low  density images: {len(lo)}", fontsize=10, transform=ax_info.transAxes)
    plt.tight_layout()
    plt.savefig("stage3_feature_comparison.png", dpi=100)
    plt.show()

    # Trend lines
    fig2, axes2 = plt.subplots(2, 3, figsize=(15, 8))
    fig2.suptitle("Feature Value Trends Across Images", fontsize=14, fontweight="bold")
    for k, (ax, name) in enumerate(zip(axes2.ravel(), FEAT_NAMES)):
        ax.plot(hi[:, k], "r-o", markersize=4, linewidth=1.2, label="High Density")
        ax.plot(lo[:, k], "b-s", markersize=4, linewidth=1.2, label="Low Density")
        ax.axhline(hi_mean[k], color="r", linestyle="--", linewidth=1.0)
        ax.axhline(lo_mean[k], color="b", linestyle="--", linewidth=1.0)
        ax.set_xlabel("Image Index"); ax.set_ylabel("Feature Value")
        ax.set_title(name, fontweight="bold"); ax.legend(fontsize=7); ax.grid(True)
    ax_info2 = axes2.ravel()[-1]; ax_info2.axis("off")
    ax_info2.text(0.05, 0.75, "Trend Lines per Image", fontsize=12, fontweight="bold", transform=ax_info2.transAxes)
    ax_info2.text(0.05, 0.58, "Solid: per-image values", fontsize=9, transform=ax_info2.transAxes)
    ax_info2.text(0.05, 0.44, "Dashed: class mean",      fontsize=9, transform=ax_info2.transAxes)
    ax_info2.text(0.05, 0.28, "Red = High Density",  color="r", fontsize=9, transform=ax_info2.transAxes)
    ax_info2.text(0.05, 0.14, "Blue = Low Density",  color="b", fontsize=9, transform=ax_info2.transAxes)
    plt.tight_layout()
    plt.savefig("stage3_feature_trends.png", dpi=100)
    plt.show()

# ============================================================
#  STAGE 4-5: NORMALIZE + LOAD TEST
# ============================================================
def stage4_normalize(X_train):
    scaler = StandardScaler()
    X_train_norm = scaler.fit_transform(X_train)
    return X_train_norm, scaler

def stage5_load_test(scaler):
    print("Processing HIGH density test images...")
    Xh, Yh = load_features(HIGH_TEST, 1)
    print("Processing LOW density test images...")
    Xl, Yl = load_features(LOW_TEST, 0)
    X_test = np.vstack([Xh, Xl])
    Y_test = np.concatenate([Yh, Yl])
    X_test_norm = scaler.transform(X_test)
    return X_test_norm, Y_test

# ============================================================
#  STAGE 6: TRAIN MODELS
# ============================================================
def stage6_train(X_train, Y_train):
    print("\n===========================================")
    print("  STAGE 6: ML MODEL TRAINING")
    print("===========================================\n")

    models = {
        "SVM":           SVC(kernel="rbf", probability=True),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "KNN":           KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Naive Bayes":   GaussianNB(),
        "Neural Network": MLPClassifier(hidden_layer_sizes=(50,) * 5, max_iter=50,
                                        activation="relu", solver="adam", random_state=42),
    }
    cv_supported = {"SVM", "KNN", "Decision Tree", "Naive Bayes"}
    trained, cv_accs = {}, {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, Y_train)
        trained[name] = model
        if name in cv_supported:
            cv = cross_val_score(model, X_train, Y_train, cv=5).mean() * 100
            cv_accs[name] = cv
            print(f"  {name} 5-Fold CV: {cv:.2f}%")
        else:
            cv_accs[name] = None

    return trained, cv_accs

# ============================================================
#  STAGE 7: EVALUATE
# ============================================================
def stage7_evaluate(trained, cv_accs, X_test, Y_test):
    print("\n========================================")
    print("      ML MODEL ACCURACY SUMMARY")
    print("========================================")
    print(f"{'Model':<16}  {'Test(%)':>8}  {'CV(%)':>8}")

    model_names = list(trained.keys())
    test_accs, all_preds = [], {}

    for name in model_names:
        pred = trained[name].predict(X_test)
        acc = (pred == Y_test).mean() * 100
        test_accs.append(acc)
        all_preds[name] = pred
        cv_str = f"{cv_accs[name]:.2f}" if cv_accs[name] is not None else "N/A"
        print(f"{name:<16}  {acc:>8.2f}  {cv_str:>8}")

    print("========================================\n")

    # Confusion matrices
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("Confusion Matrices – All Models", fontsize=14, fontweight="bold")
    for ax, name, acc in zip(axes.ravel(), model_names, test_accs):
        cm = confusion_matrix(Y_test, all_preds[name])
        disp = ConfusionMatrixDisplay(cm, display_labels=["Low", "High"])
        disp.plot(ax=ax, colorbar=False)
        ax.set_title(f"{name}  {acc:.2f}%", fontsize=9)
    plt.tight_layout()
    plt.savefig("stage7_confusion_matrices.png", dpi=100)
    plt.show()

    # Accuracy bar
    colors = [[0.20,0.60,0.80],[0.40,0.80,0.40],[0.80,0.40,0.20],
              [0.80,0.20,0.60],[0.60,0.60,0.20],[0.40,0.20,0.80]]
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    bars = ax2.bar(model_names, test_accs, color=colors)
    ax2.set_title("ML Model Accuracy Comparison", fontsize=13, fontweight="bold")
    ax2.set_ylabel("Accuracy (%)"); ax2.set_ylim(0, 115); ax2.grid(True)
    plt.xticks(rotation=15)
    for i, (bar, acc) in enumerate(zip(bars, test_accs)):
        ax2.text(bar.get_x() + bar.get_width() / 2, acc + 1.5, f"{acc:.2f}%",
                 ha="center", fontweight="bold", fontsize=9)
    plt.tight_layout()
    plt.savefig("stage7_accuracy_bar.png", dpi=100)
    plt.show()

    # Test vs CV
    cv_models = [(n, t, cv_accs[n]) for n, t in zip(model_names, test_accs) if cv_accs[n] is not None]
    cv_labels = [x[0] for x in cv_models]
    cv_data = np.array([[x[1], x[2]] for x in cv_models])
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    x = np.arange(len(cv_labels))
    ax3.bar(x - 0.2, cv_data[:, 0], 0.4, label="Test Accuracy",    color=[0.20, 0.60, 0.80])
    ax3.bar(x + 0.2, cv_data[:, 1], 0.4, label="5-Fold CV Accuracy", color=[0.90, 0.50, 0.20])
    ax3.set_xticks(x); ax3.set_xticklabels(cv_labels)
    ax3.set_title("Test vs Cross-Validation Accuracy", fontsize=13, fontweight="bold")
    ax3.set_ylabel("Accuracy (%)"); ax3.set_ylim(0, 115); ax3.legend(); ax3.grid(True)
    plt.tight_layout()
    plt.savefig("stage7_test_vs_cv.png", dpi=100)
    plt.show()

    # Per-class metrics for best model
    best_idx = int(np.argmax(test_accs))
    best_name = model_names[best_idx]
    best_pred = all_preds[best_name]
    prec, rec, f1, _ = precision_recall_fscore_support(Y_test, best_pred, labels=[0, 1])
    print(f"\nPer-Class Metrics ({best_name} – Best Model):")
    for i, cls in enumerate(["Low", "High"]):
        print(f"  {cls:<6}  Prec: {prec[i]*100:5.2f}%  Rec: {rec[i]*100:5.2f}%  F1: {f1[i]*100:5.2f}%")

    fig4, ax4 = plt.subplots(figsize=(6, 5))
    x = np.arange(2)
    ax4.bar(x - 0.25, prec * 100, 0.25, label="Precision",  color=[0.20, 0.60, 0.80])
    ax4.bar(x,        rec  * 100, 0.25, label="Recall",     color=[0.40, 0.80, 0.40])
    ax4.bar(x + 0.25, f1   * 100, 0.25, label="F1-Score",   color=[0.80, 0.20, 0.40])
    ax4.set_xticks(x); ax4.set_xticklabels(["Low", "High"])
    ax4.set_title(f"Per-Class Metrics: {best_name} (Best Model)", fontsize=13, fontweight="bold")
    ax4.set_ylabel("Score (%)"); ax4.set_ylim(0, 115); ax4.legend(); ax4.grid(True)
    plt.tight_layout()
    plt.savefig("stage7_per_class_metrics.png", dpi=100)
    plt.show()

    return best_name, test_accs[best_idx]

# ============================================================
#  MAIN
# ============================================================
if __name__ == "__main__":
    stage1_preprocessing_demo()

    X_train, Y_train = stage2_feature_extraction()
    stage3_feature_analysis(X_train, Y_train)

    X_train_norm, scaler = stage4_normalize(X_train)
    X_test_norm, Y_test  = stage5_load_test(scaler)
    print(f"\nTrain samples: {len(X_train_norm)}  |  Test samples: {len(X_test_norm)}\n")

    trained, cv_accs = stage6_train(X_train_norm, Y_train)
    best_name, best_acc = stage7_evaluate(trained, cv_accs, X_test_norm, Y_test)

    # Save best model (SVM by default, same as MATLAB)
    joblib.dump({"model": trained["SVM"], "scaler": scaler}, "crowd_density_model.pkl")
    print(f"\nBest Model: {best_name} ({best_acc:.2f}%)")
    print("Saved: crowd_density_model.pkl")
    print("ALL STAGES COMPLETE.")
