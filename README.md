# 👁️ VISION – Eye Gesture Recognition

### Machine Learning Based Eye State Classification

VISION is a computer vision and machine learning project that detects whether a person's eyes are open or closed using grayscale eye images.

The project explores eye-state classification as a foundation for future accessibility-focused eye-controlled computer interaction.

## 🎯 Project Objective

The objective of VISION is to build a machine learning system that can distinguish between open and closed eyes and investigate its ability to generalize to previously unseen individuals.

## 📂 Dataset

- Total images: 4,000
- Open-eye images: 2,000
- Closed-eye images: 2,000
- Total subjects: 16
- Image format: Grayscale

## 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- OpenCV
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## ⚙️ Methodology

1. Dataset organization and exploration.
2. Image resizing to 64 × 64 pixels.
3. Grayscale image processing and normalization.
4. Flattening images into 4,096 pixel features.
5. Baseline evaluation using a Dummy Classifier.
6. Decision Tree classification.
7. Subject-wise train-test evaluation.
8. Five-fold subject-wise cross-validation.
9. Decision Tree and Random Forest comparison.
10. Feature importance visualization and error analysis.

## 📊 Experimental Results

### Subject-wise Test Evaluation

The Decision Tree achieved 91.35% accuracy on a test set containing two previously unseen subjects.

### Five-Fold Subject-Wise Cross-Validation

| Metric | Decision Tree | Random Forest |
|---|---:|---:|
| Mean Accuracy | 74.03% | 80.74% |
| Balanced Accuracy | 79.90% | 86.87% |
| F1-score | 77.49% | 82.49% |

Random Forest achieved better average performance across the three evaluation metrics. Both models showed considerable variation across folds.

## 📈 Visualizations

The `results/` directory contains:
- Model comparison graphs.
- Cross-validation performance visualization.
- Random Forest feature importance heatmap.

## 🔍 Error Analysis

Ten incorrectly classified images were visually inspected using out-of-fold predictions.

Observed variations included lighting, reflections, eyelid appearance, image quality and eyeglasses.

## 🚀 Future Improvements

- Real-time eye tracking using a webcam.
- Eye gesture recognition.
- Customizable pause and resume gestures.
- Accessibility-focused computer control.
- Improved subject-independent model performance.
- Integration with a SafeGaze interaction system.

## 👩‍💻 Project Information

**Project:** VISION – Eye Gesture Recognition

**Domain:** Artificial Intelligence, Machine Learning and Computer Vision

**Developer:** Prerna Bagul

**Project Status:** Experimental eye-state classification prototype.

## ⚠️ Limitations

The current implementation focuses on classifying static eye images into open and closed categories. It does not yet provide complete real-time eye-controlled computer interaction.

The cross-validation results also show substantial variation across subjects, indicating that further improvements are needed for reliable real-world use.
