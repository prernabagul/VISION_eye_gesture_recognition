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

## Brief 2 – Model Error Analysis and Improvement

### Objective
Investigate incorrect predictions, evaluate model performance across subjects, and test techniques to improve eye classification.

### Error Analysis
- Baseline incorrect predictions: 32
- All 32 errors belonged to subject s0014.
- All errors involved Open Eyes being classified as Closed Eyes.
- 30 incorrect examples were collected for detailed inspection.

### Group-wise Evaluation

| Subject | Test Images | Accuracy |
|---|---:|---:|
| s0014 | 563 | 94.32% |
| s0015 | 61 | 100% |

Subject s0015 contained only Closed Eyes examples, so its Open Eyes performance could not be evaluated.

### Model Improvements

| Experiment | Accuracy | Incorrect Predictions |
|---|---:|---:|
| Baseline Random Forest | 94.87% | 32 |
| Class Balancing | 95.35% | 29 |
| CLAHE Preprocessing | 97.92% | 13 |
| CLAHE + Class Balancing | 97.28% | 17 |
| Hyperparameter Tuning | 97.92% | 13 |

CLAHE was the most effective individual improvement, reducing incorrect predictions from 32 to 13.

### Five-Fold Subject-wise Cross-validation

| Metric | Baseline | CLAHE |
|---|---:|---:|
| Mean Accuracy | 80.74% | 84.19% |
| Mean Balanced Accuracy | 86.87% | 88.93% |
| Mean F1 | 82.49% | 84.23% |

CLAHE improved all three average metrics, although performance varied considerably across folds.

### Limitations
- The dataset contains only 16 subjects.
- Performance varies across unseen subjects.
- Some open-eye images are still misclassified.
- Further testing on a larger and more diverse dataset is required.

The current system classifies static eye images. It is not yet a real-time eye-controlled accessibility system.
