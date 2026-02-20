# Time Series Classification - Plane Dataset

**Authors:** Ziddi, Giovanni Contento  
**Course:** High Dimensional Time Series  
**Date:** February 2026

Classification of time series data using the UCR/UEA Plane dataset with advanced time series analysis techniques and machine learning methods.

## 📋 Project Overview

This project implements time series classification on the **Plane dataset** from the UCR Time Series Classification Archive. The dataset contains time series representing different types of aircraft sounds, and the task is to classify them correctly.

The project explores:
- **Exploratory Data Analysis**: Visualization and statistical analysis of time series
- **Time Series Similarity Measures**: Dynamic Time Warping (DTW) and variants
- **Feature Engineering**: Time series feature extraction
- **Classification Models**: Machine learning approaches for time series classification
- **Model Evaluation**: Performance metrics and comparison

## 🎯 Dataset: Plane

The **Plane dataset** consists of:
- **Time series data**: Audio recordings of different aircraft types
- **Binary classification**: Distinguishing between two classes of planes
- **UCR/UEA Archive**: Standard benchmark for time series classification

### Dataset Characteristics
- **Training samples**: ~100+ time series
- **Test samples**: ~100+ time series  
- **Series length**: Fixed-length univariate time series
- **Classes**: 2 (binary classification)

## 📁 Project Structure

```
TimeSeries_Exam/
├── README.md                      # Project documentation
└── Exam_ZIDDI_CONTENTO.ipynb     # Main analysis notebook
```

## 🚀 Getting Started

### Prerequisites

```bash
pip install tslearn scikit-learn numpy pandas matplotlib seaborn jupyter
```

### Key Libraries

- **tslearn**: Time series machine learning (DTW, clustering, classification)
- **scikit-learn**: Machine learning algorithms and preprocessing
- **numpy/pandas**: Data manipulation
- **matplotlib/seaborn**: Visualization

### Running the Notebook

```bash
cd TimeSeries_Exam
jupyter notebook Exam_ZIDDI_CONTENTO.ipynb
```

## 🔧 Methods Implemented

### 1. Data Loading & Exploration
- Load Plane dataset from UCR/UEA archive using `tslearn`
- Visualize sample time series from both classes
- Analyze statistical properties (mean, variance, length)

### 2. Time Series Similarity Measures

**Dynamic Time Warping (DTW)**
- Non-linear alignment of time series
- Handles temporal distortions and different speeds
- Optimal warping path computation

**Variants**:
- Standard DTW
- DTW with Sakoe-Chiba band (global constraint)
- DTW with Itakura parallelogram
- Soft-DTW (differentiable variant)

### 3. Classification Approaches

**k-Nearest Neighbors (k-NN)**
- Distance-based classification
- DTW as distance metric
- Cross-validation for hyperparameter tuning

**Time Series Forest / Random Forest**
- Feature-based classification
- Interval features extraction
- Ensemble learning

**Deep Learning (if applicable)**
- Convolutional Neural Networks for time series
- Recurrent architectures (LSTM/GRU)

### 4. Evaluation Metrics
- **Accuracy**: Overall classification performance
- **Confusion Matrix**: Class-wise performance analysis
- **F1 Score**: Balance of precision and recall
- **ROC-AUC**: Classification threshold analysis

## 📊 Key Concepts

### Dynamic Time Warping (DTW)

DTW finds optimal alignment between two time series by minimizing cumulative distance:

```
DTW(X, Y) = min Σ d(x_i, y_j)
```

where the path satisfies boundary, continuity, and monotonicity constraints.

### Time Series Features

Common features for classification:
- **Statistical**: Mean, variance, min, max, quantiles
- **Temporal**: Auto-correlation, trend, seasonality
- **Frequency**: FFT coefficients, spectral energy
- **Shape**: Peaks, valleys, slopes, curvature

### Classification Pipeline

```
Raw Time Series → Preprocessing → Feature Extraction / DTW Distance → Classifier → Predictions
```

## 📈 Expected Results

**Typical Performance on Plane Dataset:**

| Method | Accuracy | Notes |
|--------|----------|-------|
| 1-NN DTW | ~95-98% | Strong baseline for time series |
| Random Forest | ~90-95% | With good feature engineering |
| DTW + k-NN | ~95-98% | k=3-5 typically optimal |

The Plane dataset is relatively simple, so high accuracy is achievable with proper DTW-based methods.

## 🔍 Analysis Components

### Exploratory Analysis
- Class distribution
- Time series length and variability
- Visual comparison of typical examples per class
- Statistical summaries

### Distance Matrix Analysis
- Compute DTW distance between all pairs
- Visualize distance matrix as heatmap
- Analyze within-class vs between-class distances

### Model Comparison
- Compare multiple classification approaches
- Hyperparameter tuning for each method
- Cross-validation for robust evaluation

## 📚 References

- **UCR Time Series Archive**: [UCR/UEA Archive](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/)
- **tslearn Library**: [tslearn Documentation](https://tslearn.readthedocs.io/)
- **Dynamic Time Warping**: Sakoe & Chiba (1978)
- **Time Series Classification Review**: Bagnall et al. (2017)

## 🎯 Key Findings

1. **DTW Effectiveness**: DTW significantly outperforms Euclidean distance for time series classification
2. **Constraint Benefits**: Global constraints (Sakoe-Chiba, Itakura) can improve both speed and accuracy
3. **Feature Engineering**: Proper feature extraction enables effective use of standard classifiers
4. **k-NN Performance**: Simple k-NN with DTW often matches or exceeds complex models

## 💡 Possible Extensions

- **Multi-class Problems**: Extend to datasets with more than 2 classes
- **Warping Path Analysis**: Interpret learned alignments
- **Shapelet Discovery**: Find discriminative sub-sequences
- **Deep Learning**: Compare with 1D CNNs and RNNs
- **Ensemble Methods**: Combine multiple time series classifiers

---

**License:** MIT  
**Contact:** For questions or contributions, please open an issue.
