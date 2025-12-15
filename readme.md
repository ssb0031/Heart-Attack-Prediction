# Heart Attack Prediction using Neural Networks and Ensemble Models

## 📋 Project Overview
A comprehensive machine learning pipeline for heart disease and heart attack prediction using multiple datasets and various ML models. This project implements data preprocessing, neural networks (PyTorch & TabNet), and ensemble methods (XGBoost, LightGBM, CatBoost) to predict cardiovascular risks with robust evaluation metrics.

## 🚀 Features
- **Multi-Dataset Support**: Processes Cleveland Heart Disease, Heart Disease UCI, and Heart Attack Prediction datasets
- **Advanced Preprocessing**: Automated feature engineering, missing value handling, and categorical encoding
- **Model Comparison**: Neural Networks vs. Gradient Boosting vs. TabNet architectures
- **Comprehensive Evaluation**: Accuracy, AUC-ROC, Precision, Recall, F1-score, and confusion matrices
- **Class Imbalance Handling**: Weighted loss functions and balanced class weights

## 📊 Datasets
1. **Cleveland Heart Disease** (`data.csv`): 303 samples, 13 features
2. **Heart Disease UCI** (`heart.csv`): 303 samples, 13 features  
3. **Heart Attack Prediction** (`heart_attack_prediction_dataset.csv`): 8763 samples, 24 features

## 🏗️ Model Architectures
- **PyTorch Neural Network**: 4-layer DNN with BatchNorm and Dropout
- **TabNet**: Attention-based interpretable deep learning
- **XGBoost**: Gradient boosting with tree-based learning
- **LightGBM**: Gradient boosting framework for efficiency
- **CatBoost**: Gradient boosting with categorical feature support

## 📈 Results
| Dataset | Accuracy | AUC-ROC | Best Model |
|---------|----------|---------|------------|
| Cleveland | 86.44% | 0.8835 | CatBoost |
| Heart UCI | 81.97% | 0.8929 | CatBoost |
| Heart Attack | 56.36% | 0.5234 | XGBoost |

## 🛠️ Installation
```bash
# Clone repository
git clone https://github.com/yourusername/heart-attack-prediction.git
cd heart-attack-prediction

# Install dependencies
pip install -r requirements.txt

# Run Jupyter notebook
jupyter notebook nm-hap.ipynb