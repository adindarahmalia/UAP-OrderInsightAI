# OrderInsight AI
### Intelligent E-Commerce Delivery Delay Prediction System

An AI-powered web application for predicting e-commerce delivery delays using **Multilayer Perceptron (MLP)** and **TabNet** deep learning models.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Project Objectives](#project-objectives)
4. [Dataset Description](#dataset-description)
5. [Data Preprocessing and Feature Engineering](#data-preprocessing-and-feature-engineering)
6. [Model Architecture](#model-architecture)
7. [Model Training](#model-training)
8. [Model Performance Comparison](#model-performance-comparison)
9. [Error Analysis](#error-analysis)
10. [Web Application Features](#web-application-features)
11. [Installation and Setup](#installation-and-setup)
12. [Usage Guide](#usage-guide)
13. [Project Structure](#project-structure)
14. [Technologies](#technologies)
15. [Limitations and Future Improvements](#limitations-and-future-improvements)
16. [References](#references)
17. [Author](#author)

---

## 1. Project Overview

**OrderInsight AI** is a machine learning application designed to predict whether an e-commerce order will arrive later than its estimated delivery date.

The project implements and compares two deep learning architectures:

- Multilayer Perceptron (MLP)
- TabNet

Both models are trained and evaluated using the Olist Brazilian E-Commerce Public Dataset.

The application provides an interactive dashboard, delivery delay prediction, and model performance comparison through a Streamlit web interface.

**Project Information**

| Attribute | Description |
|---|---|
| Project Name | OrderInsight AI |
| Category | Machine Learning / Deep Learning |
| Data Type | Tabular |
| Dataset | Olist Brazilian E-Commerce |
| Models | MLP and TabNet |
| Framework | PyTorch |
| Web Application | Streamlit |
| Main Evaluation Metric | F1-Score |

## 2. Problem Statement

Delivery delays are an important challenge in e-commerce because they can affect customer satisfaction and the overall shopping experience.

Historical order data contains information about purchase time, approval duration, product characteristics, shipping costs, and seller locations.

OrderInsight AI explores whether these features can help identify orders that are likely to be delivered later than their estimated delivery dates.

The project focuses on a binary classification problem:

- **On-time (0):** Actual delivery is on or before the estimated delivery date.
- **Late (1):** Actual delivery occurs after the estimated delivery date.

## 3. Project Objectives

- Develop a deep learning-based delivery delay prediction system.
- Implement MLP and TabNet architectures for tabular classification.
- Apply preprocessing and feature engineering to historical e-commerce data.
- Handle class imbalance during model development.
- Compare model performance using multiple evaluation metrics.
- Develop an interactive web application for predictions and model analysis.

## 4. Dataset Description

### Dataset Source

**Olist Brazilian E-Commerce Public Dataset**

Source: [Kaggle - Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

The dataset contains information about Brazilian e-commerce transactions, including orders, customers, products, sellers, and order items.

### Dataset Composition

The original dataset contains nine CSV files:

| Dataset | Description |
|---|---|
| Customers | Customer information and location |
| Geolocation | Brazilian geographic information |
| Order Items | Products purchased within each order |
| Payments | Payment information |
| Reviews | Customer reviews |
| Orders | Order status and timestamps |
| Products | Product attributes |
| Sellers | Seller information and location |
| Category Translation | Product category translations |

### Modeling Dataset

After applying the target construction and data validity rules, the modeling cohort contains:

| Attribute | Value |
|---|---:|
| Valid Orders | 96,450 |
| On-time Orders | 88,627 |
| Late Orders | 7,823 |
| Late Rate | 8.11% |
| On-time Rate | 91.89% |

Only delivered orders with valid approval, actual delivery, and estimated delivery timestamps are included.

Orders with missing required timestamps or an estimated delivery timestamp earlier than the approval timestamp are excluded, along with orders that do not satisfy the delivered-order criteria.

### Target Variable

The target is constructed by comparing actual delivery with estimated delivery:

- `0` = On-time
- `1` = Late

The target is not used as an input feature.

### Prediction Scenario

The intended prediction scenario is after order approval and before shipment.

Payment features are excluded because their availability at the intended prediction time could not be reliably established. Post-outcome information is also excluded to prevent target leakage.

## 5. Data Preprocessing and Feature Engineering

The preprocessing pipeline combines information from orders, order items, products, sellers, and customers.

### Feature Engineering

The final modeling dataset contains 15 input features:

| No. | Feature | Type |
|---:|---|---|
| 1 | purchase_hour | Numerical |
| 2 | purchase_dayofweek | Numerical |
| 3 | purchase_month | Numerical |
| 4 | purchase_day | Numerical |
| 5 | approval_duration_hours | Numerical |
| 6 | item_count | Numerical |
| 7 | total_price | Numerical |
| 8 | total_freight | Numerical |
| 9 | unique_product_count | Numerical |
| 10 | unique_seller_count | Numerical |
| 11 | avg_product_weight_g | Numerical |
| 12 | avg_product_volume_cm3 | Numerical |
| 13 | seller_state_count | Numerical |
| 14 | customer_state | Categorical |
| 15 | seller_state | Categorical |

### Aggregation

Order item information is aggregated into order-level features, including:

- Total number of items.
- Total product price.
- Total freight cost.
- Number of unique products and sellers.
- Average product weight and volume.
- Number of unique seller states.

Missing product weight values are handled consistently between training and inference.

### Dataset Splitting

The dataset is divided using stratified splitting with random state 42.

| Split | Records | Percentage |
|---|---:|---:|
| Training | 67,515 | 70% |
| Validation | 14,468 | 15% |
| Testing | 14,467 | 15% |
| **Total** | **96,450** | **100%** |

## 6. Model Architecture

Two deep learning models are implemented using PyTorch.

### 6.1 Multilayer Perceptron (MLP)

MLP is a feedforward neural network consisting of fully connected layers.

Architecture:

```text
Input Layer (15 Features)
        |
Linear (128)
        |
ReLU
        |
Dropout (0.3)
        |
Linear (64)
        |
ReLU
        |
Dropout (0.3)
        |
Linear (1)
        |
Sigmoid
        |
Binary Classification
```

MLP uses numerical preprocessing and categorical encoding before training.

### 6.2 TabNet

TabNet is a deep learning architecture designed for tabular data. It uses sequential attention mechanisms to select relevant features during the learning process.

Configuration:

| Parameter | Value |
|---|---:|
| n_d | 16 |
| n_a | 16 |
| n_steps | 3 |
| gamma | 1.3 |
| lambda_sparse | 0.0001 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Mask Type | Sparsemax |
| Batch Size | 256 |
| Virtual Batch Size | 128 |

Categorical features are handled using TabNet categorical embeddings.

## 7. Model Training

Both models use the training and validation datasets for model development.

| Parameter | MLP | TabNet |
|---|---:|---:|
| Maximum Epochs | 50 | 50 |
| Batch Size | 256 | 256 |
| Learning Rate | 0.001 | 0.001 |
| Optimizer | Adam | Adam |
| Early Stopping Patience | 10 | 10 |
| Random State | 42 | 42 |
| Best Epoch | 26 | 35 |

### Class Imbalance Handling

The target distribution is imbalanced, with late orders representing only 8.11% of the dataset.

MLP uses weighted binary cross-entropy through `pos_weight`.

TabNet uses its configured training weights without explicit class weighting.

### Threshold Optimization

The classification threshold is tuned using validation data rather than the test set.

The selected threshold maximizes validation F1-score, with precision and proximity to 0.50 used as tie-breakers.

| Model | Selected Threshold |
|---|---:|
| MLP | 0.68 |
| TabNet | 0.62 |

The final test metrics are calculated using these selected thresholds.

## 8. Model Performance Comparison

The following results represent the final evaluation on the test dataset after threshold optimization.

| Metric | MLP | TabNet |
|---|---:|---:|
| Accuracy | 0.8658 | 0.8185 |
| Precision | 0.2475 | 0.2104 |
| Recall | 0.3214 | 0.4501 |
| F1-Score | 0.2797 | 0.2868 |
| ROC-AUC | 0.7358 | 0.7069 |
| Average Precision | 0.2260 | 0.1977 |

### Performance Visualization

**ROC Curve Comparison**

![ROC Curve Comparison](results/figures/roc_curve_comparison.png)

**Precision-Recall Curve**

![Precision Recall Curve](results/figures/precision_recall_curve.png)

### Confusion Matrices

**MLP**

![MLP Confusion Matrix](results/figures/mlp_confusion_matrix.png)

**TabNet**

![TabNet Confusion Matrix](results/figures/tabnet_confusion_matrix.png)

### Model Comparison Discussion

MLP achieves better accuracy, precision, ROC-AUC, and Average Precision.

TabNet achieves better recall and F1-score.

TabNet is selected as the primary model because the project prioritizes identifying potentially late orders while balancing precision and recall through F1-score.

MLP remains available as an alternative model because it performs better on several other evaluation metrics.

## 9. Error Analysis

The confusion matrices provide additional insight into model behavior.

| Result | MLP | TabNet |
|---|---:|---:|
| True Negative | 12,148 | 11,313 |
| False Positive | 1,146 | 1,981 |
| False Negative | 796 | 645 |
| True Positive | 377 | 528 |

TabNet identifies 151 more late orders than MLP, with 151 fewer false negatives.

However, TabNet also produces 835 more false positives.

This indicates that TabNet is more sensitive to potentially late orders, but its predictions also require careful interpretation.

The relatively low precision of both models indicates that further improvements are needed before the system could be used in a production decision-making environment.

## 10. Web Application Features

OrderInsight AI provides an interactive Streamlit application with the following sections:

### Dashboard

- Overview of the modeling dataset.
- Total valid orders.
- On-time and late order statistics.
- Delivery status distribution.
- Model performance summary.

### Delivery Prediction

- Interactive order input form.
- Purchase and approval date/time selection.
- Customer state selection.
- Product and seller selection.
- Automatic product attribute retrieval.
- Support for multiple order items.
- MLP prediction.
- TabNet prediction.
- Side-by-side prediction comparison.

### Model Comparison

- Evaluation metric comparison.
- Classification threshold information.
- Confusion matrices.
- ROC curve.
- Precision-recall curve.
- Model performance interpretation.

### About Project

Provides information about the project, dataset, methodology, and modeling approach.

## 11. Installation and Setup

### Prerequisites

- Python 3.13
- Git
- pip
- Windows, Linux, or macOS

### Clone Repository

```bash
git clone https://github.com/adindarahmalia/UAP-OrderInsightAI.git
cd UAP-OrderInsightAI
```

### Create Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install Dependencies

For local development with NVIDIA GPU and CUDA 13.0:

```powershell
pip install -r requirements-local.txt
```

For CPU-only environments:

```bash
pip install -r requirements.txt
```

### Run Application

Windows PowerShell:

```powershell
$env:PYTHONPATH = (Get-Location).Path
streamlit run app/main.py
```

The application will be available at:

```text
http://localhost:8501
```

## 12. Usage Guide

1. Install the required dependencies.
2. Run the Streamlit application.
3. Open the Dashboard to review dataset statistics and model performance.
4. Navigate to Delivery Prediction.
5. Enter order purchase and approval information.
6. Select the customer state.
7. Add one or more products and their corresponding sellers.
8. Enter product prices and freight costs.
9. Select MLP, TabNet, or both models.
10. Run the prediction and review the results.
11. Open Model Comparison to examine model performance.

The application uses the included trained model files and reference dataset.

## 13. Project Structure

```text
OrderInsightAI/
â”‚
â”œâ”€â”€ app/
â”‚   â”œâ”€â”€ main.py
â”‚   â”œâ”€â”€ static/
â”‚   â”‚   â””â”€â”€ style.css
â”‚   â”œâ”€â”€ utils/
â”‚   â”‚   â”œâ”€â”€ order_features.py
â”‚   â”‚   â”œâ”€â”€ prediction.py
â”‚   â”‚   â””â”€â”€ reference_data.py
â”‚   â””â”€â”€ views/
â”‚       â”œâ”€â”€ delivery_prediction.py
â”‚       â””â”€â”€ model_comparison.py
â”‚
â”œâ”€â”€ data/
â”‚   â””â”€â”€ raw/
â”‚       â””â”€â”€ olist.zip
â”‚
â”œâ”€â”€ models/
â”‚   â”œâ”€â”€ mlp/
â”‚   â”‚   â”œâ”€â”€ best_model.pth
â”‚   â”‚   â”œâ”€â”€ preprocessor.joblib
â”‚   â”‚   â””â”€â”€ training_config.json
â”‚   â””â”€â”€ tabnet/
â”‚       â”œâ”€â”€ best_model.zip
â”‚       â”œâ”€â”€ preprocessor.joblib
â”‚       â””â”€â”€ training_config.json
â”‚
â”œâ”€â”€ results/
â”‚   â”œâ”€â”€ figures/
â”‚   â”œâ”€â”€ metrics/
â”‚   â””â”€â”€ reports/
â”‚
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ evaluation/
â”‚   â”œâ”€â”€ models/
â”‚   â””â”€â”€ preprocessing/
â”‚
â”œâ”€â”€ tests/
â”‚
â”œâ”€â”€ .gitignore
â”œâ”€â”€ README.md
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ requirements-local.txt
â”œâ”€â”€ test_mlp_gpu.py
â””â”€â”€ test_tabnet_gpu.py
```

## 14. Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| PyTorch-TabNet | TabNet implementation |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Scikit-learn | Preprocessing and evaluation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Streamlit | Web application |
| Joblib | Preprocessor serialization |
| Git & GitHub | Version control and project repository |

## 15. Limitations and Future Improvements

### Current Limitations

- The modeling cohort contains delivered orders, so the model learns lateness among completed deliveries rather than directly validating outcomes for active orders.
- Both models have relatively low precision.
- TabNet produces more false positives than MLP.
- The model uses historical data and may not fully represent future operational conditions.
- Predictions should be interpreted as model estimates, not guaranteed delivery outcomes.

### Future Improvements

- Explore additional tabular deep learning architectures.
- Improve minority-class prediction performance.
- Investigate probability calibration.
- Evaluate additional feature engineering strategies.
- Improve model interpretability.
- Validate performance on newer and independent datasets.
- Monitor model performance after deployment.

## 16. References

1. Olist. *Brazilian E-Commerce Public Dataset by Olist*. Kaggle.
   https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

2. Arik, S. Ã–., & Pfister, T. (2021). *TabNet: Attentive Interpretable Tabular Learning*. Proceedings of the AAAI Conference on Artificial Intelligence.

3. PyTorch Documentation.
   https://pytorch.org/docs/

4. Streamlit Documentation.
   https://docs.streamlit.io/

5. Scikit-learn Documentation.
   https://scikit-learn.org/stable/

## 17. Author

**Adinda Rahmalia Jelita**

Informatics Engineering Student
Universitas Muhammadiyah Malang

GitHub: [@adindarahmalia](https://github.com/adindarahmalia)

---

**Project:** OrderInsight AI
**Academic Context:** Final Practical Examination (UAP) â€” Machine Learning
**Repository:** https://github.com/adindarahmalia/UAP-OrderInsightAI

