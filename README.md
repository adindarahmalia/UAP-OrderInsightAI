# 📦 OrderInsight AI

### Intelligent E-Commerce Delivery Delay Prediction System

**An AI-powered web application for predicting e-commerce delivery delays using Multilayer Perceptron (MLP) and TabNet deep learning models.**

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://uap-orderinsightai-bjtfgydnfzhslxoxqzfdm2.streamlit.app/)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/adindarahmalia/UAP-OrderInsightAI)

![Python](https://img.shields.io/badge/Python-3.13+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Deployment-Live-success?style=flat-square)

---



---

## 📑 Table of Contents

1. [Project Overview](#-1-project-overview)
2. [Problem Statement](#-2-problem-statement)
3. [Project Objectives](#-3-project-objectives)
4. [Dataset Description](#-4-dataset-description)
5. [Data Preprocessing and Feature Engineering](#-5-data-preprocessing-and-feature-engineering)
6. [Model Architecture](#-6-model-architecture)
7. [Model Training](#-7-model-training)
8. [Model Performance Comparison](#-8-model-performance-comparison)
9. [Detailed Performance Analysis](#-9-detailed-performance-analysis)
10. [Web Application Features](#-10-web-application-features)
11. [Installation and Setup](#-11-installation-and-setup)
12. [Usage Guide](#-12-usage-guide)
13. [Project Structure](#-13-project-structure)
14. [Technologies Used](#-14-technologies-used)
15. [Limitations and Future Improvements](#-15-limitations-and-future-improvements)
16. [References](#-16-references)
17. [Author](#-17-author)

---

## 🚀 1. Project Overview

**OrderInsight AI** is a deep learning-based application developed to predict whether an e-commerce order is likely to arrive later than its estimated delivery date.

The project focuses on applying and comparing two deep learning architectures for tabular classification:

- **Multilayer Perceptron (MLP)**
- **TabNet**

Both models are trained and evaluated using the **Olist Brazilian E-Commerce Public Dataset**, which contains historical information about Brazilian e-commerce transactions.

The trained models are integrated into an interactive web application built with Streamlit. The application allows users to explore delivery statistics, compare model performance, and generate delivery delay predictions using order-related information.

### Project Information

| Attribute | Description |
|---|---|
| Project Name | OrderInsight AI |
| Project Category | Machine Learning / Deep Learning |
| Data Type | Tabular |
| Dataset | Olist Brazilian E-Commerce |
| Classification Type | Binary Classification |
| Models | MLP and TabNet |
| Deep Learning Framework | PyTorch |
| Web Framework | Streamlit |
| Main Evaluation Metric | F1-Score |
| Deployment Platform | Streamlit Community Cloud |
| Project Status | Deployed and Tested |

### Live Application

Explore the deployed application:

**[🚀 Launch OrderInsight AI](https://uap-orderinsightai-bjtfgydnfzhslxoxqzfdm2.streamlit.app/)**

Source code:

**[📂 View GitHub Repository](https://github.com/adindarahmalia/UAP-OrderInsightAI)**

---

## 🎯 2. Problem Statement

Delivery delays are an important challenge in e-commerce. Late deliveries can negatively affect customer satisfaction, customer trust, and the overall shopping experience.

Historical e-commerce transaction data contains various attributes that may help identify potential delivery delays, including:

- Purchase date and time.
- Order approval duration.
- Number of purchased items.
- Product prices and freight costs.
- Product characteristics.
- Seller and customer locations.

OrderInsight AI explores how these historical features can be used by deep learning models to identify orders that may arrive later than their estimated delivery dates.

The problem is formulated as a **binary classification task**.

| Class | Label | Description |
|---|---:|---|
| On-time | 0 | Actual delivery occurs on or before the estimated delivery date. |
| Late | 1 | Actual delivery occurs after the estimated delivery date. |

The main challenge is identifying late orders despite the imbalance between on-time and late delivery observations.

The project therefore compares MLP and TabNet using multiple evaluation metrics, with particular attention to recall and F1-score.

---

## 🎯 3. Project Objectives

The main objectives of OrderInsight AI are:

1. Develop a deep learning-based system for e-commerce delivery delay prediction.
2. Implement MLP and TabNet architectures for tabular classification.
3. Process historical e-commerce transaction data into an order-level modeling dataset.
4. Apply data preprocessing and feature engineering techniques.
5. Address class imbalance during model development.
6. Optimize classification thresholds using validation data.
7. Evaluate both models using multiple classification metrics.
8. Analyze the strengths and weaknesses of each architecture.
9. Build an interactive web application for prediction and model comparison.
10. Deploy the application through a publicly accessible web platform.

---

## 📊 4. Dataset Description

### 4.1 Dataset Source

**Olist Brazilian E-Commerce Public Dataset**

Source: [Kaggle - Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

The dataset contains information about Brazilian e-commerce transactions, including customers, sellers, orders, products, payments, reviews, and geographic information.

The original dataset consists of nine CSV files.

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

### 4.2 Modeling Dataset

After applying data validation and target construction rules, the final modeling cohort contains **96,450 valid delivered orders**.

#### Dataset Statistics

| Attribute | Value |
|---|---:|
| Total Valid Orders | 96,450 |
| On-time Orders | 88,627 |
| Late Orders | 7,823 |
| On-time Rate | 91.89% |
| Late Rate | 8.11% |

#### Target Distribution

| Delivery Status | Records | Percentage |
|---|---:|---:|
| On-time | 88,627 | 91.89% |
| Late | 7,823 | 8.11% |
| **Total** | **96,450** | **100%** |

The target distribution indicates a class imbalance because late deliveries represent a smaller proportion of the dataset.

### 4.3 Data Validity Rules

The modeling cohort includes delivered orders that satisfy the following conditions:

- The order meets the delivered-order criteria.
- The approval timestamp is available.
- The actual delivery timestamp is available.
- The estimated delivery timestamp is available.
- The estimated delivery timestamp is not earlier than the approval timestamp.

Orders with missing required timestamps or invalid timestamp relationships are excluded.

### 4.4 Target Variable Construction

The target variable is generated by comparing actual delivery dates with estimated delivery dates.

```python
target = 1 if actual_delivery > estimated_delivery else 0
```

| Target | Meaning |
|---:|---|
| 0 | On-time |
| 1 | Late |

The target variable is used only as the classification label and is not included among the input features.

### 4.5 Prediction Scenario

The intended prediction scenario is **after order approval and before shipment**.

To maintain a realistic prediction scenario:

- Payment features are excluded because their availability at the intended prediction time could not be reliably established.
- Post-outcome information is excluded.
- Features are constructed using information intended to be available before shipment.

This approach is intended to reduce target leakage and make the prediction scenario more consistent with a potential operational use case.

---

## ⚙️ 5. Data Preprocessing and Feature Engineering

The preprocessing pipeline combines information from orders, order items, products, sellers, and customers.

The original transaction-level information is transformed into an order-level modeling dataset.

### 5.1 Feature Engineering

The final modeling dataset contains **15 input features**, consisting of 13 numerical features and 2 categorical features.

| No. | Feature | Data Type |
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

### 5.2 Aggregation

Order item information is aggregated into order-level features, including:

- Total number of items.
- Total product price.
- Total freight cost.
- Number of unique products.
- Number of unique sellers.
- Average product weight.
- Average product volume.
- Number of unique seller states.

### 5.3 Missing Value Handling

Product weight and volume information may contain missing values.

The preprocessing pipeline handles missing product attributes consistently between model training and application inference.

Zero product weight values are treated as missing values to maintain consistency between training and prediction preprocessing.

### 5.4 Dataset Splitting

The modeling dataset is divided into training, validation, and testing subsets using stratified splitting.

The splitting configuration is:

- Training: 70%
- Validation: 15%
- Testing: 15%
- Random State: 42

| Dataset Split | Records | Percentage |
|---|---:|---:|
| Training | 67,515 | 70% |
| Validation | 14,468 | 15% |
| Testing | 14,467 | 15% |
| **Total** | **96,450** | **100%** |

Stratification is applied to preserve the target class distribution across the three subsets.

---

## 🧠 6. Model Architecture

This project implements two deep learning architectures designed for tabular classification.

### 6.1 Multilayer Perceptron (MLP)

MLP is a feedforward neural network consisting of multiple fully connected layers.

It learns nonlinear relationships between input features through successive transformations.

#### MLP Architecture

```text
Input Features (15)
        |
        v
Linear Layer (128)
        |
        v
ReLU Activation
        |
        v
Dropout (0.3)
        |
        v
Linear Layer (64)
        |
        v
ReLU Activation
        |
        v
Dropout (0.3)
        |
        v
Output Layer (1)
        |
        v
Binary Classification
```

#### MLP Configuration

| Parameter | Value |
|---|---:|
| Hidden Layer 1 | 128 neurons |
| Hidden Layer 2 | 64 neurons |
| Activation | ReLU |
| Dropout | 0.3 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Weighted Binary Cross-Entropy |

MLP uses numerical preprocessing and categorical encoding before training.

### 6.2 TabNet

TabNet is a deep learning architecture specifically designed for tabular data.

It uses sequential attention mechanisms to select relevant features during the learning process.

Unlike conventional fully connected networks, TabNet applies feature selection mechanisms across its decision steps.

#### TabNet Configuration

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
| Categorical Embedding Dimension | 1 |

Categorical features are handled through TabNet categorical embeddings.

### 6.3 Architecture Comparison

| Aspect | MLP | TabNet |
|---|---|---|
| Architecture | Fully connected neural network | Attention-based tabular network |
| Feature Processing | Dense numerical representation | Sequential feature selection |
| Main Approach | Nonlinear feature learning | Attention-based feature selection |
| Implementation | PyTorch | PyTorch-TabNet |

---

## 🔬 7. Model Training

Both models are trained using the training and validation datasets to support a consistent performance comparison.

### 7.1 Training Configuration

| Parameter | MLP | TabNet |
|---|---:|---:|
| Maximum Epochs | 50 | 50 |
| Batch Size | 256 | 256 |
| Learning Rate | 0.001 | 0.001 |
| Optimizer | Adam | Adam |
| Early Stopping Patience | 10 | 10 |
| Random State | 42 | 42 |
| Best Epoch | 26 | 35 |

### 7.2 Class Imbalance Handling

The target distribution is imbalanced, with only 8.11% of observations belonging to the late delivery class.

The MLP model uses weighted binary cross-entropy through the `pos_weight` parameter to give additional importance to the minority class.

TabNet uses its configured training weights without explicit class weighting.

### 7.3 Threshold Optimization

The classification threshold is optimized using validation data.

Instead of relying exclusively on the default threshold of 0.50, the project evaluates 91 candidate thresholds between 0.05 and 0.95.

The selected threshold maximizes validation F1-score, with precision and proximity to 0.50 used as tie-breakers.

| Model | Selected Threshold |
|---|---:|
| MLP | 0.68 |
| TabNet | 0.62 |

The test dataset is reserved for final model evaluation and is not used for threshold optimization.

---

## 📈 8. Model Performance Comparison

The following results represent the final evaluation on the independent test dataset after threshold optimization.

### 8.1 Evaluation Metrics

| Metric | MLP | TabNet |
|---|---:|---:|
| Accuracy | **0.8658** | 0.8185 |
| Precision | **0.2475** | 0.2104 |
| Recall | 0.3214 | **0.4501** |
| F1-Score | 0.2797 | **0.2868** |
| ROC-AUC | **0.7358** | 0.7069 |
| Average Precision | **0.2260** | 0.1977 |

### 8.2 ROC Curve Comparison

The ROC curve illustrates the relationship between the true positive rate and false positive rate across different classification thresholds.

![ROC Curve Comparison](results/figures/roc_curve_comparison.png)

### 8.3 Precision-Recall Curve

The Precision-Recall curve provides additional insight into model performance when predicting the minority class.

![Precision Recall Curve](results/figures/precision_recall_curve.png)

### 8.4 Confusion Matrices

**Multilayer Perceptron (MLP)**

![MLP Confusion Matrix](results/figures/mlp_confusion_matrix.png)

**TabNet**

![TabNet Confusion Matrix](results/figures/tabnet_confusion_matrix.png)

### 8.5 Performance Summary

| Evaluation Focus | Better Model |
|---|---|
| Accuracy | MLP |
| Precision | MLP |
| Recall | TabNet |
| F1-Score | TabNet |
| ROC-AUC | MLP |
| Average Precision | MLP |

**Main Observation**

MLP achieves better accuracy, precision, ROC-AUC, and Average Precision.

TabNet achieves better recall and F1-score.

TabNet is selected as the primary model because the project prioritizes identifying potentially late orders while considering the balance between precision and recall through F1-score.

MLP remains available as an alternative model because it performs better on several other evaluation metrics.

---

## 🔍 9. Detailed Performance Analysis

### 9.1 Confusion Matrix Analysis

The confusion matrices provide further insight into the classification behavior of both models.

| Prediction Result | MLP | TabNet |
|---|---:|---:|
| True Negative (TN) | 12,148 | 11,313 |
| False Positive (FP) | 1,146 | 1,981 |
| False Negative (FN) | 796 | 645 |
| True Positive (TP) | 377 | 528 |

### 9.2 MLP Performance

The MLP model demonstrates the following characteristics:

- Produces fewer false positive predictions.
- Achieves higher precision.
- Has higher overall accuracy.
- Misses more actual late orders compared with TabNet.

These results indicate that MLP is more conservative in identifying late deliveries at its selected threshold.

### 9.3 TabNet Performance

The TabNet model demonstrates the following characteristics:

- Detects more actual late orders.
- Produces higher recall.
- Achieves a slightly higher F1-score.
- Produces more false positive predictions.

These results indicate that TabNet is more sensitive to potentially delayed orders.

### 9.4 Key Findings

Compared with MLP, TabNet:

- Identifies 151 additional late orders.
- Reduces false negatives by 151.
- Produces 835 additional false positives.

This means TabNet identifies more actual late orders but also incorrectly flags more on-time orders as late.

### 9.5 Model Selection

TabNet is selected as the primary model based on its higher F1-score and recall.

However, the results do not indicate that TabNet is superior across every evaluation metric.

The relatively low precision of both models indicates that further improvements are needed before the system could be used in a production decision-making environment.

---

## 💻 10. Web Application Features

OrderInsight AI integrates the trained models into an interactive web application using Streamlit.

The application provides several functional areas.

### 10.1 Dashboard

The Dashboard provides an overview of the modeling dataset and model evaluation results.

Main features:

- Total valid orders.
- On-time order statistics.
- Late order statistics.
- Delivery status distribution.
- Late delivery percentage.
- Model performance summary.

### 10.2 Delivery Prediction

The Delivery Prediction page allows users to enter order information and obtain delivery delay predictions.

Main features:

- Purchase date and time input.
- Order approval date and time input.
- Customer state selection.
- Product selection.
- Seller selection.
- Product price and freight input.
- Multiple order item support.
- Automatic product attribute retrieval.
- MLP prediction.
- TabNet prediction.
- Side-by-side model comparison.

### 10.3 Model Comparison

The Model Comparison page provides detailed evaluation results for both models.

Main features:

- Accuracy comparison.
- Precision comparison.
- Recall comparison.
- F1-score comparison.
- ROC-AUC comparison.
- Average Precision comparison.
- Classification threshold information.
- Confusion matrices.
- ROC curve.
- Precision-Recall curve.
- Model performance interpretation.

### 10.4 About Project

The About Project section provides information about the project background, dataset, methodology, and modeling approach.

---

## 🛠️ 11. Installation and Setup

### 11.1 Prerequisites

Before running the application locally, make sure the following tools are available:

- Python 3.13.
- Git.
- pip.
- Windows, Linux, or macOS.

For GPU-based local development, an NVIDIA GPU and a compatible CUDA environment are required.

### 11.2 Clone Repository

```bash
git clone https://github.com/adindarahmalia/UAP-OrderInsightAI.git

cd UAP-OrderInsightAI
```

### 11.3 Create Virtual Environment

For Windows PowerShell:

```powershell
python -m venv .venv

.venv\Scripts\Activate.ps1
```

### 11.4 Install Dependencies

For local NVIDIA GPU development with the configured CUDA environment:

```powershell
pip install -r requirements-local.txt
```

For CPU-only environments:

```bash
pip install -r requirements.txt
```

### 11.5 Run the Application

```powershell
streamlit run app/main.py
```

The application will be available at:

```text
http://localhost:8501
```

The repository includes the trained models, preprocessing objects, and reference dataset required by the application.

---

## 📖 12. Usage Guide

Follow these steps to use OrderInsight AI:

1. Install the required dependencies.
2. Run the Streamlit application.
3. Open the Dashboard to explore dataset statistics.
4. Navigate to the Delivery Prediction page.
5. Enter purchase and approval information.
6. Select the customer state.
7. Add one or more products and their corresponding sellers.
8. Enter product prices and freight costs.
9. Select MLP, TabNet, or both models.
10. Run the prediction.
11. Review the predicted delivery status and probabilities.
12. Navigate to Model Comparison to examine the evaluation results.

**Note:** Model predictions represent estimated outcomes based on learned historical patterns. They are not guarantees of actual delivery performance.

---

## 📁 13. Project Structure

```text
OrderInsightAI/
│
├── app/
│   ├── main.py
│   ├── static/
│   │   └── style.css
│   ├── utils/
│   │   ├── order_features.py
│   │   ├── prediction.py
│   │   └── reference_data.py
│   └── views/
│       ├── delivery_prediction.py
│       └── model_comparison.py
│
├── data/
│   └── raw/
│       └── olist.zip
│
├── models/
│   ├── mlp/
│   │   ├── best_model.pth
│   │   ├── preprocessor.joblib
│   │   └── training_config.json
│   └── tabnet/
│       ├── best_model.zip
│       ├── preprocessor.joblib
│       └── training_config.json
│
├── results/
│   ├── figures/
│   ├── metrics/
│   └── reports/
│
├── src/
│   ├── evaluation/
│   ├── models/
│   └── preprocessing/
│
├── tests/
│
├── .gitignore
├── README.md
├── requirements.txt
├── requirements-local.txt
├── test_mlp_gpu.py
└── test_tabnet_gpu.py
```

---

## 💡 14. Technologies Used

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
| Streamlit | Interactive web application |
| Joblib | Preprocessor serialization |
| Git | Version control |
| GitHub | Source code repository |
| Streamlit Community Cloud | Application deployment |

---

## 🚧 15. Limitations and Future Improvements

### 15.1 Current Limitations

Several limitations should be considered when interpreting the results:

- The modeling cohort contains delivered orders, so the model learns lateness among completed deliveries rather than directly validating outcomes for active orders.
- Both models have relatively low precision.
- TabNet produces more false positives than MLP.
- The model uses historical data and may not fully represent future operational conditions.
- Predictions should be interpreted as model estimates, not guaranteed delivery outcomes.
- Model performance may change when applied to datasets from different periods or operational environments.

### 15.2 Future Improvements

Potential future development includes:

1. Exploring additional tabular deep learning architectures.
2. Improving minority-class prediction performance.
3. Investigating probability calibration.
4. Evaluating additional feature engineering strategies.
5. Improving model interpretability.
6. Validating model performance on newer and independent datasets.
7. Monitoring model performance after deployment.
8. Exploring additional approaches to reduce false positive predictions.

---

## 📚 16. References

1. Olist. *Brazilian E-Commerce Public Dataset by Olist*. Kaggle.  
   https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

2. Arik, S. Ö., & Pfister, T. (2021). *TabNet: Attentive Interpretable Tabular Learning*. Proceedings of the AAAI Conference on Artificial Intelligence.

3. PyTorch Documentation.  
   https://pytorch.org/docs/

4. Streamlit Documentation.  
   https://docs.streamlit.io/

5. Scikit-learn Documentation.  
   https://scikit-learn.org/stable/

---

## 👩‍💻 17. Author

**Adinda Rahmalia Jelita**

Informatics Engineering Student  
Universitas Muhammadiyah Malang

GitHub: [@adindarahmalia](https://github.com/adindarahmalia)

---

<p align="center">
  <strong>📦 OrderInsight AI</strong>
  <br>
  Intelligent E-Commerce Delivery Delay Prediction System
  <br><br>
  Developed as a Final Practical Examination (UAP) project for the Machine Learning course.
  <br><br>
  <a href="https://uap-orderinsightai-bjtfgydnfzhslxoxqzfdm2.streamlit.app/">Live Demo</a>
  &nbsp;•&nbsp;
  <a href="https://github.com/adindarahmalia/UAP-OrderInsightAI">GitHub Repository</a>
</p>

