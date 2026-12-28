# 📦 OrderInsight AI

### Intelligent E-Commerce Delivery Delay Prediction System

\<p align="center">
&#x20; An AI-powered web application for predicting e-commerce delivery delays using \<b>Multilayer Perceptron (MLP)\</b> and \<b>TabNet\</b> deep learning models.
\</p>

\<p align="center">
&#x20; \<a href="[https://uap-orderinsightai-bjtfgydnfzhslxoxqzfdm2.streamlit.app/](https://uap-orderinsightai-bjtfgydnfzhslxoxqzfdm2.streamlit.app/)">
&#x20;   \<img src="[https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge\&logo=streamlit\&logoColor=white)" alt="Live Demo">
&#x20; \</a>
&#x20; \<a href="[https://github.com/adindarahmalia/UAP-OrderInsightAI](https://github.com/adindarahmalia/UAP-OrderInsightAI)">
&#x20;   \<img src="[https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge\&logo=github\&logoColor=white)" alt="GitHub">
&#x20; \</a>
&#x20; \<img src="[https://img.shields.io/badge/Python-3.13+-3776AB?style=for-the-badge&logo=python&logoColor=white](https://img.shields.io/badge/Python-3.13+-3776AB?style=for-the-badge\&logo=python\&logoColor=white)" alt="Python">
&#x20; \<img src="[https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge\&logo=pytorch\&logoColor=white)" alt="PyTorch">
&#x20; \<img src="[https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge\&logo=streamlit\&logoColor=white)" alt="Streamlit">
\</p>

---

## 📑 Table of Contents

- [Project Overview](#-1-project-overview)
- [Problem Statement](#-2-problem-statement)
- [Project Objectives](#-3-project-objectives)
- [Dataset Description](#-4-dataset-description)
- [Data Preprocessing and Feature Engineering](#-5-data-preprocessing-and-feature-engineering)
- [Model Architecture](#-6-model-architecture)
- [Model Training](#-7-model-training)
- [Model Performance Comparison](#-8-model-performance-comparison)
- [Detailed Performance Analysis](#-9-detailed-performance-analysis)
- [Web Application Features](#-10-web-application-features)
- [Installation and Setup](#-11-installation-and-setup)
- [Usage Guide](#-12-usage-guide)
- [Project Structure](#-13-project-structure)
- [Technologies Used](#-14-technologies-used)
- [Limitations and Future Improvements](#-15-limitations-and-future-improvements)
- [References](#-16-references)
- [Author](#-17-author)

---

## 🚀 1. Project Overview

**OrderInsight AI** is a machine learning application developed to predict whether an e-commerce order is likely to arrive later than its estimated delivery date.

The project implements and compares two deep learning architectures for tabular classification:

- **Multilayer Perceptron (MLP)**
- **TabNet**

Both models are trained and evaluated using the **Olist Brazilian E-Commerce Public Dataset**, which contains historical information about Brazilian e-commerce transactions.

The application integrates trained models into an interactive web interface built with Streamlit. Users can explore dataset statistics, compare model performance, and perform delivery delay predictions using historical product, seller, customer, and order information.

### Project Information

| Attribute              | Description                      |
| ---------------------- | -------------------------------- |
| Project Name           | OrderInsight AI                  |
| Project Category       | Machine Learning / Deep Learning |
| Data Type              | Tabular                          |
| Dataset                | Olist Brazilian E-Commerce       |
| Classification Type    | Binary Classification            |
| Deep Learning Models   | MLP and TabNet                   |
| Framework              | PyTorch                          |
| Web Framework          | Streamlit                        |
| Main Evaluation Metric | F1-Score                         |
| Deployment             | Streamlit Community Cloud        |

### Live Application

**Try OrderInsight AI:**

[Open OrderInsight AI Live Demo](https://uap-orderinsightai-bjtfgydnfzhslxoxqzfdm2.streamlit.app/)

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

The project formulates this problem as a **binary classification task**.

| Class   | Label | Description                                                      |
| ------- | ----: | ---------------------------------------------------------------- |
| On-time |     0 | Actual delivery occurs on or before the estimated delivery date. |
| Late    |     1 | Actual delivery occurs after the estimated delivery date.        |

The objective is to compare the ability of MLP and TabNet to identify potentially delayed orders from tabular e-commerce data.

---

## 🎯 3. Project Objectives

The main objectives of this project are:

1. Develop an AI-based system for e-commerce delivery delay prediction.
2. Implement MLP and TabNet deep learning architectures.
3. Process and transform historical e-commerce transaction data into an order-level modeling dataset.
4. Apply feature engineering and preprocessing techniques for tabular data.
5. Address the class imbalance problem during model development.
6. Evaluate both models using multiple classification metrics.
7. Analyze the strengths and weaknesses of each model.
8. Build an interactive web application for prediction and model comparison.
9. Deploy the application so it can be accessed through a public URL.

---

## 📊 4. Dataset Description

### 4.1 Dataset Source

**Olist Brazilian E-Commerce Public Dataset**

Source: [Kaggle - Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

The dataset provides information about Brazilian e-commerce transactions, including customers, sellers, orders, products, payments, reviews, and geographic information.

The original dataset consists of nine CSV files.

| Dataset              | Description                          |
| -------------------- | ------------------------------------ |
| Customers            | Customer information and location    |
| Geolocation          | Geographic information               |
| Order Items          | Products purchased within each order |
| Payments             | Payment information                  |
| Reviews              | Customer reviews                     |
| Orders               | Order status and timestamps          |
| Products             | Product attributes                   |
| Sellers              | Seller information and location      |
| Category Translation | Product category translations        |

### 4.2 Modeling Dataset

After applying data validation and target construction rules, the final modeling cohort contains **96,450 valid delivered orders**.

| Dataset Statistics | Records |
| ------------------ | ------: |
| Total Valid Orders |  96,450 |
| On-time Orders     |  88,627 |
| Late Orders        |   7,823 |
| On-time Rate       |  91.89% |
| Late Rate          |   8.11% |

The dataset has an imbalanced target distribution because late deliveries represent a smaller proportion of the total observations.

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
| -----: | ------- |
|      0 | On-time |
|      1 | Late    |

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

The preprocessing pipeline combines information from multiple Olist datasets and transforms transaction-level information into order-level features.

### 5.1 Feature Engineering

The final modeling dataset contains 15 input features, consisting of 13 numerical features and 2 categorical features.

| No. | Feature                 | Data Type   |
| --: | ----------------------- | ----------- |
|   1 | purchase_hour           | Numerical   |
|   2 | purchase_dayofweek      | Numerical   |
|   3 | purchase_month          | Numerical   |
|   4 | purchase_day            | Numerical   |
|   5 | approval_duration_hours | Numerical   |
|   6 | item_count              | Numerical   |
|   7 | total_price             | Numerical   |
|   8 | total_freight           | Numerical   |
|   9 | unique_product_count    | Numerical   |
|  10 | unique_seller_count     | Numerical   |
|  11 | avg_product_weight_g    | Numerical   |
|  12 | avg_product_volume_cm3  | Numerical   |
|  13 | seller_state_count      | Numerical   |
|  14 | customer_state          | Categorical |
|  15 | seller_state            | Categorical |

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

The splitting process uses:

- Training: 70%
- Validation: 15%
- Testing: 15%
- Random State: 42

| Dataset Split |    Records | Percentage |
| ------------- | ---------: | ---------: |
| Training      |     67,515 |        70% |
| Validation    |     14,468 |        15% |
| Testing       |     14,467 |        15% |
| **Total**     | **96,450** |   **100%** |

Stratification is applied to preserve the target class distribution across the three subsets.

---

## 🧠 6. Model Architecture

This project implements two deep learning architectures designed for tabular classification.

Both models are developed using PyTorch-based tools.

### 6.1 Multilayer Perceptron (MLP)

MLP is a feedforward neural network that processes input features through multiple fully connected layers.

The implemented architecture consists of:

```text
Input Features
      |
Linear Layer (128)
      |
ReLU Activation
      |
Dropout (0.3)
      |
Linear Layer (64)
      |
ReLU Activation
      |
Dropout (0.3)
      |
Output Layer (1)
      |
Binary Classification
```

**MLP Configuration**

| Parameter      |                         Value |
| -------------- | ----------------------------: |
| Hidden Layer 1 |                   128 neurons |
| Hidden Layer 2 |                    64 neurons |
| Activation     |                          ReLU |
| Dropout        |                           0.3 |
| Optimizer      |                          Adam |
| Learning Rate  |                         0.001 |
| Loss Function  | Weighted Binary Cross-Entropy |

Numerical and categorical features are processed using the corresponding preprocessing pipeline before being passed to the model.

### 6.2 TabNet

TabNet is a deep learning architecture specifically designed for tabular data.

It uses sequential attention mechanisms to select relevant features during the learning process.

**TabNet Configuration**

| Parameter             |     Value |
| --------------------- | --------: |
| n_d                   |        16 |
| n_a                   |        16 |
| n_steps               |         3 |
| gamma                 |       1.3 |
| lambda_sparse         |    0.0001 |
| Learning Rate         |     0.001 |
| Optimizer             |      Adam |
| Mask Type             | Sparsemax |
| Batch Size            |       256 |
| Virtual Batch Size    |       128 |
| Categorical Embedding |         1 |

Categorical features are handled through TabNet categorical embeddings.

### 6.3 Model Comparison

The two architectures provide different approaches to learning patterns from tabular data.

| Aspect             | MLP                                | TabNet                            |
| ------------------ | ---------------------------------- | --------------------------------- |
| Architecture       | Fully connected neural network     | Attention-based tabular network   |
| Feature Processing | Dense numerical representation     | Sequential feature selection      |
| Main Strength      | General nonlinear feature learning | Attention-based feature selection |
| Implementation     | PyTorch                            | PyTorch-TabNet                    |

---

## 🔬 7. Model Training

Both models are trained using the same training and validation datasets to support a consistent performance comparison.

### 7.1 Training Configuration

| Parameter               |   MLP | TabNet |
| ----------------------- | ----: | -----: |
| Maximum Epochs          |    50 |     50 |
| Batch Size              |   256 |    256 |
| Learning Rate           | 0.001 |  0.001 |
| Optimizer               |  Adam |   Adam |
| Early Stopping Patience |    10 |     10 |
| Random State            |    42 |     42 |
| Best Epoch              |    26 |     35 |

### 7.2 Class Imbalance Handling

The target distribution is imbalanced, with only 8.11% of observations belonging to the late delivery class.

The MLP model uses weighted binary cross-entropy through the `pos_weight` parameter to give additional importance to the minority class.

TabNet uses its configured training weights without explicit class weighting.

### 7.3 Threshold Optimization

The classification threshold is optimized using validation data.

Instead of relying exclusively on the default threshold of 0.50, the project searches multiple candidate thresholds and selects the threshold that maximizes validation F1-score.

Precision and proximity to 0.50 are used as tie-breakers.

| Model  | Selected Threshold |
| ------ | -----------------: |
| MLP    |               0.68 |
| TabNet |               0.62 |

The test dataset is reserved for final model evaluation and is not used for threshold optimization.

---

## 📈 8. Model Performance Comparison

The following results represent the final evaluation on the independent test dataset using the selected classification thresholds.

### 8.1 Evaluation Metrics

| Metric            |        MLP |     TabNet |
| ----------------- | ---------: | ---------: |
| Accuracy          |     0.8658 |     0.8185 |
| Precision         |     0.2475 |     0.2104 |
| Recall            |     0.3214 |     0.4501 |
| F1-Score          |     0.2797 | **0.2868** |
| ROC-AUC           | **0.7358** |     0.7069 |
| Average Precision | **0.2260** |     0.1977 |

### 8.2 Performance Visualization

#### ROC Curve Comparison



#### Precision-Recall Curve



### 8.3 Confusion Matrices

**Multilayer Perceptron (MLP)**



**TabNet**



### 8.4 Performance Summary

| Evaluation Focus  | Better Model |
| ----------------- | ------------ |
| Accuracy          | MLP          |
| Precision         | MLP          |
| Recall            | TabNet       |
| F1-Score          | TabNet       |
| ROC-AUC           | MLP          |
| Average Precision | MLP          |

**Main Observation**

MLP achieves better accuracy, precision, ROC-AUC, and Average Precision.

TabNet achieves better recall and F1-score.

TabNet is selected as the primary model because the project prioritizes identifying potentially late orders while considering the balance between precision and recall through F1-score.

MLP remains available as an alternative model because it performs better on several other evaluation metrics.

---

## 🔍 9. Detailed Performance Analysis

### 9.1 Confusion Matrix Analysis

The confusion matrices provide further insight into the classification behavior of both models.

| Prediction Result   |    MLP | TabNet |
| ------------------- | -----: | -----: |
| True Negative (TN)  | 12,148 | 11,313 |
| False Positive (FP) |  1,146 |  1,981 |
| False Negative (FN) |    796 |    645 |
| True Positive (TP)  |    377 |    528 |

### 9.2 Model Behavior

**MLP**

- Produces fewer false positives.
- Achieves higher precision.
- Has higher overall accuracy.
- Misses more actual late orders compared with TabNet.

**TabNet**

- Detects more actual late orders.
- Produces higher recall.
- Achieves a slightly higher F1-score.
- Produces more false positive predictions.

### 9.3 Key Findings

Compared with MLP, TabNet:

- Identifies 151 additional late orders.
- Reduces false negatives by 151.
- Produces 835 additional false positives.

These results indicate that TabNet is more sensitive to potentially delayed orders, but its predictions also require careful interpretation.

### 9.4 Model Selection

TabNet is selected as the primary model based on its higher F1-score and recall.

However, the results do not indicate that TabNet is superior across every evaluation metric.

The relatively low precision of both models indicates that further improvements are needed before the system could be used in a production decision-making environment.

---

## 💻 10. Web Application Features

OrderInsight AI integrates the trained models into an interactive web application using Streamlit.

The application provides three main functional areas.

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

- Python 3.13 or newer.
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

| Technology                | Purpose                      |
| ------------------------- | ---------------------------- |
| Python                    | Main programming language    |
| PyTorch                   | Deep learning framework      |
| PyTorch-TabNet            | TabNet implementation        |
| Pandas                    | Data manipulation            |
| NumPy                     | Numerical computation        |
| Scikit-learn              | Preprocessing and evaluation |
| Matplotlib                | Data visualization           |
| Seaborn                   | Statistical visualization    |
| Streamlit                 | Interactive web application  |
| Joblib                    | Preprocessor serialization   |
| Git                       | Version control              |
| GitHub                    | Source code repository       |
| Streamlit Community Cloud | Application deployment       |

---

## 🚧 15. Limitations and Future Improvements

### 15.1 Current Limitations

Several limitations should be considered when interpreting the results:

- The modeling cohort contains delivered orders, so the model learns lateness among completed deliveries rather than directly validating outcomes for active orders.
- Both models have relatively low precision.
- TabNet produces more false positives than MLP.
- The model uses historical data and may not fully represent future operational conditions.
- The model's predictions should not be interpreted as guaranteed delivery outcomes.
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
   [https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

2. Arik, S. Ö., & Pfister, T. (2021). *TabNet: Attentive Interpretable Tabular Learning*. Proceedings of the AAAI Conference on Artificial Intelligence.

3. PyTorch Documentation.
   [https://pytorch.org/docs/](https://pytorch.org/docs/)

4. Streamlit Documentation.
   [https://docs.streamlit.io/](https://docs.streamlit.io/)

5. Scikit-learn Documentation.
   [https://scikit-learn.org/stable/](https://scikit-learn.org/stable/)

---

## 👩‍💻 17. Author

**Adinda Rahmalia Jelita**

Informatics Engineering Student
Universitas Muhammadiyah Malang

GitHub: [@adindarahmalia](https://github.com/adindarahmalia)

---

\<p align="center">   \<b>OrderInsight AI\</b>   \<br>   Intelligent E-Commerce Delivery Delay Prediction System   \<br>\<br>   Developed as a Final Practical Examination (UAP) project for the Machine Learning course.   \<br>\<br>   \<a href="[https://uap-orderinsightai-bjtfgydnfzhslxoxqzfdm2.streamlit.app/](https://uap-orderinsightai-bjtfgydnfzhslxoxqzfdm2.streamlit.app/)">Live Demo\</a>   \&nbsp;•\&nbsp;   \<a href="[https://github.com/adindarahmalia/UAP-OrderInsightAI](https://github.com/adindarahmalia/UAP-OrderInsightAI)">GitHub Repository\</a> \</p>

