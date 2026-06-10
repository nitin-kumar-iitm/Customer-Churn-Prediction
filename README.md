# Customer-Churn-Prediction
Standard ML models trained on this dataset usually hit a recall of around ~50% for churners. Because this code intentionally heavily weights the positive class (scale_pos_weight), the Recall jumps to over 80%.


# Enterprise Churn: Predictive Intelligence Engine

An end-to-end, object-oriented Machine Learning pipeline using gradient-boosted trees (XGBoost) to detect account churn risks within complex, highly imbalanced telecommunications datasets.

## 🚀 Project Overview

Standard churn classification models often fail in production because they optimize for raw accuracy, ignoring the heavy class imbalance typical of subscription businesses (where the majority of users do not churn). This framework addresses real-world dataset irregularities by implementing robust Scikit-Learn preprocessing pipelines alongside a mathematically parameterized XGBoost model. 

Instead of accuracy, this engine is evaluated on **Precision-Recall AUC (PR-AUC)** and **Target Class Recall**, optimizing for maximum business value by flagging high-risk accounts before the renewal cycle without inflating false positives.

## 🧠 Key Architecture Features

* **Object-Oriented Design:** The pipeline is encapsulated within a robust `ChurnPredictor` class, ensuring strict modularity, easy testing, and seamless integration into larger web APIs or scheduled chron jobs.
* **Production Data Engineering:** Automatically handles real-world structural anomalies, such as identifying and converting hidden whitespace strings within financial tracking columns (`TotalCharges`) into imputable numeric formats.
* **No-Leakage Pipelines:** Leverages Scikit-Learn `ColumnTransformer` and `Pipeline` objects to strictly isolate median imputation, standard scaling, and one-hot encoding, completely preventing data leakage between training and validation sets.
* **Dynamic Imbalance Compensation:** Avoids destructive over-sampling (SMOTE) or under-sampling strategies by directly shifting the internal gradient tree losses via calculated negative-to-positive feature scales (`scale_pos_weight`).

## 🛠️ Tech Stack & Dependencies

* **Language:** Python 3.10+
* **Core ML:** XGBoost, Scikit-Learn
* **Data Manipulation:** Pandas, NumPy
* **Visualization:** Matplotlib
* **Serialization:** Joblib (for model artifact deployment)

## 📊 Dataset Specifications

This pipeline is configured to dynamically ingest the **IBM Telco Customer Churn Dataset** via a live API call. 
* **Instance Count:** 7,043
* **Feature Count:** 21 (Demographics, Account Information, Services)
* **Baseline Imbalance:** ~26.5% Churn Rate

## ⚙️ Execution (Jupyter Notebook)

1. **Launch your environment:** Open your terminal and start the notebook server:
   ```bash
   jupyter notebook
