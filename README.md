# 🍫 Chocolate Sales Prediction

![Python](https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge\&logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge\&logo=pandas)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?style=for-the-badge\&logo=scikitlearn)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-green?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-success?style=for-the-badge)

An end-to-end **Data Science** and **Machine Learning** project for predicting chocolate sales revenue using historical business data.

This repository demonstrates a complete machine learning workflow including data preprocessing, feature engineering, model comparison, hyperparameter tuning, model serialization, and deployment-ready inference pipeline.

---

# 📌 Project Objective

The objective of this project is to accurately predict the **Amount (Sales Revenue)** of chocolate orders based on historical business information.

The project combines practical **Data Science** techniques with **Machine Learning** algorithms to build a reusable prediction system.

---

# 📂 Project Structure

```text
Chocolate-Sales-Prediction/

│
├── assets/
│   ├── feature_importance.png
│   ├── xgboost_results.png
│   └── project_structure.png
│
├── data/
│
├── models/
│   └── xgb_model.pkl
│
├── notebooks/
│
├── src/
│   ├── config.py
│   ├── preprocess.py
│   ├── train.py
│   └── predict.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 📊 Dataset Features

The prediction model uses business-related features such as:

* Product
* Country
* Channel
* Salesperson
* Marketing Spend
* Price per Box
* Discount Percentage
* Boxes Shipped
* Order Date

Additional engineered features:

* Year
* Month
* Quarter
* Day of Week

---

# ⚙️ Machine Learning Workflow

* Data Cleaning
* Missing Value Handling
* Feature Engineering
* Date Feature Extraction
* One-Hot Encoding
* Train/Test Split
* Model Training
* Model Evaluation
* Hyperparameter Tuning
* Model Serialization
* Inference Pipeline

---

# 🤖 Models Compared

| Model                   |   R² Score |
| ----------------------- | ---------: |
| Linear Regression       |     0.5508 |
| Polynomial Regression   |     0.6389 |
| Random Forest Regressor |     0.6267 |
| XGBoost Regressor       | **0.6524** |

The final selected model is **XGBoost**, which achieved the highest predictive performance.

---

# 📈 Final XGBoost Performance

| Metric   |      Value |
| -------- | ---------: |
| MAE      |     104.04 |
| MSE      |   47674.74 |
| RMSE     |     218.35 |
| R² Score | **0.6524** |

---

# 📷 Model Performance

### XGBoost Result

![XGBoost Results](assets/xgboost_results.png)

---

### Feature Importance

![Feature Importance](assets/feature_importance.png)

---

### Project Structure

![Project Structure](assets/project_structure.png)

---

# 🧠 Feature Engineering

The project includes several feature engineering techniques:

* Missing value imputation
* Date decomposition
* One-Hot Encoding
* Feature selection experiments
* Lasso Regression
* Ridge Regression
* Polynomial Features

---

# 🔍 Hyperparameter Tuning

The final XGBoost model was optimized using **GridSearchCV**.

Best Parameters:

```python
{
    "learning_rate": 0.1,
    "max_depth": 5,
    "n_estimators": 200
}
```

Cross Validation Score:

```text
0.6639
```

---

# 🚀 Inference Pipeline

The trained model can predict on completely new datasets without retraining.

Run prediction using:

```bash
python predict.py data/new_orders.csv
```

The pipeline automatically:

* Loads the trained model
* Applies preprocessing
* Performs prediction
* Saves predictions into:

```text
predictions.csv
```

---

# 💻 Installation

Clone the repository

```bash
git clone https://github.com/your-username/Chocolate-Sales-Prediction.git
```

Move into the project

```bash
cd Chocolate-Sales-Prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

Train the model

```bash
python train.py
```

Predict new data

```bash
python predict.py data/new_orders.csv
```

---

# 🛠 Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* XGBoost
* Joblib
* Matplotlib

---

# 📚 Skills Demonstrated

## Data Science

* Data Cleaning
* Data Preprocessing
* Feature Engineering
* Exploratory Data Analysis
* Data Transformation

## Machine Learning

* Regression Models
* Feature Selection
* Hyperparameter Optimization
* Cross Validation
* Model Evaluation
* Model Persistence
* Inference Pipeline

---

# 🎯 Future Improvements

* Deep Learning Models
* SHAP Explainability
* FastAPI Deployment
* Docker Containerization
* CI/CD Pipeline
* Cloud Deployment

---

# 👨‍💻 Author

**Sina**

This repository represents my first complete Machine Learning project built from scratch as part of my journey into Data Science and Artificial Intelligence.

The project follows a production-oriented folder structure and demonstrates an end-to-end machine learning workflow rather than a notebook-only implementation.

More advanced projects involving Deep Learning, NLP, Computer Vision, and MLOps will be added in future repositories.

---

⭐ If you found this project useful, consider giving it a star.
