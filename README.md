# 🏠 Linear Regression on California Housing Data

This project focuses on implementing Simple and Multiple Linear Regression
using the California Housing dataset, a popular dataset for predicting house prices
based on features like median income and house age.

---

## 🎯 Objective

To understand and apply linear regression techniques to predict house prices:
- Learn how to load and preprocess data.
- Train and test regression models.
- Evaluate model performance using standard metrics.
- Visualize results in a clean and interpretable format.

---

## 📂 Dataset Used

- Name: California Housing Dataset  
- Source: Built-in in `sklearn.datasets`  
- Target Variable: `MedHouseVal` (Median House Value)  
- Features Used:
  - `MedInc`: Median income in block group
  - `HouseAge`: Median house age in block group

✅ Dataset is loaded using `fetch_california_housing(as_frame=True)`
— no CSV or external download needed.

---

## ⚙️ Project Features

### 🔹 Simple Linear Regression
- One independent variable: `MedInc`
- Goal: Predict house value based on income

### 🔸 Multiple Linear Regression
- Two independent variables: `MedInc`, `HouseAge`
- Goal: Predict house value using both features

---

## 🧪 Evaluation Metrics
Models are evaluated using:
- MAE – Mean Absolute Error
- MSE – Mean Squared Error
- R² Score – Coefficient of Determination

These help in understanding the accuracy and performance of each model.

---

## 📊 Visualization
- A clean scatter plot shows actual vs predicted values.
- The red line represents the simple regression line (best fit).

---

## 📦 Libraries Used

- `pandas` – For data manipulation
- `matplotlib` – For plotting
- `scikit-learn` – For model training and evaluation

---

## 🚀 How to Run

1. Install required libraries:
   ```bash
   pip install pandas matplotlib scikit-learn
