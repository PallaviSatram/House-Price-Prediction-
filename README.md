
# 🏠 House Price Prediction using XGBoost

## 📌 Project Overview

This project focuses on predicting median house values using machine learning techniques. It uses the **California Housing Dataset** and an XGBoost Regression model to understand the relationship between housing characteristics and median house prices.

The project covers data exploration, preprocessing, model development, and performance evaluation using Python-based data science libraries.

## 🎯 Objectives

- Explore and understand housing data through exploratory data analysis.
- Identify features that influence median house values.
- Prepare the dataset for machine learning.
- Develop an XGBoost Regression model for house price prediction.
- Evaluate model performance using regression metrics.

## 📂 Dataset

The project uses the **California Housing Dataset**, obtained through Scikit-learn.

- **Total records:** 20,640
- **Input features:** 8
- **Target variable:** Median house value

### Features

| Feature | Description |
|---|---|
| MedInc | Median income in the block group |
| HouseAge | Median house age |
| AveRooms | Average number of rooms |
| AveBedrms | Average number of bedrooms |
| Population | Block group population |
| AveOccup | Average household occupancy |
| Latitude | Geographic latitude |
| Longitude | Geographic longitude |

**Target:** `MedHouseVal` – Median house value.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Data Manipulation:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, XGBoost
- **Development Environment:** Jupyter Notebook / Google Colab

## ⚙️ Project Workflow

1. **Data Collection:** Load the California Housing Dataset using Scikit-learn.
2. **Exploratory Data Analysis:** Examine dataset structure, feature distributions, and statistical information.
3. **Data Preprocessing:** Prepare input features and target values for model training.
4. **Train-Test Split:** Divide the dataset into 80% training data and 20% testing data.
5. **Model Development:** Train an XGBoost Regressor to predict median house values.
6. **Model Evaluation:** Evaluate the regression model using R² Score and Mean Absolute Error (MAE).

## 📊 Model Evaluation

The model is evaluated using the following metrics:

- **R² Score:** Measures how well the model explains the variation in house prices.
- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted values.

The notebook reports the following training-set results:

- **R² Score:** 0.9436
- **MAE:** 0.1934

*Note: These are training-set metrics, not test-set performance.*

## 🚀 How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/PallaviSatram/House-Price-Prediction-.git
```

### 2. Navigate to the Project Directory

```bash
cd House-Price-Prediction-
```

### 3. Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost jupyter
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 5. Open the Notebook

Open `MLproject1House price prediction .ipynb` and execute the cells sequentially.

## 📁 Project Structure

```text
House-Price-Prediction-/
│
├── MLproject1House price prediction .ipynb
└── README.md
```

## 💡 Key Learnings

- Gained practical experience in exploratory data analysis.
- Learned to work with real-world housing datasets.
- Understood data preprocessing for regression models.
- Implemented XGBoost for a supervised machine learning task.
- Evaluated regression performance using R² Score and MAE.

## 👩‍💻 Author

**Pallavi Satram**

GitHub: [PallaviSatram](https://github.com/PallaviSatram)

---

⭐ If you find this project interesting, consider giving the repository a star!
