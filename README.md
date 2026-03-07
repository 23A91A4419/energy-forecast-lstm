# Energy Consumption Forecasting using LSTM

## Project Overview

This project implements a **time series forecasting model using Long Short-Term Memory (LSTM) networks** to predict future household energy consumption. The goal is to build a complete deep learning pipeline that processes time series data, extracts temporal features, and forecasts future electricity usage.

The model learns patterns such as **trend, seasonality, and temporal dependencies** in the data to generate accurate future predictions.

---

## Dataset

The dataset used in this project is:

**UCI Individual Household Electric Power Consumption Dataset**

It contains measurements of electric power consumption in one household over several years with a one-minute sampling rate.

Features include:

* Date and time
* Global active power
* Global reactive power
* Voltage
* Global intensity
* Sub metering values

Dataset

The dataset used in this project is from the UCI Machine Learning Repository.

Download it here:
https://archive.ics.uci.edu/ml/datasets/Individual+household+electric+power+consumption

After downloading, place the file in the project root directory.

---

## Project Workflow

### 1. Data Loading and Preprocessing

* Loaded household power consumption dataset
* Converted date and time into a datetime index
* Resampled data to hourly frequency
* Handled missing values
* Scaled data using **MinMaxScaler**

---

### 2. Exploratory Data Analysis (EDA)

EDA was performed to understand patterns in energy consumption.

Visualizations include:

* Time series trend of energy consumption
* Seasonal patterns
* Distribution plots

These visualizations help identify **daily and weekly consumption patterns**.

---

### 3. Feature Engineering

Additional features were created from timestamps to help the model understand temporal patterns:

* Hour of the day
* Day of the week
* Month
* Holiday indicator

Lag features were also created to provide historical context:

* `lag_1` → previous hour consumption
* `lag_24` → previous day consumption
* `lag_168` → previous week consumption

---

### 4. Data Structuring

A **sliding window approach** was used to create sequences for the LSTM model.

* Input window: **72 hours**
* Prediction horizon: **24 hours**

This allows the model to learn temporal dependencies from past observations.

The dataset was split chronologically:

* 70% Training
* 15% Validation
* 15% Testing

This ensures realistic time-series forecasting.

---

### 5. Model Architecture

The forecasting model is built using **TensorFlow/Keras** with the following architecture:

* LSTM layer
* Dropout layer
* Stacked LSTM layer
* Dense output layer (24 units)

Dropout layers are used to prevent overfitting.

The model is trained using the **Adam optimizer** and monitored with **Early Stopping**.

---

### 6. Model Evaluation

Model performance was evaluated using standard forecasting metrics:

* **MAE (Mean Absolute Error)**
* **RMSE (Root Mean Squared Error)**
* **MAPE (Mean Absolute Percentage Error)**

Predictions were inverse transformed to the original scale before computing metrics.

---

### 7. Visualization of Results

The following visualizations were generated:

* Actual vs Predicted energy consumption
* Residual error plots

These plots help evaluate how well the model captures underlying consumption patterns.

---

## Results

The LSTM model successfully learned the temporal structure of the energy consumption data and produced accurate forecasts for the test dataset.

Evaluation metrics indicate that the model effectively captures both short-term and seasonal variations.

---

## Model Saving

The trained model is saved as:

lstm_model.keras

This model can be loaded later to make new predictions without retraining.

---

## Project Structure

```
energy-forecasting/
│
├── energy_forecasting.ipynb
├── energy_forecasting.py
├── lstm_model.keras
├── household_power_consumption.txt
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository:

```
git clone [https://github.com/23A91A4419/energy-forecast-lstm]
```

Move into the project directory:

```
cd energy-forecasting
```

Install dependencies:

```
pip install -r requirements.txt
```

---

## Running the Project

Open the Jupyter Notebook:

```
jupyter notebook energy_forecasting.ipynb
```

Run all cells to reproduce the full pipeline including:

* Data preprocessing
* Feature engineering
* Model training
* Forecasting
* Evaluation

---

## Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* Pandas
* Matplotlib
* Scikit-learn

---

## Future Improvements

Potential improvements include:

* Adding weather data as external features
* Using attention-based models
* Applying transformer-based time series models
* Hyperparameter tuning for better accuracy

---
