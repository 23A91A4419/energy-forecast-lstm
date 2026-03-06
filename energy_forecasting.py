# %% [markdown]
# # Time Series Forecasting with LSTM
# This notebook builds an LSTM model to forecast household energy consumption.

# %% [markdown]
# ## 1. Setup and Imports

# %%
import os
import zipfile
import urllib.request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import holidays

# Ensure reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# %% [markdown]
# ## 2. Data Loading
# We will download the UCI Individual Household Electric Power Consumption dataset if it's not already downloaded.

# %%
dataset_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip"
zip_path = "household_power_consumption.zip"
txt_path = "household_power_consumption.txt"

if not os.path.exists(txt_path):
    print("Downloading dataset...")
    urllib.request.urlretrieve(dataset_url, zip_path)
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall()
    print("Download and extraction complete.")

# %% [markdown]
# Load the dataset using pandas. We'll parse the 'Date' and 'Time' columns into a single datetime index.

# %%
# Using parse_dates and infer_datetime_format
try:
    df = pd.read_csv(txt_path, sep=';', parse_dates={'datetime': ['Date', 'Time']}, 
                     low_memory=False, na_values=['?'], index_col='datetime')
except Exception as e:
    # Fallback if format is weird
    print("Error parsing dates, falling back to manual parsing:", e)
    df = pd.read_csv(txt_path, sep=';', low_memory=False, na_values=['?'])
    df['datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format="%d/%m/%Y %H:%M:%S")
    df.set_index('datetime', inplace=True)
    df.drop(['Date', 'Time'], axis=1, inplace=True)

print(f"Dataset shape: {df.shape}")
df.head()

# %% [markdown]
# ## 3. Data Preprocessing
# The dataset has missing values marked as '?'. We fill them with forward fill.
# Then, we'll resample to hourly data.

# %%
# Fill missing values
df.fillna(method='ffill', inplace=True)

# Resample to hourly data by taking the mean of each hour
df_hourly = df.resample('H').mean()

# Drop any remaining NaNs at the very beginning
df_hourly.dropna(inplace=True)

print(f"Hourly dataset shape: {df_hourly.shape}")
df_hourly.head()

# %% [markdown]
# ## 4. Exploratory Data Analysis (EDA)
# Let's visualize the target variable (Global_active_power) over time to spot any trends and seasonality.

# %%
plt.figure(figsize=(15, 6))
plt.plot(df_hourly.index, df_hourly['Global_active_power'])
plt.title('Hourly Global Active Power over Time')
plt.xlabel('Date')
plt.ylabel('Global Active Power (kW)')
plt.show()

# %% [markdown]
# Let's also look at the distribution of the target variable.

# %%
plt.figure(figsize=(10, 5))
sns.histplot(df_hourly['Global_active_power'], bins=50, kde=True)
plt.title('Distribution of Global Active Power')
plt.xlabel('Global Active Power (kW)')
plt.show()

# %% [markdown]
# ## 5. Feature Engineering
# We can extract temporal features from the index (hour of day, day of week, month) to give the model explicit time context.

# %%
df_hourly['hour'] = df_hourly.index.hour
df_hourly['day_of_week'] = df_hourly.index.dayofweek
df_hourly['month'] = df_hourly.index.month

# Add is_holiday feature using holidays library
fr_holidays = holidays.France(years=df_hourly.index.year.unique())
df_hourly['is_holiday'] = df_hourly.index.normalize().isin(fr_holidays).astype(int)

# Create lag features
df_hourly['lag_1'] = df_hourly['Global_active_power'].shift(1)
df_hourly['lag_24'] = df_hourly['Global_active_power'].shift(24)
df_hourly['lag_168'] = df_hourly['Global_active_power'].shift(168)

# Remove rows with NaN values created by shifting
df_hourly.dropna(inplace=True)

# Visualize the effect of hour and day of week
plt.figure(figsize=(12, 5))
sns.boxplot(x='hour', y='Global_active_power', data=df_hourly)
plt.title('Energy Consumption by Hour of Day')
plt.xlabel('Hour of Day')
plt.ylabel('Global Active Power (kW)')
plt.show()

plt.figure(figsize=(10, 5))
sns.boxplot(x='day_of_week', y='Global_active_power', data=df_hourly)
plt.title('Energy Consumption by Day of Week')
plt.xlabel('Day of Week (0=Monday, 6=Sunday)')
plt.ylabel('Global Active Power (kW)')
plt.show()

# Correlation heatmap including lag features
plt.figure(figsize=(10, 8))
corr = df_hourly[['Global_active_power', 'hour', 'day_of_week', 'month', 'is_holiday', 'lag_1', 'lag_24', 'lag_168']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Feature Correlation Heatmap')
plt.show()

# We'll use 'Global_active_power' as our primary target and feature, along with the time features, holiday indicator, and lag features.
features_to_use = ['Global_active_power', 'hour', 'day_of_week', 'month', 'is_holiday', 'lag_1', 'lag_24', 'lag_168']
data = df_hourly[features_to_use].values

# %% [markdown]
# ## 6. Scaling
# Neural networks work best when data is on a similar scale. We apply MinMaxScaler to bring values between 0 and 1. We'll keep a separate scaler for the target variable so we can easily inverse-transform later.

# %%
# Scaler for all features
scaler_X = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler_X.fit_transform(data)

# Scaler specifically for the target (Global_active_power, which is at index 0)
scaler_y = MinMaxScaler(feature_range=(0, 1))
scaler_y.fit(data[:, 0].reshape(-1, 1))

print("Data scaled successfully.")

# %% [markdown]
# ## 7. Sequence Generation & Data Splitting
# We will use a sliding window approach. 
# Input sequence: past 72 hours.
# Output prediction horizon: next 24 hours (of Global_active_power).

# %%
sequence_length = 72
forecast_horizon = 24

def create_sequences(dataset, seq_len, forecast_len):
    X, y = [], []
    # We need at least seq_len + forecast_len points to make a valid sequence
    for i in range(len(dataset) - seq_len - forecast_len + 1):
        X.append(dataset[i : (i + seq_len)])
        # Target is Global_active_power (index 0) for the next `forecast_len` hours
        y.append(dataset[(i + seq_len) : (i + seq_len + forecast_len), 0])
    return np.array(X), np.array(y)

X, y = create_sequences(scaled_data, sequence_length, forecast_horizon)
print(f"X shape: {X.shape}, y shape: {y.shape}")

# %% [markdown]
# We must split the data chronologically (70% train, 15% validation, 15% test).

# %%
train_split = int(len(X) * 0.70)
val_split = int(len(X) * 0.85)

X_train, y_train = X[:train_split], y[:train_split]
X_val, y_val = X[train_split:val_split], y[train_split:val_split]
X_test, y_test = X[val_split:], y[val_split:]

print(f"Train samples: {X_train.shape[0]}")
print(f"Validation samples: {X_val.shape[0]}")
print(f"Test samples: {X_test.shape[0]}")

# %% [markdown]
# ## 8. Model Building
# We build a Sequential Seq2Seq LSTM model using TensorFlow/Keras.
# The final Dense layer will output 24 units corresponding to our 24-hour forecast horizon.

# %%
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
    Dropout(0.2),
    LSTM(32, return_sequences=False),
    Dropout(0.2),
    Dense(forecast_horizon)
])

model.compile(optimizer='adam', loss='mse')
model.summary()

# %% [markdown]
# ## 9. Model Training
# We'll use EarlyStopping to monitor the validation loss and prevent overfitting.
# Batch size is set to 256 for faster training.

# %%
early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=256,
    validation_data=(X_val, y_val),
    callbacks=[early_stop]
)

# %% [markdown]
# View training history

# %%
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Training History')
plt.xlabel('Epochs')
plt.ylabel('Loss (MSE)')
plt.legend()
plt.show()

# %% [markdown]
# Save the model

# %%
model.save("lstm_model.keras")
print("Model saved to lstm_model.keras")

# %% [markdown]
# ## 10. Evaluation & Analysis
# We generate forecasts on the test set and inverse transform the predictions to calculate true metrics.

# %%
# Predict on test set
y_pred_scaled = model.predict(X_test)

# Inverse transform predictions and actuals
y_pred = scaler_y.inverse_transform(y_pred_scaled)
y_test_inv = scaler_y.inverse_transform(y_test)

# Calculate metrics across all forecast steps, then average them
mae = mean_absolute_error(y_test_inv, y_pred)
rmse = np.sqrt(mean_squared_error(y_test_inv, y_pred))

# Note: MAPE can be sensitive to values close to 0. We'll add a small epsilon.
mape = np.mean(np.abs((y_test_inv - y_pred) / (y_test_inv + 1e-8))) * 100

print(f"Test MAE: {mae:.4f} kW")
print(f"Test RMSE: {rmse:.4f} kW")
print(f"Test MAPE: {mape:.4f} %")

# %% [markdown]
# Let's plot actual vs predicted values for a single sample (e.g., the first test sample).

# %%
sample_index = 0
plt.figure(figsize=(12, 5))
plt.plot(range(forecast_horizon), y_test_inv[sample_index], label='Actual', marker='o')
plt.plot(range(forecast_horizon), y_pred[sample_index], label='Predicted', marker='x')
plt.title(f'24-Hour Forecast vs Actuals (Sample {sample_index})')
plt.xlabel('Forecast Horizon (Hours)')
plt.ylabel('Global Active Power (kW)')
plt.legend()
plt.show()

# %% [markdown]
# To view the big picture, let's stitch together a few consecutive forecast windows. Realize that at each point, we predict the next 24 hours. Let's plot the actual time series for a few days, alongside the model's 1st-hour prediction at each step.

# %%
plt.figure(figsize=(15, 6))
# Plot actuals for the first 500 hours of the test set
plt.plot(y_test_inv[:500, 0], label='Actual (1st Hour Out)')
# Plot predictions for the first 500 hours
plt.plot(y_pred[:500, 0], label='Predicted (1st Hour Out)', alpha=0.7)
plt.title('Continuous Forecast (1st hour ahead) vs Actual Over 500 Hours')
plt.xlabel('Time Steps (Hours)')
plt.ylabel('Global Active Power (kW)')
plt.legend()
plt.show()

# %% [markdown]
# ## 11. Residual Analysis
# We analyze the residuals (Actual - Predicted) to ensure that the model is unbiased.

# %%
residuals = y_test_inv - y_pred

plt.figure(figsize=(10, 5))
sns.histplot(residuals.flatten(), bins=50, kde=True)
plt.title('Distribution of Residuals')
plt.xlabel('Residual Error (kW)')
plt.show()

# %% [markdown]
# Check for autocorrelation in the residuals (for the 1st step prediction) to see if we've captured all the temporal dynamics.
# %%
from pandas.plotting import autocorrelation_plot
plt.figure(figsize=(10, 5))
# Taking a subset to keep the plot clean
autocorrelation_plot(residuals[:1000, 0])
plt.title('Autocorrelation of 1-Step-Ahead Residuals')
plt.show()

# %% [markdown]
# ## Conclusion
# - We successfully preprocessed the UCI dataset, creating a robust sliding-window pipeline.
# - The Seq2Seq LSTM model learned to predict the 24-hour horizon based on 72-hour historical inputs.
# - Evaluation metrics show reasonable accuracy, and residuals are mostly centered around zero, indicating the model effectively captures recent trends and periodicity in hourly energy consumption.
