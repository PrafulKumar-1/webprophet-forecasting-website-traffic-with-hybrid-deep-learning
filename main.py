import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, RepeatVector, TimeDistributed, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.callbacks import EarlyStopping

# Generate synthetic website traffic data
def generate_synthetic_data(n_samples=200, trend=2, seasonality_amplitude=5, noise_level=1):
    time = np.arange(n_samples)
    trend_component = trend * time
    seasonal_component = seasonality_amplitude * np.sin(2 * np.pi * time / 30)  # Monthly seasonality
    noise = noise_level * np.random.randn(n_samples)
    traffic = trend_component + seasonal_component + noise
    traffic = np.maximum(traffic, 0)  # Ensure traffic is non-negative
    return traffic

# Generate synthetic external factors (e.g., marketing spend)
def generate_external_factors(n_samples=200):
    marketing_spend = np.random.uniform(0, 10, n_samples)
    return marketing_spend

# Create a Pandas DataFrame
n_samples = 200
traffic_data = generate_synthetic_data(n_samples=n_samples)
marketing_spend = generate_external_factors(n_samples=n_samples)

df = pd.DataFrame({'traffic': traffic_data, 'marketing_spend': marketing_spend})
df['date'] = pd.date_range(start='2023-01-01', periods=n_samples, freq='D')
df = df.set_index('date')

# Data Preprocessing
scaler_traffic = MinMaxScaler()
df['traffic'] = scaler_traffic.fit_transform(df[['traffic']])

scaler_marketing = MinMaxScaler()
df['marketing_spend'] = scaler_marketing.fit_transform(df[['marketing_spend']])

# Prepare data for LSTM
def prepare_data(df, n_steps):
    X, y = [], []
    for i in range(n_steps, len(df)):
        X.append(df[['traffic', 'marketing_spend']].iloc[i-n_steps:i].values)
        y.append(df['traffic'].iloc[i])
    return np.array(X), np.array(y)

n_steps = 10 # Lookback period
X, y = prepare_data(df, n_steps)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# CNN-LSTM Model
model = Sequential()
model.add(TimeDistributed(Conv1D(filters=64, kernel_size=3, activation='relu'), input_shape=(n_steps, 2, 1))) # 2 features (traffic, marketing)
model.add(TimeDistributed(MaxPooling1D(pool_size=2)))
model.add(TimeDistributed(Flatten()))
model.add(LSTM(50, activation='relu'))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mse')

# Reshape X_train and X_test for CNN
X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], X_train.shape[2], 1))
X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], X_test.shape[2], 1))

# Train the model
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.1, callbacks=[early_stopping], verbose=0)

# Evaluate the model
loss = model.evaluate(X_test, y_test, verbose=0)
print(f'Mean Squared Error on Test Data: {loss}')

# Make predictions
y_pred = model.predict(X_test)
y_pred = y_pred.flatten()

# Inverse transform predictions and actual values
y_pred_original = scaler_traffic.inverse_transform(y_pred.reshape(-1, 1))
y_test_original = scaler_traffic.inverse_transform(y_test.reshape(-1, 1))

# Plot the results
plt.figure(figsize=(12, 6))
plt.plot(y_test_original, label='Actual Traffic', marker='.')
plt.plot(y_pred_original, label='Predicted Traffic', marker='.')
plt.xlabel('Time')
plt.ylabel('Website Traffic')
plt.title('Website Traffic Forecasting with CNN-LSTM')
plt.legend()
plt.grid(True)
plt.show()