import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler

from xgboost import XGBRegressor

from statsmodels.tsa.statespace.sarimax import SARIMAX

from prophet import Prophet

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense


# =========================
# XGBOOST
# =========================

def train_xgboost(train, test, features):

    X_train = train[features]
    y_train = train['Total']

    X_test = test[features]
    y_test = test['Total']

    model = XGBRegressor()

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    rmse = np.sqrt(
        mean_squared_error(y_test, preds)
    )

    return model, rmse


# =========================
# SARIMA
# =========================

def train_sarima(train, test):

    model = SARIMAX(
        train['Total'],
        order=(1,1,1),
        seasonal_order=(1,1,1,7)
    )

    model_fit = model.fit()

    preds = model_fit.forecast(
        steps=len(test)
    )

    rmse = np.sqrt(
        mean_squared_error(
            test['Total'],
            preds
        )
    )

    return model_fit, rmse


# =========================
# PROPHET
# =========================

def train_prophet(train, test):

    prophet_train = train[['Date', 'Total']]

    prophet_train.columns = ['ds', 'y']

    model = Prophet()

    model.fit(prophet_train)

    future = model.make_future_dataframe(
        periods=len(test)
    )

    forecast = model.predict(future)

    preds = forecast['yhat'][-len(test):]

    rmse = np.sqrt(
        mean_squared_error(
            test['Total'],
            preds
        )
    )

    return model, rmse


# =========================
# LSTM
# =========================

def train_lstm(df):

    data = df[['Total']].values

    # Scale data
    scaler = MinMaxScaler()

    scaled_data = scaler.fit_transform(data)

    X = []
    y = []

    window = 30

    # Create sequences
    for i in range(window, len(scaled_data)):

        X.append(
            scaled_data[i-window:i]
        )

        y.append(
            scaled_data[i]
        )

    X = np.array(X)
    y = np.array(y)

    # Train Test Split
    train_size = int(len(X) * 0.8)

    X_train = X[:train_size]
    X_test = X[train_size:]

    y_train = y[:train_size]
    y_test = y[train_size:]

    # Build model
    model = Sequential()

    model.add(
        LSTM(
            64,
            input_shape=(
                X_train.shape[1],
                X_train.shape[2]
            )
        )
    )

    model.add(Dense(1))

    model.compile(
        optimizer='adam',
        loss='mse'
    )

    # Train
    model.fit(
        X_train,
        y_train,
        epochs=10,
        batch_size=32,
        verbose=1
    )

    # Predict
    preds = model.predict(X_test)

    # Inverse transform
    preds = scaler.inverse_transform(preds)

    y_test_actual = scaler.inverse_transform(
        y_test
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test_actual,
            preds
        )
    )

    return model, rmse