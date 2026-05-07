import joblib

from app.preprocessing import load_and_preprocess
from app.feature_engineering import create_features

from app.train_models import (
    train_xgboost,
    train_sarima,
    train_prophet,
    train_lstm
)

from app.model_selection import select_best_model


df = load_and_preprocess()

df = create_features(df)

features = [
    'lag_1',
    'lag_7',
    'lag_30',
    'rolling_mean_7',
    'rolling_std_7',
    'day_of_week',
    'month',
    'holiday'
]

train_size = int(len(df) * 0.8)

train = df[:train_size]
test = df[train_size:]


results = {}

# XGBoost
xgb_model, xgb_rmse = train_xgboost(
    train,
    test,
    features
)

results['xgboost'] = xgb_rmse


# SARIMA
sarima_model, sarima_rmse = train_sarima(
    train,
    test
)

results['sarima'] = sarima_rmse


# Prophet
prophet_model, prophet_rmse = train_prophet(
    train,
    test
)

results['prophet'] = prophet_rmse

# LSTM
lstm_model, lstm_rmse = train_lstm(df)

results['lstm'] = lstm_rmse


print(results)

best_model = select_best_model(results)

print("Best Model:", best_model)


# Save best model

if best_model == 'xgboost':

    joblib.dump(
        xgb_model,
        'saved_models/best_model.pkl'
    )

elif best_model == 'sarima':

    joblib.dump(
        sarima_model,
        'saved_models/best_model.pkl'
    )

elif best_model == 'prophet':

    joblib.dump(
        prophet_model,
        'saved_models/best_model.pkl'
    )

else:

    lstm_model.save(
        'saved_models/lstm_model.h5'
    )