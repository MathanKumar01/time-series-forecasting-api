from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

# Load trained model
model = joblib.load(
    'saved_models/best_model.pkl'
)

@app.get("/")
def home():

    return {
        "message": "Forecast API Running"
    }


@app.get("/forecast")
def forecast():

    df = pd.read_excel(
        "data/sales_data.xlsx"
    )

    df['Total'] = (
        df['Total']
        .astype(str)
        .str.replace(',', '')
        .astype(float)
    )

    df['Date'] = pd.to_datetime(
        df['Date']
    )

    latest = df.iloc[-30:]

    future_data = pd.DataFrame({

        'lag_1': [latest['Total'].iloc[-1]],

        'lag_7': [latest['Total'].iloc[-7]],

        'lag_30': [latest['Total'].iloc[-30]],

        'rolling_mean_7': [
            latest['Total'].tail(7).mean()
        ],

        'rolling_std_7': [
            latest['Total'].tail(7).std()
        ],

        'day_of_week': [2],

        'month': [5],

        'holiday': [0]

    })

    prediction = model.predict(
        future_data
    )

    return {

        "forecast": prediction.tolist()

    }