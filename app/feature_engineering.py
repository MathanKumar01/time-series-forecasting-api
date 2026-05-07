import holidays

india_holidays = holidays.India()

def create_features(df):

    # Lag Features
    df['lag_1'] = df['Total'].shift(1)
    df['lag_7'] = df['Total'].shift(7)
    df['lag_30'] = df['Total'].shift(30)

    # Rolling Features
    df['rolling_mean_7'] = (
        df['Total']
        .rolling(7)
        .mean()
    )

    df['rolling_std_7'] = (
        df['Total']
        .rolling(7)
        .std()
    )

    # Date Features
    df['day_of_week'] = df['Date'].dt.dayofweek
    df['month'] = df['Date'].dt.month
    df['week'] = df['Date'].dt.isocalendar().week

    # Holiday Feature
    df['holiday'] = df['Date'].apply(
        lambda x: 1 if x in india_holidays else 0
    )

    # Remove nulls
    df = df.dropna()

    return df