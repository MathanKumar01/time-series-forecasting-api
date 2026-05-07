import pandas as pd

def load_and_preprocess():

    df = pd.read_excel("data/sales_data.xlsx")

    # Clean total column
    df['Total'] = (
        df['Total']
        .astype(str)
        .str.replace(',', '')
        .astype(float)
    )

    # Convert date
    df['Date'] = pd.to_datetime(df['Date'])

    # Sort data
    df = df.sort_values('Date')

    return df