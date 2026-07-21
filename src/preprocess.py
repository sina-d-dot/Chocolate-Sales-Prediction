import numpy as np
import pandas as pd


class DataPreprocessor:

    def __init__(self):
        pass

    # -----------------------------
    # Data Type Conversion
    # -----------------------------
    def convert_data_types(self, df):

       df = df.copy()

       df["Amount"] = pd.to_numeric(
        df["Amount"],
        errors="coerce"
    )

       return df

    # -----------------------------
    # Missing Values
    # -----------------------------
    def handle_missing_values(self, df):
        df = df.copy()

        df = df.dropna(subset=["Amount"])

        df["Price_per_Box"] = df["Price_per_Box"].fillna(
        df["Price_per_Box"].median()
    )

        df["Discount_Pct"] = df["Discount_Pct"].fillna(
        df["Discount_Pct"].median()
    )

        df["Marketing_Spend"] = df["Marketing_Spend"].fillna(
        df["Marketing_Spend"].median()
    )

        return df  

    # -----------------------------
    # Feature Engineering
    # -----------------------------
    def create_date_features(self, df):
        df = df.copy()

        df["Order_Date"] = pd.to_datetime(
        df["Order_Date"],
        format="mixed",
        dayfirst=False
    )

        df["Year"] = df["Order_Date"].dt.year

        df["Month"] = df["Order_Date"].dt.month

        df["Quarter"] = df["Order_Date"].dt.quarter

        df["DayOfWeek"] = df["Order_Date"].dt.dayofweek

        df = df.drop(columns=["Order_Date"])

        return df

    # -----------------------------
    # Encoding
    # -----------------------------
    def encode_categorical_features(self, df):
        df = df.copy()

        df = pd.get_dummies(df,
        columns=[
            "Product",
            "Country",
            "Channel",
            "Salesperson"
        ],
        drop_first=True
    )
        return df


    # -----------------------------
    # Complete Pipeline
    # -----------------------------
    def transform(self, df):

        df = self.convert_data_types(df)

        df = self.handle_missing_values(df)

        df = self.create_date_features(df)

        df = self.encode_categorical_features(df)

        return df