
import pandas as pd


class DataCleaner:

    def clean_data(self, data):

        # Create a copy so the original dataset remains unchanged
        data = data.copy()

        # Remove duplicate rows
        data = data.drop_duplicates()

        # Convert date column to datetime
        data["date"] = pd.to_datetime(data["date"], errors="coerce")

        # Convert numeric columns to numbers
        numeric_columns = [
            "price",
            "bedrooms",
            "bathrooms",
            "sqft_living",
            "sqft_lot",
            "floors",
            "condition"
        ]

        for column in numeric_columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")

        # Remove rows with missing or invalid target price
        data = data.dropna(subset=["price"])

        # Remove zero or negative house prices
        data = data[data["price"] > 0]

        # Fill missing numeric values with median
        for column in numeric_columns:
            if column != "price":
                data[column] = data[column].fillna(data[column].median())

        # Fill missing city and street values with most frequent value
        for column in ["city", "street"]:
            data[column] = data[column].fillna(data[column].mode()[0])

        # Create useful features from date
        data["year"] = data["date"].dt.year
        data["month"] = data["date"].dt.month

        # Fill missing year and month values
        data["year"] = data["year"].fillna(data["year"].median())
        data["month"] = data["month"].fillna(data["month"].median())
        data = data.drop(columns=["year"])

        # Remove original date column
        data = data.drop(columns=["date"])

        print("Data cleaning completed!")
        print("Remaining rows and columns:", data.shape)
        print("Missing values:", data.isnull().sum().sum())

        return data