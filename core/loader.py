
import pandas as pd
from pathlib import Path


class BaseLoader:

    def validate_file(self, file_path):
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError("Dataset file not found.")

        if file_path.suffix.lower() != ".csv":
            raise ValueError("Please provide a CSV file.")

        if file_path.stat().st_size == 0:
            raise ValueError("The CSV file is empty.")


class DatasetLoader(BaseLoader):

    def load_data(self, file_path):
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError("Dataset file not found.")

        if file_path.suffix.lower() != ".csv":
            raise ValueError("Please provide a CSV file.")

        if file_path.stat().st_size == 0:
            raise ValueError("The CSV file is empty.")

        try:
            data = pd.read_csv(file_path)
        except pd.errors.EmptyDataError:
            raise ValueError("The CSV file contains no data.")
        except pd.errors.ParserError:
            raise ValueError("The CSV file has an invalid format.")

        required_columns = [
            "date", "price", "bedrooms", "bathrooms",
            "sqft_living", "sqft_lot", "floors",
            "condition", "street", "city"
        ]

        missing_columns = [
            column for column in required_columns
            if column not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Dataset is missing required columns: {missing_columns}"
            )

        if data.empty:
            raise ValueError("The dataset has no rows.")

        print("Dataset loaded successfully!")
        print("Number of rows and columns:", data.shape)
        print("Column names:", list(data.columns))

        return data

