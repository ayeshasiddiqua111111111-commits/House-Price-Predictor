
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class HousePriceModel:

    def __init__(self):
        self.model = None
        self.results = {}

    def train_model(self, data):

        # Separate input features and target
        X = data.drop(columns=["price"])
        y = data["price"]

        # Identify numerical and categorical columns
        numerical_columns = X.select_dtypes(include=["number"]).columns.tolist()
        categorical_columns = X.select_dtypes(include=["object"]).columns.tolist()

        # Preprocessing for numerical features
        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        # Preprocessing for categorical features
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        # Combine preprocessing
        preprocessor = ColumnTransformer([
            ("numerical", numerical_pipeline, numerical_columns),
            ("categorical", categorical_pipeline, categorical_columns)
        ])

        # Split dataset
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Define both models
        models = {
            "Linear Regression": LinearRegression(),

            "Random Forest": RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )
        }

        # Train and evaluate both models
        for name, algorithm in models.items():

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("regressor", algorithm)
            ])

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            mae = mean_absolute_error(y_test, predictions)
            mse = mean_squared_error(y_test, predictions)
            rmse = mse ** 0.5
            r2 = r2_score(y_test, predictions)

            self.results[name] = {
                "MAE": mae,
                "RMSE": rmse,
                "R2 Score": r2
            }

            print("\n", name)
            print("MAE:", mae)
            print("RMSE:", rmse)
            print("R2 Score:", r2)

            # Keep Random Forest as the main model
            if name == "Random Forest":
                self.model = pipeline

        print("\nMODEL COMPARISON COMPLETED!")

        return self.results

    def predict(self, input_data):

        if self.model is None:
            raise ValueError("Please train the model first.")

        return self.model.predict(input_data)

    def save_model(self, file_path="reports/house_price_model.pkl"):

        if self.model is None:
            raise ValueError("Please train the model first.")

        joblib.dump(self.model, file_path)

        print("Random Forest model saved successfully!")