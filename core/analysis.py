
import pandas as pd


class DataAnalyzer:

    def descriptive_statistics(self, data):
        """Calculate descriptive statistics for numerical columns."""
        numerical_data = data.select_dtypes(include=["number"])

        statistics = numerical_data.describe()

        return statistics

    def correlation_analysis(self, data):
        """Calculate correlation between numerical columns."""
        numerical_data = data.select_dtypes(include=["number"])

        correlation = numerical_data.corr()

        return correlation

    def detect_outliers(self, data):
        """Detect outliers using the IQR method."""
        numerical_data = data.select_dtypes(include=["number"])

        outliers = {}

        for column in numerical_data.columns:

            Q1 = numerical_data[column].quantile(0.25)
            Q3 = numerical_data[column].quantile(0.75)

            IQR = Q3 - Q1

            lower_limit = Q1 - 1.5 * IQR
            upper_limit = Q3 + 1.5 * IQR

            count = (
                (numerical_data[column] < lower_limit) |
                (numerical_data[column] > upper_limit)
            ).sum()

            outliers[column] = count

        return outliers
