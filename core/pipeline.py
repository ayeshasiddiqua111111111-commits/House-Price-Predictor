
import logging

from core.loader import DatasetLoader
from core.cleaning import DataCleaner
from core.analysis import DataAnalyzer
from core.model import HousePriceModel


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)


class HousePricePipeline:

    def __init__(self):
        # Composition: creating objects of other classes
        self.loader = DatasetLoader()
        self.cleaner = DataCleaner()
        self.analyzer = DataAnalyzer()
        self.model = HousePriceModel()

    def run_analysis(self, file_path):

        try:
            logging.info("Starting data analysis...")

            # Load dataset
            data = self.loader.load_data(file_path)

            # Clean dataset
            cleaned_data = self.cleaner.clean_data(data)

            # Perform analysis
            statistics = self.analyzer.descriptive_statistics(
                cleaned_data
            )

            correlation = self.analyzer.correlation_analysis(
                cleaned_data
            )

            outliers = self.analyzer.detect_outliers(
                cleaned_data
            )

            logging.info("Data analysis completed!")

            return {
                "cleaned_data": cleaned_data,
                "statistics": statistics,
                "correlation": correlation,
                "outliers": outliers
            }

        except Exception as error:
            logging.error("Analysis failed: %s", error)
            raise

    def train_model(self, cleaned_data):

        try:
            logging.info("Training prediction models...")

            results = self.model.train_model(cleaned_data)

            logging.info("Model training completed!")

            return results

        except Exception as error:
            logging.error("Model training failed: %s", error)
            raise

    def predict(self, input_data):
        return self.model.predict(input_data)

    def save_model(self):
        self.model.save_model()
