
from core.loader import DatasetLoader
from core.cleaning import DataCleaner
from core.analysis import DataAnalyzer


def test_dataset_loading():
    loader = DatasetLoader()
    data = loader.load_data("Data/housing.csv")

    assert not data.empty
    assert "price" in data.columns


def test_data_cleaning():
    loader = DatasetLoader()
    cleaner = DataCleaner()

    data = loader.load_data("Data/housing.csv")
    cleaned_data = cleaner.clean_data(data)

    assert cleaned_data.isnull().sum().sum() == 0
    assert "price" in cleaned_data.columns


def test_correlation_analysis():
    loader = DatasetLoader()
    cleaner = DataCleaner()
    analyzer = DataAnalyzer()

    data = loader.load_data("Data/housing.csv")
    cleaned_data = cleaner.clean_data(data)

    correlation = analyzer.correlation_analysis(cleaned_data)

    assert "price" in correlation.columns
    assert correlation.loc["price", "price"] == 1.0
