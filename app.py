
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from core.pipeline import HousePricePipeline


st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Predictor")
st.write("Analyze housing data and predict house prices using Machine Learning.")

# Create pipeline
if "pipeline" not in st.session_state:
    st.session_state.pipeline = HousePricePipeline()

pipeline = st.session_state.pipeline

# Dataset upload
st.sidebar.header("Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload a housing CSV file",
    type=["csv"]
)

try:
    if uploaded_file is not None:
        raw_data = pd.read_csv(uploaded_file)
        cleaned_data = pipeline.cleaner.clean_data(raw_data)

        statistics = pipeline.analyzer.descriptive_statistics(cleaned_data)
        correlation = pipeline.analyzer.correlation_analysis(cleaned_data)
        outliers = pipeline.analyzer.detect_outliers(cleaned_data)

    else:
        results = pipeline.run_analysis("Data/housing.csv")
        cleaned_data = results["cleaned_data"]
        statistics = results["statistics"]
        correlation = results["correlation"]
        outliers = results["outliers"]

    st.success("Dataset loaded and cleaned successfully!")

    # Dataset information
    st.header("1. Dataset Overview")

    col1, col2 = st.columns(2)

    col1.metric("Total Rows", cleaned_data.shape[0])
    col2.metric("Total Columns", cleaned_data.shape[1])

    st.subheader("Cleaned Dataset")
    st.dataframe(cleaned_data.head(10), use_container_width=True)

    # Descriptive statistics
    st.header("2. Descriptive Statistics")
    st.dataframe(statistics, use_container_width=True)

    # Correlation
    st.header("3. Correlation Analysis")
    st.dataframe(correlation, use_container_width=True)

    # Charts
    st.header("4. Data Visualizations")

    chart_choice = st.selectbox(
        "Choose a chart",
        [
            "Price Distribution",
            "Living Area vs Price",
            "Average Price by Bedrooms",
            "Price by House Condition"
        ]
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    if chart_choice == "Price Distribution":
        ax.hist(cleaned_data["price"], bins=30)
        ax.set_title("Distribution of House Prices")
        ax.set_xlabel("House Price")
        ax.set_ylabel("Number of Houses")

    elif chart_choice == "Living Area vs Price":
        ax.scatter(
            cleaned_data["sqft_living"],
            cleaned_data["price"],
            alpha=0.5
        )
        ax.set_title("Living Area vs House Price")
        ax.set_xlabel("Living Area (sqft)")
        ax.set_ylabel("House Price")

    elif chart_choice == "Average Price by Bedrooms":
        average_prices = cleaned_data.groupby("bedrooms")["price"].mean()
        ax.bar(average_prices.index.astype(str), average_prices.values)
        ax.set_title("Average House Price by Bedrooms")
        ax.set_xlabel("Number of Bedrooms")
        ax.set_ylabel("Average Price")

    elif chart_choice == "Price by House Condition":
        cleaned_data.boxplot(
            column="price",
            by="condition",
            ax=ax
        )
        ax.set_title("House Price by Condition")
        ax.set_xlabel("House Condition")
        ax.set_ylabel("House Price")
        fig.suptitle("")

    st.pyplot(fig)
    plt.close(fig)

    # Outlier detection
    st.header("5. Outlier Detection")
    st.write(outliers)

    # Model training
    st.header("6. Machine Learning Model Comparison")

    if st.button("Train Prediction Models"):
        with st.spinner("Training models..."):
            model_results = pipeline.train_model(cleaned_data)

        st.success("Model training completed!")

        comparison = pd.DataFrame(model_results).T
        st.dataframe(comparison, use_container_width=True)

        st.info("Random Forest is selected as the main prediction model.")

    # House price prediction
    st.header("7. Predict House Price")

    st.write("Enter the house details below.")

    with st.form("prediction_form"):

        bedrooms = st.number_input("Bedrooms", 1, 20, 3)
        bathrooms = st.number_input("Bathrooms", 1.0, 10.0, 2.0)
        sqft_living = st.number_input("Living Area (sqft)", 100, 20000, 1500)
        sqft_lot = st.number_input("Lot Area (sqft)", 100, 1000000, 5000)
        floors = st.number_input("Floors", 1.0, 5.0, 1.0)
        condition = st.number_input("Condition", 1, 5, 3)

        city = st.selectbox(
            "City",
            sorted(cleaned_data["city"].astype(str).unique())
        )

        street = st.selectbox(
            "Street",
            sorted(cleaned_data["street"].astype(str).unique())
        )

        month = st.selectbox("Month", [5, 6, 7], index=1)

        predict_button = st.form_submit_button("Predict House Price")

    if predict_button:

        if pipeline.model.model is None:
            st.warning("Please train the models first by clicking Train Prediction Models.")
        else:
            input_data = pd.DataFrame([{
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "sqft_living": sqft_living,
                "sqft_lot": sqft_lot,
                "floors": floors,
                "condition": condition,
                "street": street,
                "city": city,
                "month": month
            }])

            prediction = pipeline.predict(input_data)[0]

            st.success(
                f"Estimated House Price: {prediction:,.2f}"
            )

    # Download cleaned dataset
    st.header("8. Download Cleaned Dataset")

    csv_data = cleaned_data.to_csv(index=False)

    st.download_button(
        label="Download Cleaned CSV",
        data=csv_data,
        file_name="cleaned_housing_data.csv",
        mime="text/csv"
    )

except Exception as error:
    st.error(f"An error occurred: {error}")

