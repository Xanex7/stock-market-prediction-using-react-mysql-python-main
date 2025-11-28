import streamlit as st
import pandas as pd
import numpy as np
from keras.models import load_model
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime
from pymongo import MongoClient
from bson import ObjectId
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# MongoDB connection
client = MongoClient("mongodb://localhost:27017/")
db = client["stock_database"]
collection = db["stock_predictions"]

# Clear the collection at the start of the program
collection.delete_many({})

st.title("Stock Price Predictor App")

# User input for stock symbol
stock = st.text_input("Enter the Stock ID", "GOOG")

# Download stock data using yfinance to determine the first available date
full_data = yf.download(stock)

if not full_data.empty:
    first_available_date = full_data.index.min().year
    last_available_date = datetime.now().year
else:
    st.error(f"No data found for {stock}. Please try a different stock.")
    st.stop()

# Year selection for data retrieval
year_range = list(range(first_available_date, last_available_date + 1))
default_index = max(0, year_range.index(first_available_date))
start_year = st.selectbox("Select Start Year", year_range, index=default_index)
end_year = st.selectbox("Select End Year", range(start_year, last_available_date + 1))

# Define start and end date for the selected year range
start = datetime(start_year, 1, 1)
end = datetime(end_year, 12, 31)

# Download stock data again for the selected range
google_data = yf.download(stock, start, end)

if google_data.empty:
    st.error(f"No data found for {stock} from {start_year} to {end_year}. Please try a different stock or date range.")
else:
    # Load pre-trained Neural Network model (LSTM)
    model = load_model(r"C:\Users\oswal\OneDrive\Desktop\stockreact\stock_price_prediction-main\Latest_stock_price_model.keras")

    st.subheader("Stock Data")
    st.write(google_data)

    stock_data_dict = google_data.reset_index().to_dict("records")
    for data in stock_data_dict:
        data["stock_name"] = stock
        data["_id"] = ObjectId()

    if stock_data_dict:
        collection.insert_many(stock_data_dict)

    splitting_len = int(len(google_data) * 0.7)
    x_test = pd.DataFrame(google_data.Close[splitting_len:])

    if len(x_test) >= 100:
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(x_test[['Close']])

        x_data = []
        y_data = []

        for i in range(100, len(scaled_data)):
            x_data.append(scaled_data[i-100:i])
            y_data.append(scaled_data[i])

        x_data, y_data = np.array(x_data), np.array(y_data)

        if x_data.shape[0] > 0:
            # Neural Network (LSTM) Predictions
            predictions_nn = model.predict(x_data)
            inv_pre_nn = scaler.inverse_transform(predictions_nn)
            inv_y_test_nn = scaler.inverse_transform(y_data)

            # Calculate Neural Network accuracy (Mean Squared Error)
            accuracy_nn = 100 - mean_squared_error(inv_y_test_nn, inv_pre_nn)

            # Random Forest Predictions
            rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
            rf_model.fit(np.arange(len(x_test)).reshape(-1, 1), x_test['Close'])
            predictions_rf = rf_model.predict(np.arange(len(x_test)).reshape(-1, 1))

            # Calculate Random Forest accuracy
            accuracy_rf = 100 - mean_squared_error(x_test['Close'], predictions_rf)

            # Combine predictions for LSTM and Random Forest
            ploting_data_rf = pd.DataFrame({
                'original_test_data': x_test['Close'].values,
                'predictions_rf': predictions_rf
            }, index=google_data.index[splitting_len:])

            ploting_data_nn = pd.DataFrame({
                'original_test_data': inv_y_test_nn.reshape(-1),
                'predictions_nn': inv_pre_nn.reshape(-1)
            }, index=google_data.index[splitting_len+100:])

            combined_data = pd.concat([ploting_data_nn, ploting_data_rf], axis=1)

            # Save prediction data to MongoDB, including stock name
            prediction_data_dict = combined_data.reset_index().to_dict("records")
            for data in prediction_data_dict:
                data["stock_name"] = stock
                data["_id"] = ObjectId()

            if prediction_data_dict:
                collection.insert_many(prediction_data_dict)

            # Plot Neural Network predictions
            st.subheader('Original vs Predicted (Neural Network)')
            st.write(ploting_data_nn)
            fig_nn = plt.figure(figsize=(15, 6))
            plt.plot(ploting_data_nn)
            st.pyplot(fig_nn)

            # Plot Random Forest predictions
            st.subheader('Original vs Predicted (Random Forest)')
            st.write(ploting_data_rf)
            fig_rf = plt.figure(figsize=(15, 6))
            plt.plot(ploting_data_rf[['original_test_data', 'predictions_rf']])
            plt.legend(["Original", "Random Forest"])
            st.pyplot(fig_rf)

            # Gauge chart for model accuracies
            st.subheader("Model Accuracy Gauge")
            fig_gauge_nn = go.Figure(go.Indicator(
                mode="gauge+number",
                value=accuracy_nn,  # Neural Network accuracy
                title={"text": "Neural Network Accuracy (%)"},
                gauge=dict(
                    axis=dict(range=[0, 100]),
                    bar=dict(color="orange"),
                    steps=[{"range": [0, 50], "color": "red"}, {"range": [50, 80], "color": "yellow"}, {"range": [80, 100], "color": "green"}]
                ),
            ))
            st.plotly_chart(fig_gauge_nn)

            fig_gauge_rf = go.Figure(go.Indicator(
                mode="gauge+number",
                value=accuracy_rf,  # Random Forest accuracy
                title={"text": "Random Forest Accuracy (%)"},
                gauge=dict(
                    axis=dict(range=[0, 100]),
                    bar=dict(color="green"),
                    steps=[{"range": [0, 50], "color": "red"}, {"range": [50, 80], "color": "yellow"}, {"range": [80, 100], "color": "green"}]
                ),
            ))
            st.plotly_chart(fig_gauge_rf)

            # Bar chart for Opening and Closing Prices
            st.subheader("Opening vs Closing Prices Bar Chart")
            fig_bar = plt.figure(figsize=(15, 6))
            plt.bar(google_data.index, google_data['Open'], color='blue', alpha=0.5, label='Open Price')
            plt.bar(google_data.index, google_data['Close'], color='orange', alpha=0.5, label='Close Price')
            plt.xlabel('Date')
            plt.ylabel('Price')
            plt.legend()
            plt.xticks(rotation=45)
            st.pyplot(fig_bar)

            # Buy/Not Buy Bar Chart (Green for Buy, Red for Not Buy)
            st.subheader("Buy vs Not Buy Bar Chart")
            buy_signal = google_data['Close'] > google_data['Open']  # Buy when close price is higher than open price
            fig_buy_sell = plt.figure(figsize=(15, 6))
            colors = ['green' if buy else 'red' for buy in buy_signal]
            plt.bar(google_data.index, google_data['Close'], color=colors)
            plt.xlabel('Date')
            plt.ylabel('Closing Price')
            plt.title("Buy (Green) vs Not Buy (Red) Decision Based on Closing Price")
            plt.xticks(rotation=45)
            st.pyplot(fig_buy_sell)

            # Pie chart for Buy vs Not Buy decisions
            st.subheader("Buy vs Not Buy Pie Chart")
            buy_count = buy_signal.sum()
            not_buy_count = len(buy_signal) - buy_count
            fig_pie, ax = plt.subplots()
            ax.pie([buy_count, not_buy_count], labels=['Buy', 'Not Buy'], colors=['green', 'red'], autopct='%1.1f%%', startangle=90)
            ax.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
            st.pyplot(fig_pie)

            # Closing Prices Bar Chart
            st.subheader("Closing Price Bar Chart")
            fig_closing_bar = plt.figure(figsize=(15, 6))
            plt.bar(google_data.index, google_data['Close'], color='blue')
            plt.xlabel('Date')
            plt.ylabel('Closing Price')
            plt.title("Closing Prices Over Time")
            plt.xticks(rotation=45)
            st.pyplot(fig_closing_bar)

            # Histogram of All-Time High Prices
            st.subheader("All-Time High Prices Histogram")
            all_time_high = google_data['High'].max()
            fig_hist = plt.figure(figsize=(15, 6))
            plt.hist(google_data['High'], bins=50, color='purple', alpha=0.7)
            plt.axvline(all_time_high, color='red', linestyle='dashed', linewidth=1, label=f'All-Time High: {all_time_high}')
            plt.xlabel('Stock High Prices')
            plt.ylabel('Frequency')
            plt.legend()
            plt.title("Distribution of All-Time High Prices")
            st.pyplot(fig_hist)

        else:
            st.error("Insufficient data for prediction.")
    else:
        st.error("Not enough test data available.")
