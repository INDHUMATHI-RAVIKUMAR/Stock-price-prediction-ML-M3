
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from keras.models import load_model
from flask import Flask, render_template, request, send_file
import datetime as dt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import os
plt.style.use("fivethirtyeight")

app = Flask(__name__)

# Load the model
model = load_model('stock_dl_model.h5')

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        stock = request.form.get('stock')
        if not stock:
            stock = 'POWERGRID.NS'  # Default stock
        
        # Define dates
        start = dt.datetime(2020, 1, 1)
        end = dt.datetime(2024, 11, 1)
        
        # Download stock data
        df = yf.download(stock, start=start, end=end)

        # Handle missing data
        if df.empty or 'Close' not in df.columns:
            print("Error: No data downloaded for this stock")
            return render_template('index.html', error="No data found for this stock symbol.")

        # Descriptive Data
        data_desc = df.describe()
        
        # EMAs
        ema20 = df.Close.ewm(span=20, adjust=False).mean()
        ema50 = df.Close.ewm(span=50, adjust=False).mean()
        ema100 = df.Close.ewm(span=100, adjust=False).mean()
        ema200 = df.Close.ewm(span=200, adjust=False).mean()
        
        # ------ FIXED ML SECTION START ------

        # Split data
        data_training = pd.DataFrame(df['Close'][0:int(len(df)*0.70)])
        data_testing = pd.DataFrame(df['Close'][int(len(df)*0.70):])

        # Scale training data only
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(data_training)

        # Prepare data for prediction
        past_100_days = data_training.tail(100)
        final_df = pd.concat([past_100_days, data_testing], ignore_index=True)

        # Transform
        input_data = scaler.transform(final_df)

        # Build x_test and y_test
        x_test = []
        y_test_scaled = []

        for i in range(100, input_data.shape[0]):
            x_test.append(input_data[i-100:i])
            y_test_scaled.append(input_data[i, 0])

        x_test = np.array(x_test)
        y_test_scaled = np.array(y_test_scaled).reshape(-1, 1)

        # Predict
        y_pred_scaled = model.predict(x_test)

        # Proper inverse scaling
        y_pred = scaler.inverse_transform(y_pred_scaled).flatten()
        y_test = scaler.inverse_transform(y_test_scaled).flatten()

        # ------ FIXED ML SECTION END ------

        # Plot 1: Closing Price with EMA 20 & 50
        fig1, ax1 = plt.subplots(figsize=(12, 6))
        ax1.plot(df.Close, 'y', label='Closing Price')
        ax1.plot(ema20, 'g', label='EMA 20')
        ax1.plot(ema50, 'r', label='EMA 50')
        ax1.set_title("Closing Price vs Time (20 & 50 Days EMA)")
        ax1.set_xlabel("Time")
        ax1.set_ylabel("Price")
        ax1.legend()
        ema_chart_path = "static/ema_20_50.png"
        fig1.savefig(ema_chart_path)
        plt.close(fig1)
        
        # Plot 2: Closing Price with EMA 100 & 200
        fig2, ax2 = plt.subplots(figsize=(12, 6))
        ax2.plot(df.Close, 'y', label='Closing Price')
        ax2.plot(ema100, 'g', label='EMA 100')
        ax2.plot(ema200, 'r', label='EMA 200')
        ax2.set_title("Closing Price vs Time (100 & 200 Days EMA)")
        ax2.set_xlabel("Time")
        ax2.set_ylabel("Price")
        ax2.legend()
        ema_chart_path_100_200 = "static/ema_100_200.png"
        fig2.savefig(ema_chart_path_100_200)
        plt.close(fig2)
        
        # Plot 3: Predictions vs Actual
        fig3, ax3 = plt.subplots(figsize=(12, 6))
        ax3.plot(y_test, 'g', label="Original Price", linewidth=1)
        ax3.plot(y_pred, 'r', label="Predicted Price", linewidth=1)
        ax3.set_title("Prediction vs Original Trend")
        ax3.set_xlabel("Time")
        ax3.set_ylabel("Price")
        ax3.legend()
        prediction_chart_path = "static/stock_prediction.png"
        fig3.savefig(prediction_chart_path)
        plt.close(fig3)
        
        # Save CSV
        csv_file_path = f"static/{stock.replace('.', '_')}_dataset.csv"
        df.to_csv(csv_file_path)

        # Render UI
        return render_template(
            'index.html',
            plot_path_ema_20_50=ema_chart_path, 
            plot_path_ema_100_200=ema_chart_path_100_200, 
            plot_path_prediction=prediction_chart_path, 
            data_desc=data_desc.to_html(classes='table table-bordered'),
            dataset_link=csv_file_path
        )

    return render_template('index.html')

@app.route('/download/<filename>')
def download_file(filename):
    return send_file(f"static/{filename}", as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True)
