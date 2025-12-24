
## Dataset
The dataset is not included due to size limits. Download it from Kaggle: [https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs] and place it in data/Data/Stocks/


#  Stock Price Prediction using LSTM

##  Problem Statement
Predicting stock price trends can help users make smarter investment decisions by analyzing historical market data.

##  Objective
To develop a Long Short-Term Memory (LSTM) neural network that predicts stock prices based on historical time-series data.

##  Dataset
- Source: Yahoo Finance (via Kaggle)
- Data includes:
  - Date
  - Open
  - High
  - Low
  - Close
  - Volume

The dataset is stored inside:
data/Data/Stocks/

##  Model Description
- Long Short-Term Memory (LSTM) Neural Network
- Two LSTM layers
- Dense layers for prediction
- Optimizer: Adam
- Loss Function: Mean Squared Error (MSE)

##  Technologies Used
- Python 3.10
- TensorFlow / Keras
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- VS Code

##  Project Structure
STOCK/
│
├── data/
│ └── Data/
│ ├── ETFs/
│ └── Stocks/
│
├── models/
│ └── AAPL_final_model.h5
│
├── results/
│ └── AAPL_actual_vs_predicted.png
│
├── stock_1stm.py


##  How to Run the Project (VS Code)

1. Open the project folder in VS Code
2. Open terminal (`Ctrl + ``)
3. Create virtual environment:
```bash
py -3.10 -m venv venv

Activate virtual environment:
.\venv\Scripts\activate

Install required libraries:
pip install pandas numpy matplotlib scikit-learn tensorflow==2.12.0

Run the project:
python stock_1stm.py

