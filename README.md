
##  Dataset Description
The project depends on a dataset named `statistics_on_daily_passenger_traffic.csv`.
**Data format requirements:**
*   **Date** (`日期`): Format `DD-MM-YYYY` (e.g., `01-01-2024`)
*   **Passenger categories**: Must include numerical columns such as `香港居民` (HK Residents), `内地访客` (Mainland Visitors), `其他访客` (Other Visitors), and `总计` (Total)
---
##  Environment Configuration and Dependencies
It is recommended to use Python 3.8+ and virtual environment to run this project.
```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels torch
```
---
##  Usage Instructions
### 1. Run EDA and Traditional Models (Linear Regression+SARIMA.ipynb)
This Jupyter Notebook performs complete data cleaning, anomaly detection, visual EDA, and trains/evaluates multiple traditional time series models, finally outputting 30-day future predictions.
```bash
# Open the notebook
jupyter notebook Linear Regression+SARIMA.ipynb
```
### 2. Run Deep Learning Neural Network Model (Neural Network.py)
This script uses past 14 days of data as features, combined with weekly periodic features, to train via MLP neural network and output 30-day rolling predictions.
```bash
python "Neural Network.py"
```
---

##  Core Methodology
### Data Preprocessing (Common Logic for Both Scripts)
*   **Anomaly Detection**: For data after February 6, 2023 (post-COVID recovery period), calculate 14-day rolling median and identify data below 40% of the median as anomalies caused by extreme weather (e.g., typhoons) or unexpected events.
*   **Data Cleaning**: Anomalies are set to null values and smoothed using linear interpolation.
### Module 1: Traditional Statistics and Machine Learning (`Linear Regression+SARIMA.ipynb`)
*   **Feature Engineering**: Extract 7-day lag features (Lag_1 to Lag_7), 7-day rolling mean, time features (year/month/day/day of week/weekend indicator), and COVID impact indicator.
*   **Model Comparison**:
    *   **Linear Regression**: Baseline prediction using rich handcrafted features.
    *   **ARIMA(1,1,1)**: Classic Autoregressive Integrated Moving Average model.
    *   **SARIMA(1,1,1)(1,1,0,7)**: Seasonal differencing with period 7 to capture "weekly effect".
*   **Validation Method**: Uses `TimeSeriesSplit` for 3-fold time series cross-validation, and selects the best model based on MSE and MAPE on the test set.
### Module 2: Deep Learning Prediction (`Neural Network.py`)
*   **Feature Engineering**: Extracts 14-day lag values and encodes weekly periodicity through sine/cosine transformation (`week_sin`, `week_cos`) to avoid introducing unordered discrete variables.
*   **Model Architecture**: Simple Multi-Layer Perceptron (MLP)
    *   `Linear(16 -> 32)` -> `ReLU` -> `Dropout(0.2)` -> `Linear(32 -> 1)`
*   **Training Strategy**:
    *   Loss function: MSE
    *   Optimizer: AdamW (with weight decay to prevent overfitting)
    *   Dynamic learning rate: `ReduceLROnPlateau` (halves learning rate when validation loss plateaus)
    *   Early stopping: Patience=20 to prevent overfitting
    *   Gradient clipping: Maximum norm set to 1.0 for training stability
---
##  Output Products
After running the scripts, the following visualization charts (PNG format) and console logs will be generated in the current directory:
### From `Linear Regression+SARIMA.ipynb`:
1.  `EDA_Boxplot_DayOfWeek.png`: Boxplot of passenger traffic distribution by day of week.
2.  `EDA_Visitor_Ratio.png`: Pie chart of visitor type composition (HK Residents/Mainland/Others).
3.  `EDA_Decomposition.png`: Time series decomposition plot (trend, seasonal, residual).
4.  `Anomaly_Detection.png`: Anomaly detection visualization (marked with red dots).
5.  `Individual_Model_Comparisons_Subplots.png`: Multi-model subplot comparison.
6.  `Triple_Time_Series_Comparison.png`: Comparison curves of LR, ARIMA, SARIMA models on the same canvas.
7.  `Model_Diagnostics.png`: Residual diagnostic plot for the best statistical model.
8.  `Future_30Days_Forecast.png`: 30-day future forecast based on the best traditional model.
### From `Neural Network.py`:
1.  Console output: Training process logs, test set MSE/MAPE evaluation metrics.
2.  Pop-up window: Historical 60-day data + 30-day prediction trend based on neural network model.
---
##  Model Evaluation Results Example
The system automatically outputs prediction accuracy for each model, helping decision-makers choose the most robust prediction:
| Model             | MSE       | MAPE   |
|------------------|-----------|--------|
| Neural Network   | 5,568,359,936 | 4.78%  |
| Linear Regression| 7,210,090,527 | 6.95%  |
| SARIMA           | 11,414,776,824 | 8.14%  |
| ARIMA| 86,498,418,061 | 23.37%  |
---
##  Notes
*   The deep learning script (`Neural Network.py`) uses hardcoded time nodes when dividing datasets (training start: 2024-01-01). If you need to process data from other time periods, please modify the `divide_dataset` parameters in `__main__`.
*   The neural network predicts future 30 days using **autoregressive rolling prediction** (using the previous prediction as input for the next step), and errors may accumulate as the prediction horizon increases.


