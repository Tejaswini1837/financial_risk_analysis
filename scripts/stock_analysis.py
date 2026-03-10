# ==========================================
# STOCK MARKET RISK ANALYSIS USING PYTHON
# ==========================================

import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest

# ---------------------------------
# Step 1: Define Stocks
# ---------------------------------

stocks = ['AAPL', 'TSLA', 'MSFT']

start_date = "2020-01-01"
end_date = "2025-01-01"

print("Downloading stock data...")

# ---------------------------------
# Step 2: Download Data
# ---------------------------------

data = yf.download(stocks, start=start_date, end=end_date)

close_prices = data['Close']

print("\nStock Price Data:")
print(close_prices.head())

# Save dataset
close_prices.to_csv("data/stock_data.csv")

# ---------------------------------
# Step 3: Calculate Daily Returns
# ---------------------------------

returns = close_prices.pct_change()

print("\nDaily Returns:")
print(returns.head())

# ---------------------------------
# Step 4: Volatility (Risk)
# ---------------------------------

volatility = returns.std()

print("\nVolatility (Risk Level):")
print(volatility)

# ---------------------------------
# Step 5: Plot Stock Trends
# ---------------------------------

plt.figure(figsize=(10,6))

for stock in stocks:
    plt.plot(close_prices.index, close_prices[stock], label=stock)

plt.title("Stock Price Trends")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()

plt.savefig("images/stock_trends.png")
plt.close()

# ---------------------------------
# Step 6: Returns Distribution
# ---------------------------------

plt.figure(figsize=(10,6))

for stock in stocks:
    sns.histplot(returns[stock].dropna(), bins=50, kde=True, label=stock)

plt.title("Daily Return Distribution")
plt.legend()

plt.savefig("images/return_distribution.png")
plt.close()

# ---------------------------------
# Step 7: Rolling Volatility
# ---------------------------------

rolling_volatility = returns.rolling(window=30).std()

plt.figure(figsize=(10,6))

for stock in stocks:
    plt.plot(rolling_volatility.index, rolling_volatility[stock], label=stock)

plt.title("30-Day Rolling Volatility")
plt.legend()

plt.savefig("images/rolling_volatility.png")
plt.close()

# ---------------------------------
# Step 8: Anomaly Detection
# ---------------------------------

model = IsolationForest(contamination=0.02)

returns_clean = returns.dropna().copy()

returns_clean["Anomaly"] = model.fit_predict(returns_clean[['AAPL']])

anomalies = returns_clean[returns_clean["Anomaly"] == -1]

print("\nAnomalies Detected:")
print(anomalies.head())

# ---------------------------------
# Step 9: Visualize Anomalies
# ---------------------------------

plt.figure(figsize=(10,6))

plt.plot(close_prices['AAPL'], label="Apple Price")

plt.scatter(
    anomalies.index,
    close_prices.loc[anomalies.index]['AAPL'],
    color='red',
    label='Anomaly'
)

plt.title("Anomaly Detection in Apple Stock")
plt.legend()

plt.savefig("images/anomaly_detection.png")
plt.close()

# ---------------------------------
# Step 10: Correlation Heatmap
# ---------------------------------

plt.figure(figsize=(8,6))

sns.heatmap(returns.corr(), annot=True, cmap='coolwarm')

plt.title("Stock Return Correlation")

plt.savefig("images/correlation_heatmap.png")
plt.close()

# ---------------------------------
# Step 11: Sharpe Ratio
# ---------------------------------

risk_free_rate = 0.01

sharpe_ratio = (returns.mean() - risk_free_rate) / returns.std()

print("\nSharpe Ratio:")
print(sharpe_ratio)

# ---------------------------------
# Step 12: Value at Risk (VaR)
# ---------------------------------

confidence_level = 0.05

var = returns.quantile(confidence_level)

print("\nValue at Risk (95% confidence):")
print(var)

# ---------------------------------
# Step 13: Portfolio Analysis
# ---------------------------------

weights = [0.33, 0.33, 0.34]

portfolio_returns = returns.dot(weights)

portfolio_volatility = portfolio_returns.std()

print("\nPortfolio Volatility:")
print(portfolio_volatility)

# ---------------------------------
# Step 14: Portfolio Return Visualization
# ---------------------------------

plt.figure(figsize=(10,6))

plt.plot(portfolio_returns)

plt.title("Portfolio Daily Returns")
plt.xlabel("Date")
plt.ylabel("Return")

plt.savefig("images/portfolio_returns.png")
plt.close()
# ---------------------------------
# Step 15: Generate Risk Report
# ---------------------------------

report = f"""
STOCK MARKET RISK ANALYSIS REPORT
---------------------------------

Analyzed Companies:
- Apple (AAPL)
- Tesla (TSLA)
- Microsoft (MSFT)

Volatility (Risk Level):
{volatility}

Sharpe Ratio:
{sharpe_ratio}

Value at Risk (95% confidence):
{var}

Portfolio Volatility:
{portfolio_volatility}

Observations:
- Higher volatility indicates higher investment risk.
- Sharpe ratio evaluates risk-adjusted returns.
- Value at Risk estimates potential downside losses.
- Portfolio analysis helps measure overall investment risk.

Analysis Completed Successfully.
"""

with open("reports/risk_report.txt", "w") as file:
    file.write(report)

print("\nRisk report generated: reports/risk_report.txt")
print("\nStock Risk Analysis Completed.")