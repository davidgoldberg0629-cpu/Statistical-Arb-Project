import yfinance as yf              # Yahoo Finance data
import pandas as pd               # data manipulation
import matplotlib.pyplot as plt   # plotting
import numpy as np                # math

# 1) Download data

tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META"]

data = yf.download(
    tickers,
    start="2018-01-01",
    end="2024-01-01",
    auto_adjust=True,   # adjust for splits/dividends
    group_by="ticker"
)

# Build close price dataframe (columns = tickers)
prices = pd.DataFrame({t: data[t]["Close"] for t in tickers})

# 2) Returns + correlation

rets = prices.pct_change().dropna()   # daily % returns

corr = rets.corr()                    # correlation matrix

# Find most correlated pairs (excluding self-correlation = 1)
pairs = (
    corr.where(~(corr == 1.0))
        .stack()
        .sort_values(ascending=False)
)
# print(pairs.head(10))

# 3) Choose pair

a = "GOOG"
b = "MSFT"

# 4) Build spread + Z-score

plt.figure(figsize=(10,5))

# log spread = log(price ratio)
spread = np.log(prices[a]) - np.log(prices[b])
spread.plot(title="Log Spread: GOOG - MSFT")

# rolling Z-score (60-day window)
window = 60
z = (spread - spread.rolling(window).mean()) / spread.rolling(window).std()

# plot Z-score with thresholds
plt.figure(figsize=(10,5))
z.plot(title="Z-score (60d rolling)")
plt.axhline(2, linestyle="--")    # entry threshold
plt.axhline(-2, linestyle="--")
plt.axhline(0)                   # mean
# plt.show()

# 5) Trading rules

entry = 2      # enter when Z > 2 or Z < -2
exit = 0.5     # exit when Z is near 0 (between -0.5 and 0.5)

# Create signal series aligned with time
signals = pd.Series(np.nan, index=z.index)

# Entry signals
signals[z > entry] = -1   # short spread (short GOOG, long MSFT)
signals[z < -entry] = 1   # long spread (long GOOG, short MSFT)

# Exit signals (close position when spread normalizes)
signals[abs(z) < exit] = 0

# 6) Convert signals → positions

# Forward fill positions:
# - NaN = "no new signal" → keep previous position
# - 0 = "exit" → go flat
positions = signals.ffill().fillna(0)

# 7) Compute returns

returns = np.log(prices).diff()   # log returns

# Spread returns (assumes 1:1 hedge ratio)
spread_returns = returns[a] - returns[b]

# Strategy returns:
# shift(1) prevents look-ahead bias
strategy_returns = positions.shift(1) * spread_returns

# 8) Performance

cum_returns = strategy_returns.cumsum()

plt.figure(figsize=(10,5))
cum_returns.plot(title="Strategy Performance")

# Convert log return → actual %
total_return = np.exp(cum_returns.iloc[-1]) - 1

# Add final % label to plot
plt.text(
    cum_returns.index[-1],
    cum_returns.iloc[-1],
    f"{total_return*100:.2f}%",
    fontsize=12,
    verticalalignment='bottom',
    bbox=dict(facecolor='white', alpha=0.7)
)

plt.show()