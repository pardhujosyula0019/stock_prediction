import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

data = pd.read_csv("stock_data.csv")

data['Prediction'] = data['Close'].shift(-1)  
data = data[:-1]


X = np.array(data['Close']).reshape(-1, 1) 
y = np.array(data['Prediction']).reshape(-1, 1) 


model = LinearRegression()
model.fit(X, y)


predictions = model.predict(X)


plt.figure(figsize=(8,5))
plt.plot(data['Date'], y, label="Actual Price", marker='o')
plt.plot(data['Date'], predictions, label="Predicted Price", marker='x')
plt.xlabel("Date")
plt.ylabel("Stock Price")
plt.title("Stock Price Prediction")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()


today_price = np.array([[173]])
predicted_price = model.predict(today_price)
print(f"If today's closing price is 173, tomorrow's predicted price is: {predicted_price[0][0]:.2f}")
