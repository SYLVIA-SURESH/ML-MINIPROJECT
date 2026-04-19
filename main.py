import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("housing.csv")

print("Dataset:\n")
print(df)

# Features and target
X = df[["Area", "Bedrooms"]]
y = df["Price"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Show results
print("\nActual Prices:", list(y_test))
print("Predicted Prices:", y_pred)

# Sample prediction
print("\nSample Prediction:")
area = 1400
bedrooms = 3

sample = pd.DataFrame([[area, bedrooms]], columns=["Area", "Bedrooms"])
predicted_price = model.predict(sample)

print("Area:", area)
print("Bedrooms:", bedrooms)
print("Predicted Price:", int(predicted_price[0]))

# Plot graph
plt.scatter(df["Area"], df["Price"])
plt.xlabel("Area (sq.ft)")
plt.ylabel("Price")
plt.title("House Price Prediction")
plt.show()