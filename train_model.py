import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Sample dataset
data = {
    "area": [1000, 1500, 2000, 2500, 3000],
    "bedrooms": [2, 3, 3, 4, 4],
    "age": [10, 5, 20, 15, 8],
    "price": [300000, 400000, 500000, 600000, 650000]
}

# Convert to DataFrame
df = pd.DataFrame(data)

# ✅ Features (X) and Target (y)
X = df[["area", "bedrooms", "age"]]  # note the [[ ]]
y = df["price"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model + dataset
joblib.dump(model, "house_price_model.pkl")
df.to_csv("house_data.csv", index=False)

print("✅ Model trained and saved as house_price_model.pkl")
print("✅ Dataset saved as house_data.csv")
