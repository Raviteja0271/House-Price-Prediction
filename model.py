import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# -----------------------------
# STEP 1: Load Dataset
# -----------------------------
data = pd.read_csv("house_data.csv")

print("\nDataset Preview:\n")
print(data.head())

# -----------------------------
# STEP 2: Features & Target
# -----------------------------
X = data[['area', 'bedrooms', 'age']]
y = data['price']

# -----------------------------
# STEP 3: Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# -----------------------------
# STEP 4: Create & Train Model
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------
# STEP 5: Model Evaluation
# -----------------------------
y_pred = model.predict(X_test)
accuracy = r2_score(y_test, y_pred)

print("\nModel Accuracy (R2 Score):", accuracy)

# -----------------------------
# STEP 6: User Input Prediction
# -----------------------------
print("\nEnter House Details:")

area = float(input("Enter area (sq ft): "))
bedrooms = int(input("Enter number of bedrooms: "))
age = int(input("Enter age of house: "))

input_data = pd.DataFrame([[area, bedrooms, age]], columns=['area', 'bedrooms', 'age'])

prediction = model.predict(input_data)

print("\n🏠 Predicted Price: ₹", round(prediction[0], 2))

# -----------------------------
# STEP 7: Visualization
# -----------------------------
plt.scatter(data['area'], data['price'])
plt.xlabel("Area (sq ft)")
plt.ylabel("Price")
plt.title("Area vs Price")
plt.grid()

plt.show()