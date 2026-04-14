from flask import Flask, render_template, request
import pandas as pd
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# Load and train model
data = pd.read_csv("house_data.csv")
X = data[['area', 'bedrooms', 'age']]
y = data['price']

model = LinearRegression()
model.fit(X, y)

def format_price(price):
    """Format price in Indian numbering system"""
    price = round(price)

    if price >= 10000000:  # 1 crore
        crores = price / 10000000
        if crores == int(crores):
            return f"₹{int(crores)} Crore"
        else:
            return f"₹{crores:.1f} Crore"
    elif price >= 100000:  # 1 lakh
        lakhs = price / 100000
        if lakhs == int(lakhs):
            return f"₹{int(lakhs)} Lakh"
        else:
            return f"₹{lakhs:.1f} Lakh"
    else:
        # Format with commas for smaller amounts
        return f"₹{price:,}"

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    area = float(request.form['area'])
    bedrooms = int(request.form['bedrooms'])
    age = int(request.form['age'])

    input_data = pd.DataFrame([[area, bedrooms, age]],
                              columns=['area', 'bedrooms', 'age'])

    prediction = model.predict(input_data)[0]

    formatted_price = format_price(prediction)

    return render_template('index.html',
                           prediction_text=f"Predicted Price: {formatted_price}")

if __name__ == "__main__":
    app.run(debug=True)