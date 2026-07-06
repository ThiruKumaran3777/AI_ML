from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load trained model and preprocessors
model = joblib.load('final_land_model.pkl')
scaler = joblib.load('scaler.pkl')
le = joblib.load('label_encoder.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect all 15 input values
        features = [float(x) for x in request.form.values()]
        final_input = np.array([features])
        final_input = scaler.transform(final_input)

        # Make prediction
        prediction = model.predict(final_input)
        output = le.inverse_transform(prediction)[0]

        return render_template('result.html', prediction_text=f"Recommended Land Use Type: {output}")
    except Exception as e:
        return render_template('result.html', prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
