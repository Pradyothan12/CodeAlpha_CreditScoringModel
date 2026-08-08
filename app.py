from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model and feature names
model = joblib.load("model/credit_model.pkl")
model_columns = joblib.load("model/model_columns.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Create dataframe with all training columns initialized to 0
    input_df = pd.DataFrame(columns=model_columns)
    input_df.loc[0] = 0

    # Fill numerical features
    input_df["age"] = int(request.form["age"])
    input_df["credit_amount"] = int(request.form["credit_amount"])
    input_df["month_duration"] = int(request.form["month_duration"])

    prediction = model.predict(input_df)[0]

    if prediction == 1:
        result = "Good Credit"
    else:
        result = "Bad Credit"

    return render_template("index.html", prediction=result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=True)