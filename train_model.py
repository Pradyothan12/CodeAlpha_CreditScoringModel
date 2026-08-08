import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_csv("dataset/credit.csv")

# Convert target column
df["target"] = df["target"].map({"good": 1, "bad": 0})

# Convert categorical variables
df = pd.get_dummies(df, drop_first=True)

# Features and target
X = df.drop("target", axis=1)
y = df["target"]

# Save feature names
joblib.dump(X.columns.tolist(), "model/model_columns.pkl")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model
joblib.dump(model, "model/credit_model.pkl")

print("Model and feature names saved successfully!")