import pandas as pd
import os
import joblib

from feature_engineering import extract_features

DATA_PATH = "data/chat_data.csv"

def predict_personality():
    if not os.path.exists("models/personality_model.pkl"):
        raise FileNotFoundError("❌ Model not found. Run train_model.py first.")

    df = pd.read_csv(DATA_PATH)
    df = extract_features(df)

    model = joblib.load("models/personality_model.pkl")
    scaler = joblib.load("models/scaler.pkl")

    X = df[[
        "msg_length",
        "word_count",
        "sentiment",
        "subjectivity",
        "exclamation_count",
        "question_count",
        "uppercase_ratio"
    ]]

    X_scaled = scaler.transform(X)

    risk_pred = model.predict(X_scaled)
    risk_proba = model.predict_proba(X_scaled)

    df["predicted_risk"] = risk_pred
    df["risk_confidence"] = risk_proba.max(axis=1).round(3)

    def risk_category(x):
        if x == 0:
            return "LOW"
        elif x == 1:
            return "MEDIUM"
        return "HIGH"

    df["risk_category"] = df["predicted_risk"].apply(risk_category)

    os.makedirs("outputs", exist_ok=True)
    df.to_csv("outputs/predictions.csv", index=False)

    print("✅ Predictions saved: outputs/predictions.csv")

    return df


if __name__ == "__main__":
    predict_personality()
