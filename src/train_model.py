import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

from feature_engineering import extract_features

DATA_PATH = "data/chat_data.csv"

def train_personality_model():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("❌ chat_data.csv not found. Run generate_data.py first.")

    df = pd.read_csv(DATA_PATH)
    df = extract_features(df)

    X = df[[
        "msg_length",
        "word_count",
        "sentiment",
        "subjectivity",
        "exclamation_count",
        "question_count",
        "uppercase_ratio"
    ]]

    y = df["risk_label"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        random_state=42
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    print("\n✅ Personality Risk Model Trained Successfully!\n")
    print(classification_report(y_test, preds))

    os.makedirs("models", exist_ok=True)

    joblib.dump(model, "models/personality_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")

    print("\n✅ Model Saved: models/personality_model.pkl")
    print("✅ Scaler Saved: models/scaler.pkl")


if __name__ == "__main__":
    train_personality_model()
