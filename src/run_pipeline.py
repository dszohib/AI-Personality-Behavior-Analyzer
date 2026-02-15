import os
import pandas as pd

from predict_personality import predict_personality
from generate_report import generate_report

def run_pipeline():
    if not os.path.exists("data/chat_data.csv"):
        print("⚠️ Dataset missing. Generating dataset first...")
        os.system("python src/generate_data.py")

    if not os.path.exists("models/personality_model.pkl"):
        print("⚠️ Model missing. Training model first...")
        os.system("python src/train_model.py")

    print("✅ Running Predictions...")
    df = predict_personality()

    print("✅ Generating Report...")
    generate_report(df)

    print("\n🔥 Full Pipeline Completed Successfully!")


if __name__ == "__main__":
    run_pipeline()
