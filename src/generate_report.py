import os

def generate_report(df):
    os.makedirs("outputs", exist_ok=True)

    report_path = "outputs/personality_report.txt"

    total = len(df)
    low = len(df[df["risk_category"] == "LOW"])
    medium = len(df[df["risk_category"] == "MEDIUM"])
    high = len(df[df["risk_category"] == "HIGH"])

    avg_sentiment = df["sentiment"].mean()
    avg_subjectivity = df["subjectivity"].mean()
    avg_confidence = df["risk_confidence"].mean()

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=========================================\n")
        f.write(" AI PERSONALITY & BEHAVIOR ANALYSIS REPORT\n")
        f.write("=========================================\n\n")

        f.write(f"Total Messages Analyzed: {total}\n\n")

        f.write("Risk Category Distribution:\n")
        f.write(f"LOW Risk: {low}\n")
        f.write(f"MEDIUM Risk: {medium}\n")
        f.write(f"HIGH Risk: {high}\n\n")

        f.write("Behavioral Summary:\n")
        f.write(f"Average Sentiment Score: {avg_sentiment:.3f}\n")
        f.write(f"Average Subjectivity Score: {avg_subjectivity:.3f}\n")
        f.write(f"Average Prediction Confidence: {avg_confidence:.3f}\n\n")

        f.write("Insights:\n")

        if high > medium and high > low:
            f.write("- The subject shows strong signs of aggressive/manipulative behavior.\n")
        elif medium > low:
            f.write("- The subject shows emotional instability but not extreme toxicity.\n")
        else:
            f.write("- The subject appears stable, professional, and low-risk.\n")

        if avg_sentiment < -0.2:
            f.write("- Sentiment indicates negativity and emotional tension.\n")
        elif avg_sentiment > 0.2:
            f.write("- Sentiment indicates positivity and confidence.\n")
        else:
            f.write("- Sentiment is neutral overall.\n")

        f.write("\nRecommendation:\n")
        f.write("- If HIGH risk dominates, HR or team leadership should monitor communication.\n")
        f.write("- If MEDIUM risk dominates, counseling and workload review is recommended.\n")
        f.write("- LOW risk indicates stable communication behavior.\n")

    print(f"✅ Report generated: {report_path}")


if __name__ == "__main__":
    print("Run this file through run_pipeline.py")
