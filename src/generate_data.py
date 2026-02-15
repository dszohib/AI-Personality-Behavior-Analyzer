import pandas as pd
import numpy as np
import os
import random

def generate_chat_data(n=1000):
    np.random.seed(42)
    random.seed(42)

    categories = ["professional", "aggressive", "confident", "emotional", "manipulative"]

    professional_msgs = [
        "Please share the updated report by EOD.",
        "Kindly confirm the meeting schedule.",
        "I will complete the task before the deadline.",
        "Let us discuss this in tomorrow's meeting.",
        "Thank you for your support and guidance."
    ]

    aggressive_msgs = [
        "You are wasting my time again!",
        "This is completely unacceptable.",
        "Fix this issue right now or I will complain.",
        "Your work is always full of mistakes.",
        "Stop making excuses and do your job."
    ]

    confident_msgs = [
        "I am sure I can handle this project successfully.",
        "I will deliver excellent results.",
        "Trust me, I know exactly what to do.",
        "I am confident this plan will work.",
        "I can solve this problem efficiently."
    ]

    emotional_msgs = [
        "I feel really stressed and overwhelmed today.",
        "I am not sure if I can do this anymore.",
        "This situation makes me anxious.",
        "I feel disappointed and hurt by this.",
        "I am emotionally drained right now."
    ]

    manipulative_msgs = [
        "If you don’t do this, I might not help you later.",
        "Everyone else agrees with me, so you should too.",
        "If you really cared, you would do it.",
        "You owe me this, remember what I did for you.",
        "If you refuse, it will affect your reputation."
    ]

    dataset = []

    for i in range(n):
        cat = random.choice(categories)

        if cat == "professional":
            msg = random.choice(professional_msgs)
            risk = 0
        elif cat == "confident":
            msg = random.choice(confident_msgs)
            risk = 0
        elif cat == "emotional":
            msg = random.choice(emotional_msgs)
            risk = 1
        elif cat == "aggressive":
            msg = random.choice(aggressive_msgs)
            risk = 2
        else:
            msg = random.choice(manipulative_msgs)
            risk = 2

        dataset.append({
            "chat_id": i + 1,
            "message": msg,
            "risk_label": risk
        })

    return pd.DataFrame(dataset)


def main():
    os.makedirs("data", exist_ok=True)

    df = generate_chat_data(1500)
    df.to_csv("data/chat_data.csv", index=False)

    print("✅ Dataset generated successfully: data/chat_data.csv")


if __name__ == "__main__":
    main()
