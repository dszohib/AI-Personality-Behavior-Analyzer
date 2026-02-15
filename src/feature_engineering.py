import pandas as pd
import numpy as np
from textblob import TextBlob

def extract_features(df):
    df = df.copy()

    def sentiment_score(text):
        return TextBlob(text).sentiment.polarity

    def subjectivity_score(text):
        return TextBlob(text).sentiment.subjectivity

    df["msg_length"] = df["message"].apply(len)
    df["word_count"] = df["message"].apply(lambda x: len(x.split()))
    df["sentiment"] = df["message"].apply(sentiment_score)
    df["subjectivity"] = df["message"].apply(subjectivity_score)

    df["exclamation_count"] = df["message"].apply(lambda x: x.count("!"))
    df["question_count"] = df["message"].apply(lambda x: x.count("?"))

    df["uppercase_ratio"] = df["message"].apply(
        lambda x: sum(1 for c in x if c.isupper()) / max(len(x), 1)
    )

    return df
