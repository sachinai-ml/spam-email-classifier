"""Spam Email Classifier - train.py
Simple pipeline:
- load CSV (expects columns: label,text)
- split train/test
- TF-IDF Vectorizer + LogisticRegression
- save trained model and vectorizer with joblib
Usage:
    python train.py --data data/spam_sample.csv --model_out model.joblib --vec_out vect.joblib
"""
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib

def load_data(path):
    df = pd.read_csv(path)
    # simple cleanup: ensure columns exist
    if 'label' not in df.columns or 'text' not in df.columns:
        raise ValueError('CSV must have label and text columns')
    X = df['text'].astype(str)
    y = df['label'].map({'ham':0,'spam':1}).astype(int)
    return X, y

def main(args):
    X, y = load_data(args.data)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    vect = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
    X_train_tf = vect.fit_transform(X_train)
    X_test_tf = vect.transform(X_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_tf, y_train)

    preds = clf.predict(X_test_tf)
    print('Accuracy:', accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))

    joblib.dump(clf, args.model_out)
    joblib.dump(vect, args.vec_out)
    print('Saved model to', args.model_out)
    print('Saved vectorizer to', args.vec_out)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/spam_sample.csv')
    parser.add_argument('--model_out', type=str, default='model.joblib')
    parser.add_argument('--vec_out', type=str, default='vect.joblib')
    args = parser.parse_args()
    main(args)
