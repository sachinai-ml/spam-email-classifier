"""Predict script - predict.py
Usage:
    python predict.py --model model.joblib --vect vect.joblib --text "Your message here"
"""
import argparse
import joblib

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='model.joblib')
    parser.add_argument('--vect', type=str, default='vect.joblib')
    parser.add_argument('--text', type=str, required=True)
    args = parser.parse_args()

    clf = joblib.load(args.model)
    vect = joblib.load(args.vect)
    X = vect.transform([args.text])
    pred = clf.predict(X)[0]
    label = 'spam' if pred==1 else 'ham'
    print('Prediction:', label)
