# Spam Email Classifier (Beginner ML Project)

**What it is**
- A simple spam/ham classifier built with Python, scikit-learn and TF-IDF.
- Good starter project to demonstrate an ML workflow: data → features → model → evaluation → saving artifacts.

**Contents**
- `data/spam_sample.csv` : small sample dataset (replace with a larger dataset for real experiments)
- `train.py` : training script
- `predict.py` : script to load saved model and predict on new text
- `requirements.txt` : Python dependencies

**Quick start**
```bash
python -m venv venv
source venv/bin/activate      # mac/linux
# venv\\Scripts\\activate     # windows
pip install -r requirements.txt
python train.py --data data/spam_sample.csv --model_out model.joblib --vec_out vect.joblib
python predict.py --model model.joblib --vect vect.joblib --text "Free entry in 2 a weekly competition"
```

**How to improve**
- Use a larger labeled dataset (e.g., SMS Spam Collection)
- Try other models (RandomForest, SVM) or deep learning
- Add preprocessing: lowercasing, stopword removal, lemmatization
- Build a simple Flask API to serve the model

**LinkedIn project description (copy-paste ready)**
> Built a Spam Email Classifier using TF-IDF and Logistic Regression. Implemented data preprocessing, feature extraction, model training and evaluation. Saved model artifacts and provided scripts for inference. Stack: Python, scikit-learn, pandas, joblib.

---
