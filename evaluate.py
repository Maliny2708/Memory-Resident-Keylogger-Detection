# evaluate.py
from sklearn.metrics import classification_report

def evaluate(model, X_test, y_test):
    preds = (model.predict(X_test) > 0.5).astype(int)
    print(classification_report(y_test, preds))