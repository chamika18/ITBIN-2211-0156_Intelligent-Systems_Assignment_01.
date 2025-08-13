import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

def load_data():
    data_path = os.path.join("data", "titanic.csv")
    df = pd.read_csv(data_path)
    return df

def preprocess_data(df):
    df = df.copy()
    df['age'] = df['age'].fillna(df['age'].median())
    df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
    df = pd.get_dummies(df, columns=['sex', 'embarked'], drop_first=True)
    X = df.drop('survived', axis=1)
    y = df['survived']
    return X, y

def main():
    df = load_data()
    X, y = preprocess_data(df)

    if len(y) < 10:  # for very small datasets, skip train/test split
        print("Dataset too small; using entire dataset for training/testing.")
        X_train, X_test, y_train, y_test = X, X, y, y
    else:
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {acc:.2f}")

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/titanic_model.pkl")
    print("Model saved to models/titanic_model.pkl")

if __name__ == "__main__":
    main()
