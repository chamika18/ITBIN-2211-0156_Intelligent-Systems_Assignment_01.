import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import joblib

DATA_PATH = "data/titanic.csv"
MODEL_PATH = "model.pkl"
METRICS_PATH = "metrics.json"

st.set_page_config(page_title="Titanic Survival Predictor", layout="wide")

@st.cache_data
def load_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    # Fallback to seaborn dataset if local CSV missing
    try:
        import seaborn as sns
        df = sns.load_dataset("titanic")
        os.makedirs("data", exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        return df
    except Exception as e:
        st.error("Could not load dataset. Please add data/titanic.csv")
        return pd.DataFrame()

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

def sidebar_nav():
    return st.sidebar.radio("Navigate", ["Home", "Data Explorer", "Visualizations", "Model Performance", "Predict"], index=0)

def home():
    st.title("🚢 Titanic Survival Prediction — Streamlit App")
    st.markdown(
        "This app explores the Titanic dataset and predicts survival probability based on passenger features. "
        "Use the sidebar to navigate through data exploration, visualizations, model metrics, and a live predictor."
    )
    st.info("Tip: If you haven't run training yet, open a terminal and run: `python train_model.py` to create `model.pkl` and `metrics.json`.")

def data_explorer(df):
    st.header("🔎 Data Explorer")
    st.write("Shape:", df.shape)
    st.write("Columns and types:")
    st.dataframe(pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str)}))

    st.subheader("Sample data")
    st.dataframe(df.head(20))

    st.subheader("Quick filters")
    col1, col2, col3 = st.columns(3)
    with col1:
        sex = st.selectbox("Sex", ["All","male","female"])
    with col2:
        pclass = st.multiselect("Pclass", sorted(df["pclass"].dropna().unique().tolist()))
    with col3:
        embarked = st.multiselect("Embarked", [x for x in df["embarked"].dropna().unique().tolist() if isinstance(x, str)])

    filt = pd.Series([True]*len(df))
    if sex != "All":
        filt &= (df["sex"] == sex)
    if pclass:
        filt &= (df["pclass"].isin(pclass))
    if embarked:
        filt &= (df["embarked"].isin(embarked))

    st.subheader("Filtered data")
    st.dataframe(df[filt].head(100))

def visualizations(df):
    st.header("📊 Visualizations")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Survival by Sex")
        fig = px.histogram(df.dropna(subset=["sex","survived"]), x="sex", color="survived", barmode="group")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("Age Distribution")
        fig = px.histogram(df.dropna(subset=["age"]), x="age", nbins=30)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Survival by Passenger Class")
    fig = px.histogram(df.dropna(subset=["pclass","survived"]), x="pclass", color="survived", barmode="group")
    st.plotly_chart(fig, use_container_width=True)

def model_performance():
    st.header("📈 Model Performance")
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH,"r",encoding="utf-8") as f:
            metrics = json.load(f)
        st.json(metrics)

        if os.path.exists("model_compare.csv"):
            st.subheader("Model Comparison (CV)")
            st.dataframe(pd.read_csv("model_compare.csv"))
        if os.path.exists("confusion_matrix.npy"):
            cm = np.load("confusion_matrix.npy")
            st.subheader("Confusion Matrix")
            st.write(pd.DataFrame(cm, index=["Actual 0","Actual 1"], columns=["Pred 0","Pred 1"]))
    else:
        st.warning("metrics.json not found. Run `python train_model.py` first.")

def predict_ui(model, df):
    st.header("🧮 Live Prediction")
    if model is None:
        st.error("Model not found. Please run `python train_model.py` first.")
        return

    st.write("Enter passenger features:")
    col1, col2, col3 = st.columns(3)
    with col1:
        pclass = st.selectbox("Passenger Class (pclass)", [1,2,3], index=2)
        sex = st.selectbox("Sex", ["male","female"])
        age = st.number_input("Age", min_value=0.0, max_value=100.0, value=float(df['age'].median() if 'age' in df else 30.0))
    with col2:
        sibsp = st.number_input("Siblings/Spouses Aboard (sibsp)", min_value=0, max_value=10, value=int(df['sibsp'].median() if 'sibsp' in df else 0))
        parch = st.number_input("Parents/Children Aboard (parch)", min_value=0, max_value=10, value=int(df['parch'].median() if 'parch' in df else 0))
    with col3:
        fare = st.number_input("Fare", min_value=0.0, value=float(df['fare'].median() if 'fare' in df else 32.0), step=0.1)
        embarked = st.selectbox("Embarked", ["S","C","Q"])

    input_df = pd.DataFrame([{
        "pclass": pclass,
        "sex": sex,
        "age": age,
        "sibsp": sibsp,
        "parch": parch,
        "fare": fare,
        "embarked": embarked
    }])

    if st.button("Predict Survival"):
        try:
            prob = model.predict_proba(input_df)[:,1][0]
            pred = int(prob >= 0.5)
            st.success(f"Predicted survival probability: {prob:.3f} → Predicted class: {pred}")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.info("Tip: Make sure your model was trained with the same feature names and preprocessing.")

def main():
    page = sidebar_nav()
    df = load_data()
    model = load_model()

    if page == "Home":
        home()
    elif page == "Data Explorer":
        data_explorer(df)
    elif page == "Visualizations":
        visualizations(df)
    elif page == "Model Performance":
        model_performance()
    elif page == "Predict":
        predict_ui(model, df)

if __name__ == "__main__":
    main()
