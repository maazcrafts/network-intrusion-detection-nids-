import os
import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(
    page_title="Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide"
)

# ---------- Styling ----------
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {
    padding: 42px 48px;
    border-radius: 24px;
    background: linear-gradient(135deg, #172554, #2563eb);
    color: white;
    margin-bottom: 30px;
}
.hero h1 {font-size: 48px; margin-bottom: 10px;}
.hero p {font-size: 20px; margin: 0;}
.metric-card {
    padding: 20px;
    border-radius: 16px;
    background: #20212a;
    min-height: 120px;
}
.result-normal {
    padding: 25px;
    border-radius: 18px;
    background: #123b2a;
    border: 1px solid #35c982;
}
.result-attack {
    padding: 25px;
    border-radius: 18px;
    background: #4a1717;
    border: 1px solid #ff5c5c;
}
</style>
""", unsafe_allow_html=True)

# ---------- Data ----------
current_folder = os.path.dirname(__file__)
train_path = os.path.join(current_folder, "KDDTrain.parquet")
test_path = os.path.join(current_folder, "KDDTest.parquet")

if not os.path.exists(train_path) or not os.path.exists(test_path):
    st.error("KDDTrain.parquet and KDDTest.parquet must be in the same folder as this Python file.")
    st.stop()

@st.cache_resource
def train_model():
    train_data = pd.read_parquet(train_path)
    test_data = pd.read_parquet(test_path)

    train_data["attack"] = train_data["class"].apply(
        lambda x: 0 if x == "normal" else 1
    )
    test_data["attack"] = test_data["class"].apply(
        lambda x: 0 if x == "normal" else 1
    )

    protocol_encoder = LabelEncoder()
    service_encoder = LabelEncoder()
    flag_encoder = LabelEncoder()

    train_data["protocol_type"] = protocol_encoder.fit_transform(
        train_data["protocol_type"]
    )
    train_data["service"] = service_encoder.fit_transform(
        train_data["service"]
    )
    train_data["flag"] = flag_encoder.fit_transform(
        train_data["flag"]
    )

    # Handle categories that may appear in test data but not training data.
    # The original project expects the same categories, so unseen categories
    # are mapped to the first known category to keep the web app robust.
    for col, encoder in [
        ("protocol_type", protocol_encoder),
        ("service", service_encoder),
        ("flag", flag_encoder),
    ]:
        known = set(encoder.classes_)
        test_data[col] = test_data[col].apply(
            lambda x: x if x in known else encoder.classes_[0]
        )
        test_data[col] = encoder.transform(test_data[col])

    X_train = train_data.drop(["class", "classnum", "attack"], axis=1)
    y_train = train_data["attack"]

    X_test = test_data.drop(["class", "classnum", "attack"], axis=1)
    y_test = test_data["attack"]

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    importance = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    return (
        model, X_test, y_test, accuracy, importance,
        protocol_encoder, service_encoder, flag_encoder,
        train_data, test_data
    )

(
    model, X_test, y_test, accuracy, importance,
    protocol_encoder, service_encoder, flag_encoder,
    train_data, test_data
) = train_model()

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🛡️ Network Intrusion")
    st.caption("Machine Learning Prediction System")
    st.divider()

    st.markdown("### Model")
    st.write("Random Forest Classifier")

    st.markdown("### Dataset")
    st.write(f"{len(train_data):,} training records")
    st.write(f"{len(test_data):,} testing records")

    st.markdown("### Input Features")
    st.write(f"{X_test.shape[1]} network features")

    st.divider()
    st.success("Model Status: Ready")

# ---------- Hero ----------
st.markdown("""
<div class="hero">
    <h1>🛡️ Network Intrusion Detection</h1>
    <p>Detect whether a network connection is NORMAL or an ATTACK using a Random Forest model.</p>
</div>
""", unsafe_allow_html=True)

# ---------- Metrics ----------
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Dataset Records", f"{len(train_data) + len(test_data):,}")

with c2:
    st.metric("Input Features", X_test.shape[1])

with c3:
    st.metric("Model", "Random Forest")

with c4:
    st.metric("Accuracy", f"{accuracy * 100:.2f}%")

st.divider()

# ---------- Prediction ----------
st.markdown("## 🔎 Analyze Network Traffic")
st.caption("Select a test record from the supplied KDD test dataset.")

record_number = st.number_input(
    "Network Record Number",
    min_value=0,
    max_value=len(X_test) - 1,
    value=0,
    step=1
)

sample = X_test.iloc[[record_number]]

st.markdown("### Network Traffic Features")
st.dataframe(
    sample.T.rename(columns={record_number: "Value"}),
    use_container_width=True
)

if st.button("🔍 Detect Intrusion", use_container_width=True, type="primary"):
    prediction = model.predict(sample)
    probability = model.predict_proba(sample)[0]
    actual = y_test.iloc[record_number]

    predicted_attack = int(prediction[0])
    actual_attack = int(actual)

    if predicted_attack == 0:
        st.markdown("""
        <div class="result-normal">
            <h2>✅ NORMAL TRAFFIC</h2>
            <p>The model classified this network record as normal.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="result-attack">
            <h2>🚨 ATTACK DETECTED</h2>
            <p>The model classified this network record as an attack.</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    p1, p2, p3 = st.columns(3)

    with p1:
        st.metric("Normal Probability", f"{probability[0] * 100:.2f}%")

    with p2:
        st.metric("Attack Probability", f"{probability[1] * 100:.2f}%")

    with p3:
        actual_text = "ATTACK" if actual_attack else "NORMAL"
        st.metric("Actual Class", actual_text)

    st.progress(float(probability[1]), text="Attack probability")

# ---------- Model Information ----------
st.divider()
st.markdown("## 📊 Model Information")

m1, m2 = st.columns(2)

with m1:
    st.markdown("### Feature Importance")
    st.dataframe(
        importance.head(15),
        use_container_width=True,
        hide_index=True
    )

with m2:
    st.markdown("### Classification Performance")
    predictions = model.predict(X_test)
    cm = confusion_matrix(y_test, predictions)

    st.write("Confusion Matrix")
    st.dataframe(
        pd.DataFrame(
            cm,
            index=["Actual Normal", "Actual Attack"],
            columns=["Predicted Normal", "Predicted Attack"]
        ),
        use_container_width=True
    )

    report = classification_report(
        y_test,
        predictions,
        target_names=["Normal", "Attack"],
        output_dict=True
    )
    st.dataframe(
        pd.DataFrame(report).transpose().round(3),
        use_container_width=True
    )

# ---------- Dataset Preview ----------
st.divider()
st.markdown("## 📁 Dataset Preview")
st.dataframe(
    train_data.head(10),
    use_container_width=True
)
