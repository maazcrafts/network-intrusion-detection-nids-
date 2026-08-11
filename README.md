🛡️ Network Intrusion Detection System

A Streamlit-based Machine Learning Web Application that detects whether a network traffic record is NORMAL or an ATTACK.

Project Type

Machine Learning Web Application

Technology

Python

Pandas

Scikit-learn

Streamlit

PyArrow

Machine Learning Algorithm

Random Forest Classifier with 200 estimators.

Dataset

The project uses:

KDDTrain.parquet

KDDTest.parquet

The supplied program converts the original class field into a binary target:

normal → 0

any other class → 1 (Attack)

Categorical network fields including protocol_type, service, and flag are label encoded.

Output

The application predicts:

NORMAL

ATTACK

It also displays:

Normal probability

Attack probability

Actual class

Model accuracy

Feature importance

Confusion matrix

Classification report

Run

Place these files in the same folder:

network-intrusion-detection.py
KDDTrain.parquet
KDDTest.parquet
requirements-nids.txt

Install:

pip install -r requirements-nids.txt

Run:

streamlit run network-intrusion-detection.py

Workflow

KDD Dataset
    ↓
Data Preprocessing
    ↓
Label Encoding
    ↓
Feature Selection
    ↓
Random Forest Training
    ↓
Network Record Selection
    ↓
NORMAL / ATTACK Prediction
    ↓
Probability + Evaluation

Disclaimer

This is an educational machine-learning project. Its prediction should not be treated as a complete real-world network security system.
