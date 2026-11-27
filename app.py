import streamlit as st
import re
import numpy as np
import torch
import joblib
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

st.set_page_config(page_title="AI SMS Spam Guard", page_icon="🛡️", layout="centered")

# Load Models on Startup
@st.cache_resource
def load_all_models():
    # Load Vectorizer and Classic ML
    vectorizer = joblib.load('saved_models/vectorizer.joblib')
    ml_models = joblib.load('saved_models/classic_ml_models.joblib')
    
    # Load DistilBERT
    tokenizer = DistilBertTokenizerFast.from_pretrained('saved_models/distilbert_model')
    bert_model = DistilBertForSequenceClassification.from_pretrained('saved_models/distilbert_model')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    bert_model.to(device)
    
    return vectorizer, ml_models, tokenizer, bert_model, device

try:
    vectorizer, ml_models, tokenizer, bert_model, device = load_all_models()
    st.success("🎉 Models loaded successfully! System ready.")
except Exception as e:
    st.error(f"Error loading models. Please make sure the 'saved_models/' folder is present. Error: {e}")
    st.stop()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def get_risk_level(score):
    if score < 25:
        return "✅ Safe", "green"
    elif score < 50:
        return "🟡 Low Risk", "blue"
    elif score < 75:
        return "🟠 Suspicious", "orange"
    else:
        return "🔴 High Risk Spam", "red"

# App UI
st.title("🛡️ AI SMS Spam Guard")
st.markdown("An advanced system combining **Ensemble Machine Learning** and **DistilBERT Deep Learning** to detect fraudulent and spam messages.")

user_input = st.text_area("Enter SMS text to analyze:", height=150, placeholder="Type or paste your text here...")

if st.button("Run Fraud Analysis", type="primary"):
    if not user_input.strip():
        st.warning("Please enter a valid message.")
    else:
        with st.spinner("Analyzing signals..."):
            # 1. Classic ML predictions
            cleaned = clean_text(user_input)
            vector = vectorizer.transform([cleaned])
            
            ml_scores = []
            for name, model_inst in ml_models.items():
                prob = model_inst.predict_proba(vector)[0][1]
                ml_scores.append(prob)
            
            ml_ensemble_score = np.mean(ml_scores) * 100
            
            # 2. Deep Learning BERT predictions
            inputs = tokenizer(user_input, truncation=True, padding='max_length', max_length=128, return_tensors="pt").to(device)
            bert_model.eval()
            with torch.no_grad():
                outputs = bert_model(**inputs)
                probabilities = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
            bert_score = probabilities[1] * 100
            
            # 3. Consensus Meta-Score
            meta_score = (ml_ensemble_score + bert_score) / 2
            risk_label, color = get_risk_level(meta_score)
            
            # Display Verdict
            st.markdown(f"### Verdict: <span style='color:{color}; font-weight:bold'>{risk_label}</span>", unsafe_allow_html=True)
            st.progress(float(meta_score / 100.0))
            st.metric("Combined Spam Probability", f"{meta_score:.2f}%")
            
            # Model breakdowns in expandable panel
            with st.expander("🔍 Technical Model Breakdown"):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Traditional ML Ensemble**")
                    st.write(f"Naive Bayes: {ml_scores[0]*100:.1f}%")
                    st.write(f"Logistic Regression: {ml_scores[1]*100:.1f}%")
                    st.write(f"Random Forest: {ml_scores[2]*100:.1f}%")
                    st.write(f"XGBoost: {ml_scores[3]*100:.1f}%")
                    st.write(f"**Ensemble Average: {ml_ensemble_score:.1f}%**")
                with col2:
                    st.markdown("**Contextual Deep Learning**")
                    st.write(f"DistilBERT Score: {bert_score:.1f}%")
