
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from cycler import cycler
from groq import Groq
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# A coordinated chart palette: teal, amber, violet, coral and blue.
plt.rcParams["axes.prop_cycle"] = cycler(color=["#16A6A1", "#E7B65C", "#8067D8", "#E47768", "#5B9BD5"])

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Student Placement AI System",
    page_icon="🎓",
    layout="wide"
)

# =========================================================
# PROFESSIONAL PLACEMENT THEME
# =========================================================

st.markdown("""
<style>
:root {
    --navy: #101B2D;
    --panel: #19283D;
    --teal: #16A6A1;
    --gold: #E7B65C;
    --violet: #8067D8;
    --coral: #E47768;
    --ink: #F4F7FB;
    --muted: #B8C5D6;
}
.stApp {
    background: radial-gradient(circle at 12% 8%, #203650 0, #101B2D 42%, #0B1422 100%);
    color: var(--ink);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #14243A 0%, #0D1727 100%);
    border-right: 1px solid #31445D;
}
.stApp, [data-testid="stMarkdownContainer"] p, label, [data-testid="stCaptionContainer"] {
    color: var(--ink);
}
h1, h2, h3 { color: #F7FAFF !important; letter-spacing: -0.35px; }
h4 { color: #9FE3DD !important; }
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1B3048, #17263A);
    border: 1px solid #38516D;
    border-radius: 16px;
    padding: 16px;
    box-shadow: 0 8px 24px #050B1480;
    animation: riseIn .55s ease both;
}
[data-testid="stMetricLabel"] { color: #B8C5D6 !important; }
[data-testid="stMetricValue"] { color: #F7FAFF !important; }
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(100deg, #137F83, #16A6A1);
    color: #FFFFFF !important;
    border: 1px solid #42C4BA;
    border-radius: 11px;
    font-weight: 650;
    min-height: 2.65rem;
    transition: all .22s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 7px 20px #16A6A155;
    border-color: #8BE2D8;
}
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stChatInput"] textarea {
    background: #17283D;
    color: #F4F7FB;
    border-radius: 9px;
}
[data-testid="stDataFrame"] { border: 1px solid #38516D; border-radius: 12px; }
[data-testid="stChatMessage"] { background: #17283D; border: 1px solid #344A63; border-radius: 14px; }
[data-testid="stAlert"] { border-radius: 12px; }
hr { border-color: #344A63; }
section.main > div { animation: riseIn .5s ease both; }
@keyframes riseIn {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}
.hero-panel {
