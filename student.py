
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
    padding: 24px 26px; border-radius: 18px;
    background: linear-gradient(115deg, #17334A, #1A3440 55%, #29294A);
    border: 1px solid #3C6274; margin: 8px 0 22px 0;
}
.hero-kicker { color: #8DE0D7; font-size: 12px; font-weight: 800; letter-spacing: 2px; }
.hero-title { color: #FFFFFF; font-size: 27px; font-weight: 800; margin: 5px 0; }
.hero-copy { color: #CFDAE8; font-size: 14px; }
.plan-card {
    background: #17283D; border: 1px solid #3A526C;
    border-left: 4px solid #16A6A1; border-radius: 12px;
    padding: 14px 16px; margin: 9px 0;
}
.result-card {
    background: linear-gradient(120deg, #173B3C, #1A3045);
    border: 1px solid #3D9E91; border-radius: 16px;
    padding: 20px; margin: 12px 0;
}
.assistant-hero {
    background: linear-gradient(115deg, #202D50, #173E4B 65%, #3A2E55);
    border: 1px solid #536B91; border-radius: 18px;
    padding: 22px; margin-bottom: 18px;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# HEADER
# =========================================================

st.title("🎓 Student Placement Analytics & AI Prediction System")

st.write(
    "An intelligent platform for student data analysis, "
    "placement prediction and AI-powered career guidance."
)

st.markdown("""
<div class="hero-panel">
  <div class="hero-kicker">STUDENT SUCCESS • DATA • AI</div>
  <div class="hero-title">Build skills. Track progress. Get placement-ready.</div>
  <div class="hero-copy">Explore student insights, test machine-learning predictions and create a practical preparation plan.</div>
</div>
""", unsafe_allow_html=True)

st.divider()

# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

pages = [
    "🏠 Dashboard",
    "📂 Dataset",
    "📊 Data Analysis",
    "🔮 Placement Prediction",
    "🤖 Model Comparison",
    "🔍 Feature Importance",
    "📋 Prediction History",
    "🤖 AI Career Assistant",
    "📈 Power BI Dashboard"
]

st.sidebar.title("🎓 Placement AI")
st.sidebar.write("Navigation")

page = st.sidebar.radio(
    "Select Module",
    pages
)

st.sidebar.divider()

# =========================================================
# LOAD DATASET
# =========================================================

st.sidebar.subheader("📁 Dataset Upload")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel",
    type=["csv", "xlsx"]
)

default_file = (
    Path(__file__).parent /
    "student_placement_1000_rows.csv"
)

try:
    if uploaded_file is not None:

        if uploaded_file.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

    else:
        df = pd.read_csv(default_file)

except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()

# =========================================================
# DATA CLEANING
# =========================================================

features = [
    "Age",
    "Attendance",
    "CGPA",
    "Internships",
    "Projects",
    "Aptitude_Score",
    "Communication_Skills",
    "Technical_Skills"
]

required_columns = features + ["Placement"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(
        f"Missing required columns: {missing_columns}"
    )
    st.stop()

for col in features:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

if df["Placement"].dtype == "object":

    df["Placement"] = (
        df["Placement"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "placed": 1,
            "not placed": 0,
            "yes": 1,
            "no": 0,
            "1": 1,
            "0": 0
        })
    )

df["Placement"] = pd.to_numeric(
    df["Placement"],
    errors="coerce"
)

df = df.dropna(
    subset=required_columns
).copy()

df["Placement"] = df["Placement"].astype(int)

if not set(df["Placement"].unique()).issubset({0, 1}):
    st.error("Placement must contain only 0 and 1.")
    st.stop()

if len(df) < 10 or df["Placement"].nunique() < 2:
    st.error(
        "Dataset needs at least 10 valid rows and both placement classes."
    )
    st.stop()

# =========================================================
# MACHINE LEARNING
# =========================================================

X = df[features]
y = df["Placement"]

try:
    x_train, x_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
except ValueError:
    x_train, x_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

model_predictions = {}
model_results_list = []

for name, model in models.items():

    model.fit(x_train, y_train)

    prediction = model.predict(x_test)

    model_predictions[name] = prediction

    accuracy = accuracy_score(
        y_test,
        prediction
    ) * 100

    model_results_list.append({
        "Model": name,
        "Accuracy": round(accuracy, 2)
    })

model_results = pd.DataFrame(model_results_list)

# =========================================================
# SESSION STATE
# =========================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "career_messages" not in st.session_state:
    st.session_state.career_messages = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

if "prediction_run_id" not in st.session_state:
    st.session_state.prediction_run_id = 0

# =========================================================
# DASHBOARD
# =========================================================

if page == "🏠 Dashboard":

    st.header("📊 Placement Dashboard")

    total_students = len(df)

    placed_students = int(
        (df["Placement"] == 1).sum()
    )

    not_placed_students = int(
        (df["Placement"] == 0).sum()
    )

    placement_percentage = (
        placed_students / total_students
    ) * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("👨‍🎓 Total Students", total_students)

    c2.metric("🎉 Placed Students", placed_students)

    c3.metric("❌ Not Placed", not_placed_students)

    c4.metric(
        "📈 Placement %",
        f"{placement_percentage:.2f}%"
    )

    st.divider()

    st.subheader("📊 Student Placement Distribution")

    fig, ax = plt.subplots()

    ax.bar(
        ["Not Placed", "Placed"],
        [not_placed_students, placed_students]
    )

    ax.set_ylabel("Number of Students")
    ax.set_title("Placement Distribution")

    fig.patch.set_facecolor("#17243a")
    ax.set_facecolor("#17243a")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("🏆 Machine Learning Performance")

    st.dataframe(
        model_results,
        use_container_width=True
    )

# =========================================================
# DATASET
# =========================================================

elif page == "📂 Dataset":

    st.header("📂 Student Dataset")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Rows", len(df))
    c2.metric("Total Columns", len(df.columns))
    c3.metric("Duplicate Rows", int(df.duplicated().sum()))

    st.subheader("Dataset Preview")

    st.dataframe(
        df,
        use_container_width=True
    )

    st.subheader("Missing Values")

    missing_data = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": [
            int(df[col].isnull().sum())
            for col in df.columns
        ]
    })

    st.dataframe(
        missing_data,
        use_container_width=True
    )

    st.subheader("Dataset Statistics")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

# =========================================================
# DATA ANALYSIS
# =========================================================

elif page == "📊 Data Analysis":

    st.header("📊 Student Data Analysis")

    st.subheader("CGPA vs Placement")

    fig, ax = plt.subplots()

    df.boxplot(
        column="CGPA",
        by="Placement",
        ax=ax
    )

    ax.set_title("CGPA Distribution by Placement")
    ax.set_xlabel("Placement")
    ax.set_ylabel("CGPA")

    plt.suptitle("")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Attendance vs Placement")

    attendance = df.groupby(
        "Placement"
    )["Attendance"].mean()

    fig, ax = plt.subplots()

    attendance.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Average Attendance")
    ax.set_ylabel("Attendance")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Internships vs Students")

    internships = df.groupby(
        "Internships"
    ).size()

    fig, ax = plt.subplots()

    internships.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Students by Internship Count")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Projects vs Students")

    projects = df.groupby(
        "Projects"
    ).size()

    fig, ax = plt.subplots()

    projects.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Students by Project Count")

    st.pyplot(fig)
    plt.close(fig)

# =========================================================
# PLACEMENT PREDICTION + PERSONALIZED PREPARATION PLAN
# =========================================================

elif page == "🔮 Placement Prediction":

    st.header("🔮 Student Placement Prediction")
    st.markdown("""
    <div class="hero-panel">
      <div class="hero-kicker">PERSONALIZED STUDENT CHECK</div>
      <div class="hero-title">Your placement readiness snapshot</div>
      <div class="hero-copy">Enter the student's academic and skill details. The selected model will estimate the placement outcome and suggest focused next steps.</div>
    </div>
    """, unsafe_allow_html=True)

    with st.form("placement_prediction_form"):
        st.subheader("1. Academic profile")
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", min_value=18, max_value=30, value=21)
            cgpa = st.number_input("CGPA (out of 10)", min_value=0.0, max_value=10.0, value=7.0, step=0.1)
            attendance = st.slider("Attendance (%)", min_value=0, max_value=100, value=75)
            internships = st.number_input("Internships / Training", min_value=0, max_value=10, value=1)
        with col2:
            projects = st.number_input("Completed Projects", min_value=0, max_value=20, value=2)
            aptitude = st.slider("Aptitude Score (%)", min_value=0, max_value=100, value=70)
            communication = st.slider("Communication Skills (1-10)", min_value=1, max_value=10, value=7)
            technical = st.slider("Technical Skills (1-10)", min_value=1, max_value=10, value=7)

        st.subheader("2. Prediction settings")
        model_choice = st.selectbox("Choose prediction model", list(models.keys()))
        submitted = st.form_submit_button("✨ Analyze Placement Readiness", use_container_width=True)

    if submitted:
        input_data = pd.DataFrame({
            "Age": [age], "Attendance": [attendance], "CGPA": [cgpa],
            "Internships": [internships], "Projects": [projects],
            "Aptitude_Score": [aptitude],
            "Communication_Skills": [communication],
            "Technical_Skills": [technical]
        })
        selected_model = models[model_choice]
        prediction = int(selected_model.predict(input_data)[0])
        probabilities = selected_model.predict_proba(input_data)[0]
        class_index = list(selected_model.classes_).index(1)
        placement_probability = float(probabilities[class_index] * 100)

        # Build recommendations from the student's entered values.
        plan = []
        if cgpa < 7.0:
            plan.append(("Academic improvement", "Revise core subjects for 30–45 minutes daily and clear difficult topics with faculty."))
        if attendance < 75:
            plan.append(("Attendance consistency", "Set a weekly attendance target and attend labs, tutorials and placement sessions regularly."))
        if internships < 1:
            plan.append(("Practical experience", "Complete a guided internship, industrial training task or a small real-world assignment."))
        if projects < 2:
            plan.append(("Project portfolio", "Build at least one end-to-end project, upload it to GitHub and prepare a clear 2-minute explanation."))
        if aptitude < 70:
            plan.append(("Aptitude practice", "Practice 15–20 questions each day covering percentages, ratios, averages, reasoning and time-work."))
        if communication < 7:
            plan.append(("Communication", "Speak for 5 minutes daily about your project, record yourself and practice common HR questions."))
        if technical < 7:
            plan.append(("Technical skills", "Revise Python, SQL, DBMS and your branch fundamentals; solve small coding and query exercises."))
        if not plan:
            plan.append(("Interview readiness", "Maintain your current routine. Practice mock interviews, revise project concepts and keep your resume updated."))
        plan.extend([
            ("Resume and GitHub", "Keep your resume concise, add measurable project outcomes and make sure your GitHub repositories have clear READMEs."),
            ("Mock interview", "Complete one technical mock interview and one HR mock interview every week; review the questions you could not answer.")
        ])

        st.session_state.prediction_run_id += 1
        st.session_state.last_prediction = {
            "prediction": prediction,
            "probability": placement_probability,
            "model": model_choice,
            "plan": plan,
            "inputs": {"Age": age, "Attendance": attendance, "CGPA": cgpa,
                       "Internships": internships, "Projects": projects,
                       "Aptitude": aptitude, "Communication": communication,
                       "Technical": technical}
        }
        st.session_state.history.append({
            "Age": age, "Attendance": attendance, "CGPA": cgpa,
            "Internships": internships, "Projects": projects,
            "Aptitude": aptitude, "Communication": communication,
            "Technical": technical, "Model": model_choice,
            "Prediction": "Placed" if prediction == 1 else "Not Placed",
            "Probability": round(placement_probability, 2)
        })
        if prediction == 1:
            st.balloons()

    result = st.session_state.last_prediction
    if result is not None:
        st.divider()
        st.subheader("3. Prediction result")
        if result["prediction"] == 1:
            st.markdown("""
            <div class="result-card">
              <div style="font-size:13px;letter-spacing:1.5px;color:#A8E8D9;font-weight:800;">POSITIVE MODEL PREDICTION</div>
              <div style="font-size:28px;font-weight:850;color:#FFFFFF;margin:5px 0;">🎉 Congratulations!</div>
              <div style="color:#D9F2EC;">The model predicts that this student is likely to be placed. Keep preparing and make the most of every opportunity!</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.warning("🌱 The model predicts: NOT PLACED at this time. This is a learning signal, not a final judgement. Follow the preparation plan below and keep improving step by step.")

        r1, r2, r3 = st.columns(3)
        r1.metric("Model estimate", f"{result['probability']:.1f}%")
        r2.metric("Selected model", result["model"])
        r3.metric("Suggested actions", len(result["plan"]))
        st.caption("The percentage is the selected model's estimated probability based on the training dataset. It is not a guarantee of real-world placement.")

        st.subheader("4. Personalized placement preparation plan")
        st.write("Tick each action after completing it. This checklist is a guide; actual hiring decisions depend on many factors.")
        for index, (heading, detail) in enumerate(result["plan"]):
            with st.container(border=True):
                st.checkbox(f"{heading} — {detail}", key=f"plan_{st.session_state.prediction_run_id}_{index}")

        with st.expander("View submitted student profile"):
            st.dataframe(pd.DataFrame([result["inputs"]]), use_container_width=True)

        if st.button("Clear current result", key="clear_current_prediction"):
            st.session_state.last_prediction = None
            st.rerun()
    else:
        st.info("Complete the form and select **Analyze Placement Readiness** to see the result and preparation plan.")

# =========================================================
# MODEL COMPARISON
# =========================================================

elif page == "🤖 Model Comparison":

    st.header("🤖 Machine Learning Model Comparison")

    st.dataframe(
        model_results,
        use_container_width=True
    )

    st.subheader("Model Accuracy Comparison")

    fig, ax = plt.subplots()

    ax.bar(
        model_results["Model"],
        model_results["Accuracy"]
    )

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Model Accuracy")

    plt.xticks(rotation=15)

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Confusion Matrix")

    selected_model = st.selectbox(
        "Select Model",
        list(models.keys())
    )

    cm = confusion_matrix(
        y_test,
        model_predictions[selected_model],
        labels=[0, 1]
    )

    st.dataframe(
        pd.DataFrame(
            cm,
            index=["Actual Not Placed", "Actual Placed"],
            columns=["Predicted Not Placed", "Predicted Placed"]
        )
    )

# =========================================================
# FEATURE IMPORTANCE
# =========================================================

elif page == "🔍 Feature Importance":

    st.header("🔍 Placement Feature Importance")

    importance = models[
        "Random Forest"
    ].feature_importances_

    importance_data = pd.DataFrame({
        "Feature": features,
        "Importance": importance
    }).sort_values(
        "Importance",
        ascending=False
    )

    st.dataframe(
        importance_data,
        use_container_width=True
    )

    fig, ax = plt.subplots()

    ax.barh(
        importance_data["Feature"],
        importance_data["Importance"]
    )

    ax.set_title("Random Forest Feature Importance")
    ax.invert_yaxis()

    st.pyplot(fig)
    plt.close(fig)

# =========================================================
# PREDICTION HISTORY
# =========================================================

elif page == "📋 Prediction History":

    st.header("📋 Prediction History")

    if not st.session_state.history:

        st.info("No predictions available yet.")

    else:

        history_data = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_data,
            use_container_width=True
        )

        csv_data = history_data.to_csv(
            index=False
        )

        st.download_button(
            "📥 Download Prediction History",
            csv_data,
            "student_prediction_history.csv",
            "text/csv"
        )

        if st.button("🗑️ Clear History"):

            st.session_state.history = []

            st.rerun()

# =========================================================
# AI CAREER ASSISTANT - AI PROJECT MENTOR
# =========================================================

elif page == "🤖 AI Career Assistant":

    st.header("🤖 AI Career Assistant")

    st.markdown("""
    <div class="assistant-hero">
      <div class="hero-kicker">YOUR AI PROJECT MENTOR</div>
      <div class="hero-title">Ask. Learn. Prepare. Improve.</div>
      <div class="hero-copy">Get step-by-step help with this project, machine learning, data analysis, interviews and career preparation.</div>
    </div>
    """, unsafe_allow_html=True)

    st.info("Connected through Groq API. Your API key stays in Streamlit Cloud Secrets; never paste it into public code or chat.")

    mode = st.selectbox(
        "Choose your mentor mode",
        [
            "Project Guide",
            "Code Explanation",
            "Machine Learning Guide",
            "Data Analysis Guide",
            "Project Improvement",
            "Viva Preparation",
            "Career Guidance"
        ]
    )

    # PROJECT CONTEXT

    project_context = f"""
PROJECT:
Student Placement Analytics & AI Prediction System

PROJECT MODULES:
Dashboard, Dataset, Data Analysis, Placement Prediction,
Model Comparison, Feature Importance, Prediction History,
AI Career Assistant and Power BI Dashboard.

DATASET FEATURES:
{features}

DATASET SHAPE:
{df.shape}

TARGET:
Placement: 1 = Placed, 0 = Not Placed

MACHINE LEARNING MODELS:
Logistic Regression, Decision Tree, Random Forest.

MODEL RESULTS:
{model_results.to_string(index=False)}

TECHNOLOGIES:
Python, Streamlit, Pandas, Matplotlib,
Scikit-learn, Groq API and GPT-OSS-120B.
"""

    st.divider()

    # QUICK QUESTIONS

    st.subheader("💡 Start with a question")
    st.caption("Choose a suggested prompt or type your own question below.")

    quick_questions = [
        "Explain my complete project step by step.",
        "Explain how placement prediction works.",
        "Explain all three ML algorithms.",
        "Explain my dataset features.",
        "How can I improve this project?",
        "Prepare important project viva questions."
    ]

    selected_question = None

    cols = st.columns(2)

    for i, item in enumerate(quick_questions):

        with cols[i % 2]:

            if st.button(
                item,
                key=f"quick_question_{i}"
            ):
                selected_question = item

    st.divider()

    # DISPLAY CHAT HISTORY

    for message in st.session_state.career_messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # CHAT INPUT

    question = st.chat_input(
        "Ask your AI Project Mentor..."
    )

    if selected_question:
        question = selected_question

    # AI RESPONSE

    if question:

        st.session_state.career_messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        system_prompt = f"""
You are an expert AI Project Mentor and Career Guide.

PROJECT INFORMATION:
{project_context}

SELECTED MODE:
{mode}

YOUR RESPONSIBILITIES:

1. Explain all project modules.
2. Explain Python and Streamlit concepts.
3. Explain Machine Learning algorithms.
4. Explain dataset cleaning and analysis.
5. Explain model accuracy and confusion matrix.
6. Suggest practical project improvements.
7. Help understand programming errors.
8. Prepare project documentation.
9. Prepare viva questions and answers.
10. Provide career guidance.

ANSWER RULES:

- Use simple, student-friendly English.
- Use clear headings, short paragraphs and bullet points.
- Explain step by step and define difficult terms.
- Give practical examples related to this placement project.
- When useful, give a small action checklist or short code example.
- Be encouraging, accurate and specific.
- Do not invent project results.
- Use the supplied project information.
- Clearly mention when information is unavailable.
"""

        messages = [
            {
                "role": "system",
                "content": system_prompt
            }
        ]

        messages.extend(
            st.session_state.career_messages[-12:]
        )

        try:

            with st.chat_message("assistant"):

                with st.spinner("AI Mentor is thinking..."):

                    if "GROQ_API_KEY" not in st.secrets:
                        raise RuntimeError(
                            "GROQ_API_KEY is missing. Add it in "
                            "Streamlit Cloud → App settings → Secrets."
                        )

                    client = Groq(
                        api_key=st.secrets["GROQ_API_KEY"]
                    )

                    response = client.chat.completions.create(
                        model="openai/gpt-oss-120b",
                        messages=messages,
                        temperature=0.7,
                        max_tokens=1500
                    )

                    answer = response.choices[0].message.content

                    st.markdown(answer)

            st.session_state.career_messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as e:

            st.error(f"AI Assistant Error: {e}")
            st.info(
                "Check that GROQ_API_KEY is configured in Streamlit Secrets, "
                "the groq package is installed, and the API key is valid."
            )

    if st.button("🗑️ Clear AI Conversation"):

        st.session_state.career_messages = []

        st.rerun()

# =========================================================
# POWER BI DASHBOARD
# =========================================================

elif page == "📈 Power BI Dashboard":

    st.header("📈 Power BI Dashboard")

    st.write(
        "Connect your published Power BI report."
    )

    powerbi_url = st.text_input(
        "Power BI Embed URL"
    )

    if powerbi_url:

        if powerbi_url.startswith("https://"):

            st.components.v1.iframe(
                powerbi_url,
                height=700,
                scrolling=True
            )

        else:
            st.error("Please enter a valid HTTPS URL.")

    else:
        st.info("Enter your Power BI dashboard embed URL.")

# =========================================================
# FOOTER
# =========================================================

st.sidebar.divider()

st.sidebar.write("🎓 Student Placement AI System")

st.sidebar.caption(
    "Machine Learning | Data Analytics | AI Career Mentor"
)

st.caption(
    "Student Placement Analytics & AI Prediction System"
)
