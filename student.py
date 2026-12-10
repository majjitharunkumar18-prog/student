
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from groq import Groq
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Student Placement AI System",
    page_icon="🎓",
    layout="wide"
)

# =========================================================
# DARK PREMIUM THEME + ANIMATIONS
# =========================================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080d1a, #111b30);
    color: #ffffff;
}

[data-testid="stSidebar"] {
    background: #101a2b;
}

h1, h2, h3, h4, p, label, span {
    color: #ffffff !important;
}

.stButton > button {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
    transition: 0.3s ease;
}

.stButton > button:hover {
    transform: translateY(-3px);
    box-shadow: 0 5px 20px #2563eb66;
}

[data-testid="stMetric"] {
    background: #17243a;
    padding: 18px;
    border: 1px solid #334766;
    border-radius: 14px;
    animation: fadeIn 0.8s ease;
}

[data-testid="stDataFrame"] {
    border: 1px solid #334766;
    border-radius: 10px;
}

section.main > div {
    animation: fadeIn 0.7s ease;
}

@keyframes fadeIn {
    from {
        opacity: 0;
        transform: translateY(12px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

hr {
    border-color: #334766;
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
# PLACEMENT PREDICTION
# =========================================================

elif page == "🔮 Placement Prediction":

    st.header("🔮 Student Placement Prediction")

    st.write(
        "Enter student details to predict placement."
    )

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=30,
            value=21
        )

        attendance = st.number_input(
            "Attendance (%)",
            min_value=0.0,
            max_value=100.0,
            value=75.0
        )

        cgpa = st.number_input(
            "CGPA",
            min_value=0.0,
            max_value=10.0,
            value=7.0
        )

        internships = st.number_input(
            "Internships",
            min_value=0,
            max_value=10,
            value=1
        )

    with col2:

        projects = st.number_input(
            "Projects",
            min_value=0,
            max_value=20,
            value=2
        )

        aptitude = st.number_input(
            "Aptitude Score",
            min_value=0.0,
            max_value=100.0,
            value=70.0
        )

        communication = st.number_input(
            "Communication Skills",
            min_value=1.0,
            max_value=10.0,
            value=7.0
        )

        technical = st.number_input(
            "Technical Skills",
            min_value=1.0,
            max_value=10.0,
            value=7.0
        )

    model_choice = st.selectbox(
        "Select ML Model",
        list(models.keys())
    )

    input_data = pd.DataFrame({
        "Age": [age],
        "Attendance": [attendance],
        "CGPA": [cgpa],
        "Internships": [internships],
        "Projects": [projects],
        "Aptitude_Score": [aptitude],
        "Communication_Skills": [communication],
        "Technical_Skills": [technical]
    })

    if st.button("🔮 Predict Placement"):

        model = models[model_choice]

        prediction = int(
            model.predict(input_data)[0]
        )

        probabilities = model.predict_proba(input_data)[0]

        class_index = list(model.classes_).index(1)

        placement_probability = (
            probabilities[class_index] * 100
        )

        st.divider()

        st.subheader("📋 Prediction Result")

        if prediction == 1:
            st.success("🎉 Predicted Result: PLACED")
        else:
            st.error("❌ Predicted Result: NOT PLACED")

        st.metric(
            "Model Placement Probability",
            f"{placement_probability:.2f}%"
        )

        st.caption(
            "This is a model estimate based on the uploaded dataset, "
            "not a guarantee of actual placement."
        )

        # PERSONALIZED SUGGESTIONS

        st.subheader("💡 Improvement Suggestions")

        suggestions = []

        if attendance < 75:
            suggestions.append("Improve attendance and maintain regular participation.")

        if cgpa < 7:
            suggestions.append("Focus on academic subjects and improve CGPA.")

        if internships == 0:
            suggestions.append("Try to gain practical experience through training or internships.")

        if projects < 2:
            suggestions.append("Build practical projects and explain them clearly.")

        if aptitude < 70:
            suggestions.append("Practice quantitative aptitude and logical reasoning.")

        if communication < 7:
            suggestions.append("Practice communication and mock interviews.")

        if technical < 7:
            suggestions.append("Improve Python, SQL and technical fundamentals.")

        if suggestions:
            for item in suggestions:
                st.warning(item)
        else:
            st.success("No major improvement area detected by these simple rules.")

        st.subheader("🚀 Preparation Plan")

        st.write("1. Practice aptitude regularly.")
        st.write("2. Improve Python and SQL skills.")
        st.write("3. Build practical projects.")
        st.write("4. Prepare for technical interviews.")
        st.write("5. Practice HR interview questions.")

        result = {
            "Age": age,
            "Attendance": attendance,
            "CGPA": cgpa,
            "Internships": internships,
            "Projects": projects,
            "Aptitude": aptitude,
            "Communication": communication,
            "Technical": technical,
            "Model": model_choice,
            "Prediction": (
                "Placed" if prediction == 1 else "Not Placed"
            ),
            "Probability": round(
                placement_probability,
                2
            )
        }

        st.session_state.history.append(result)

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

    st.write(
        "Your personal AI Project Mentor for placement, "
        "programming, machine learning and career guidance."
    )

    st.info(
        "AI Career Assistant is connected through the Groq cloud API. "
        "Keep your API key in Streamlit Secrets, never in GitHub code."
    )

    mode = st.selectbox(
        "Choose Assistant Mode",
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
Scikit-learn, Groq API and Llama models.
"""

    st.divider()

    # QUICK QUESTIONS

    st.subheader("💡 Quick Questions")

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

- Use simple English.
- Use clear headings and bullet points.
- Explain step by step.
- Give examples.
- Teach the student.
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
                        model="llama-3.3-70b-versatile",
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
