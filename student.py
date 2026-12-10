import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import requests
from pathlib import Path
import html
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix   


# PAGE CONFIGURATION

st.set_page_config(
    page_title="Student Placement AI System",
    page_icon="🎓",
    layout="wide"
)


# PREMIUM PROFESSIONAL THEME
st.markdown("""
<style>
:root {
    --navy: #101827;
    --panel: #182438;
    --panel2: #202f46;
    --teal: #20C7B5;
    --coral: #FF8066;
    --gold: #F4C95D;
    --text: #F3F6FC;
    --muted: #B8C4D8;
}
.stApp {
    background: linear-gradient(135deg, #0B1220 0%, #14243A 55%, #172D3B 100%);
    color: var(--text);
}
[data-testid="stHeader"] { background: rgba(11,18,32,0.92); }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111D30 0%, #172B40 100%);
    border-right: 1px solid rgba(32,199,181,0.25);
}
h1, h2, h3, h4, h5, h6 { color: #F7FAFF !important; }
p, label, span, div { color: inherit; }
.stMarkdown, [data-testid="stCaptionContainer"] { color: #D5DEEC; }
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1B2A40, #24364E);
    border: 1px solid rgba(32,199,181,0.25);
    padding: 16px;
    border-radius: 14px;
}
[data-testid="stMetricLabel"] { color: #B8C4D8 !important; }
[data-testid="stMetricValue"] { color: #20C7B5 !important; }
div.stButton > button, div.stDownloadButton > button {
    background: linear-gradient(90deg, #20C7B5, #159DAD);
    color: #071522 !important;
    border: 0;
    border-radius: 10px;
    font-weight: 700;
    padding: 0.55rem 1rem;
    transition: 0.2s ease;
}
div.stButton > button:hover, div.stDownloadButton > button:hover {
    background: linear-gradient(90deg, #F4C95D, #FF8066);
    color: #101827 !important;
    border: 0;
}
[data-baseweb="select"] > div, [data-baseweb="input"] > div,
[data-baseweb="textarea"] > div {
    background-color: #202F46;
    color: #F3F6FC;
    border-color: #52647C;
    border-radius: 9px;
}
input, textarea { color: #F3F6FC !important; }
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid rgba(32,199,181,0.22);
    border-radius: 12px;
    overflow: hidden;
}
hr { border-color: rgba(184,196,216,0.2); }
.stAlert { border-radius: 12px; }
div[data-testid="stProgress"] > div > div { background-color: #20C7B5; }
.small-note { color: #B8C4D8; font-size: 0.9rem; }
.hero-card {
    background: linear-gradient(120deg, #1D344B, #203B4B);
    border: 1px solid rgba(32,199,181,0.35);
    padding: 22px 24px;
    border-radius: 18px;
    margin: 8px 0 22px 0;
}
.result-card {
    background: linear-gradient(120deg, #183C3A, #1B3448);
    border: 1px solid #20C7B5;
    border-radius: 18px;
    padding: 22px;
    margin: 12px 0;
}
.plan-card {
    background: #1B2A40;
    border-left: 5px solid #F4C95D;
    padding: 14px 18px;
    border-radius: 10px;
    margin: 9px 0;
}
</style>
""", unsafe_allow_html=True)


# TITLE

st.title("🎓 Student Placement Analytics & AI Prediction System")

st.write(
    "Analyze student data, predict placement and "
    "get career suggestions using AI."
)


# SIDEBAR

st.sidebar.title("📚 Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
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
)



# LOAD DATASET

st.sidebar.subheader("📂 Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel file",
    type=["csv", "xlsx"]
)

default_file = Path(__file__).parent / "student_placement_1000_rows.csv"

try:
    if uploaded_file is not None:

        if uploaded_file.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

    else:
        df = pd.read_csv(default_file)

except Exception as e:
    st.error("Unable to load the dataset.")
    st.error(f"Error: {e}")
    st.stop()


# CHECK REQUIRED COLUMNS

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
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:

    st.error("Some required columns are missing from the dataset.")

    st.write("Missing columns:")
    st.write(missing_columns)

    st.write("Required columns:")
    st.write(required_columns)

    st.stop()


# DATA CLEANING

for column in features:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# Convert Placement into 0 and 1

if df["Placement"].dtype == "object":

    df["Placement"] = (
        df["Placement"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    df["Placement"] = df["Placement"].map({
        "placed": 1,
        "not placed": 0,
        "yes": 1,
        "no": 0,
        "1": 1,
        "0": 0
    })


df["Placement"] = pd.to_numeric(
    df["Placement"],
    errors="coerce"
)

df = df.dropna(
    subset=features + ["Placement"]
).copy()

df["Placement"] = df["Placement"].astype(int)


# Check target values

if not set(df["Placement"].unique()).issubset({0, 1}):

    st.error("Placement column must contain only 0/1, Yes/No or Placed/Not Placed.")
    st.stop()

if len(df) < 10:

    st.error("Dataset has too few valid rows for machine learning.")
    st.stop()

if df["Placement"].nunique() < 2:

    st.error("Placement column must contain both Placed and Not Placed students.")
    st.stop()


# X AND Y

x = df[features]
y = df["Placement"]


# TRAIN TEST SPLIT

try:

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

except ValueError:

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42
    )


# MODELS


logistic_model = LogisticRegression(
    max_iter=1000
)

decision_tree_model = DecisionTreeClassifier(
    random_state=42
)

random_forest_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)



# TRAIN MODELS

logistic_model.fit(
    x_train,
    y_train
)

decision_tree_model.fit(
    x_train,
    y_train
)

random_forest_model.fit(
    x_train,
    y_train
)


# PREDICTIONS


logistic_prediction = logistic_model.predict(x_test)

decision_tree_prediction = decision_tree_model.predict(x_test)

random_forest_prediction = random_forest_model.predict(x_test)


# ACCURACY


logistic_accuracy = accuracy_score(
    y_test,
    logistic_prediction
)

decision_tree_accuracy = accuracy_score(
    y_test,
    decision_tree_prediction
)

random_forest_accuracy = accuracy_score(
    y_test,
    random_forest_prediction
)



# MODEL RESULTS

model_results = pd.DataFrame({

    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ],

    "Accuracy": [
        logistic_accuracy * 100,
        decision_tree_accuracy * 100,
        random_forest_accuracy * 100
    ]

})



# PREDICTION HISTORY


if "history" not in st.session_state:

    st.session_state.history = []



# DASHBOARD


if page == "🏠 Dashboard":

    st.header("🏠 Placement Dashboard")

    total_students = len(df)

    placed_students = (
        df["Placement"] == 1
    ).sum()

    not_placed_students = (
        df["Placement"] == 0
    ).sum()

    placement_percentage = (
        placed_students / total_students
    ) * 100


    col1, col2, col3, col4 = st.columns(4)


    with col1:

        st.metric(
            "👨‍🎓 Total Students",
            total_students
        )


    with col2:

        st.metric(
            "🎉 Placed Students",
            placed_students
        )


    with col3:

        st.metric(
            "❌ Not Placed",
            not_placed_students
        )


    with col4:

        st.metric(
            "📈 Placement %",
            f"{placement_percentage:.2f}%"
        )


    st.divider()

    st.subheader("📊 Placement Distribution")


    placement_count = df[
        "Placement"
    ].value_counts()


    fig, ax = plt.subplots()

    ax.bar(
        ["Not Placed", "Placed"],
        [
            placement_count.get(0, 0),
            placement_count.get(1, 0)
        ]
    )

    ax.set_xlabel("Placement")

    ax.set_ylabel("Number of Students")

    ax.set_title(
        "Student Placement Distribution"
    )

    st.pyplot(fig)

    plt.close(fig)


    st.subheader("🏆 Model Accuracy")

    st.dataframe(
        model_results,
        use_container_width=True
    )



# DATASET


elif page == "📂 Dataset":

    st.header("📂 Student Dataset")

    st.write(
        "Total Rows:",
        len(df)
    )

    st.write(
        "Total Columns:",
        len(df.columns)
    )


    st.dataframe(
        df,
        use_container_width=True
    )


    st.subheader("🔎 Missing Values")

    missing = df.isnull().sum()


    missing_data = pd.DataFrame({

        "Column": missing.index,

        "Missing Values": missing.values

    })


    st.dataframe(
        missing_data,
        use_container_width=True
    )


    st.subheader("🔁 Duplicate Rows")

    duplicates = df.duplicated().sum()

    st.write(
        "Duplicate Rows:",
        duplicates
    )



# DATA ANALYSIS


elif page == "📊 Data Analysis":

    st.header("📊 Student Data Analysis")


    # CGPA

    st.subheader("📈 CGPA vs Placement")

    fig, ax = plt.subplots()

    df.boxplot(
        column="CGPA",
        by="Placement",
        ax=ax
    )

    ax.set_title(
        "CGPA Distribution by Placement"
    )

    ax.set_xlabel("Placement")

    ax.set_ylabel("CGPA")

    plt.suptitle("")

    st.pyplot(fig)

    plt.close(fig)


    # Attendance

    st.subheader(
        "📈 Average Attendance vs Placement"
    )

    attendance = df.groupby(
        "Placement"
    )["Attendance"].mean()


    fig, ax = plt.subplots()

    attendance.plot(
        kind="bar",
        ax=ax
    )

    ax.set_xlabel("Placement")

    ax.set_ylabel(
        "Average Attendance"
    )

    ax.set_title(
        "Average Attendance"
    )

    st.pyplot(fig)

    plt.close(fig)


    # Internships

    st.subheader(
        "📈 Internships vs Students"
    )

    internships = df.groupby(
        "Internships"
    ).size()


    fig, ax = plt.subplots()

    internships.plot(
        kind="bar",
        ax=ax
    )

    ax.set_xlabel(
        "Number of Internships"
    )

    ax.set_ylabel(
        "Number of Students"
    )

    ax.set_title(
        "Students by Internship Count"
    )

    st.pyplot(fig)

    plt.close(fig)


    # Projects

    st.subheader(
        "📈 Projects vs Students"
    )

    projects = df.groupby(
        "Projects"
    ).size()


    fig, ax = plt.subplots()

    projects.plot(
        kind="bar",
        ax=ax
    )

    ax.set_xlabel(
        "Number of Projects"
    )

    ax.set_ylabel(
        "Number of Students"
    )

    ax.set_title(
        "Students by Project Count"
    )

    st.pyplot(fig)

    plt.close(fig)


# PLACEMENT PREDICTION

elif page == "🔮 Placement Prediction":

    st.header("🔮 Student Placement Prediction")
    st.markdown("""
    <div class="hero-card">
      <h3 style="margin:0;color:#20C7B5;">Your career readiness, made actionable.</h3>
      <p style="margin:8px 0 0 0;color:#E1E9F5;">
      Enter your current profile, choose an ML model and get a placement estimate
      with a preparation roadmap based on the areas you can strengthen.
      </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("👤 Student Profile")
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=30, value=21)
        attendance = st.slider("Attendance (%)", 0.0, 100.0, 75.0, 1.0)
        cgpa = st.slider("CGPA", 0.0, 10.0, 7.0, 0.1)
        internships = st.number_input("Completed Internships", 0, 10, 1)

    with col2:
        projects = st.number_input("Completed Projects", 0, 20, 2)
        aptitude = st.slider("Aptitude Score", 0.0, 100.0, 70.0, 1.0)
        communication = st.slider("Communication Skills (1-10)", 1.0, 10.0, 7.0, 0.1)
        technical = st.slider("Technical Skills (1-10)", 1.0, 10.0, 7.0, 0.1)

    role_goal = st.selectbox(
        "Target Career Role",
        ["Data Analyst", "Python Developer", "Data Scientist", "Software Developer",
         "Business Analyst", "General Campus Placement"]
    )
    model_choice = st.selectbox(
        "Choose Prediction Model",
        ["Random Forest", "Logistic Regression", "Decision Tree"],
        index=0
    )

    st.caption("Tip: Use your latest genuine academic and skill information for a more meaningful estimate.")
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

    if st.button("✨ Predict My Placement Readiness", use_container_width=True):
        if model_choice == "Logistic Regression":
            model = logistic_model
        elif model_choice == "Decision Tree":
            model = decision_tree_model
        else:
            model = random_forest_model

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0]
        placement_probability = float(probability[list(model.classes_).index(1)] * 100)

        st.divider()
        st.subheader("📌 Your Prediction Result")
        result_col1, result_col2 = st.columns([1, 1])

        with result_col1:
            st.metric("Estimated Placement Probability", f"{placement_probability:.1f}%")
            st.progress(max(0.0, min(1.0, placement_probability / 100)))
        with result_col2:
            st.metric("Selected ML Model", model_choice)
            st.metric("Target Role", role_goal)

        if prediction == 1:
            st.markdown(f"""
            <div class="result-card">
              <h2 style="color:#20C7B5;margin:0;">🎉 Congratulations!</h2>
              <h3 style="color:#F7FAFF;margin:8px 0;">Your profile is predicted as PLACEMENT-READY.</h3>
              <p style="color:#E1E9F5;margin:0;">
              Keep building your skills, stay consistent and prepare confidently for your
              {role_goal} opportunities. This is an encouraging model result—not a job guarantee.
              </p>
            </div>
            """, unsafe_allow_html=True)
            st.balloons()
            st.success("Great progress! Keep your preparation consistent. 🚀")
        else:
            st.warning(
                "Your current profile is predicted as NOT YET PLACEMENT-READY. "
                "This is not a final judgement—use the improvement plan below as your next step."
            )

        # Identify strengths and personalized improvement actions
        suggestions = []
        strengths = []

        if attendance < 75:
            suggestions.append(("Attendance", "Work towards consistent class attendance and aim for 75% or above."))
        else:
            strengths.append("Attendance is at a healthy level.")

        if cgpa < 7:
            suggestions.append(("CGPA", "Revise core subjects weekly, clear pending topics and solve previous question papers."))
        elif cgpa < 8:
            suggestions.append(("CGPA", "Your CGPA is progressing. Keep improving subject fundamentals and semester performance."))
        else:
            strengths.append("Your CGPA is a strong point.")

        if internships == 0:
            suggestions.append(("Practical Exposure", "Look for a genuine internship, industrial training or a supervised practical assignment."))
        elif internships == 1:
            suggestions.append(("Practical Exposure", "Document what you learned during training and try to gain more hands-on exposure."))
        else:
            strengths.append("You have internship or training exposure.")

        if projects < 2:
            suggestions.append(("Projects", "Complete at least two end-to-end projects and explain the problem, process and result."))
        elif projects < 4:
            suggestions.append(("Projects", "Improve your existing projects with clean documentation, GitHub and a clear demo."))
        else:
            strengths.append("You have a useful project portfolio.")

        if aptitude < 70:
            suggestions.append(("Aptitude", "Practice quantitative aptitude, logical reasoning and verbal ability for 25–30 minutes daily."))
        elif aptitude < 80:
            suggestions.append(("Aptitude", "Continue timed aptitude practice and review the questions you get wrong."))
        else:
            strengths.append("Your aptitude score is a positive indicator.")

        if communication < 7:
            suggestions.append(("Communication", "Practice a 60-second self-introduction, explain one project aloud and do mock HR interviews."))
        elif communication < 8:
            suggestions.append(("Communication", "Practice speaking clearly and answering common HR questions with examples."))
        else:
            strengths.append("Your communication score is a positive point.")

        if technical < 7:
            suggestions.append(("Technical Skills", "Strengthen programming basics, SQL, DBMS and role-specific technical concepts through practice."))
        elif technical < 8:
            suggestions.append(("Technical Skills", "Solve coding and SQL questions regularly and revise the fundamentals behind your projects."))
        else:
            strengths.append("Your technical skill score is a positive point.")

        st.divider()
        st.subheader("💡 Personalized Improvement Areas")
        if suggestions:
            for area, action in suggestions:
                st.markdown(
                    f'<div class="plan-card"><b style="color:#F4C95D;">{area}</b>'
                    f'<p style="margin:5px 0 0 0;color:#E1E9F5;">{action}</p></div>',
                    unsafe_allow_html=True
                )
        else:
            st.success("No major improvement gap was detected from the entered values. Keep practicing and updating your portfolio.")

        if strengths:
            st.subheader("🌟 Your Current Strengths")
            for strength in strengths:
                st.write(f"✅ {strength}")

        # Role-specific roadmap
        role_topics = {
            "Data Analyst": ["Excel: formulas, PivotTables and data cleaning",
                             "SQL: SELECT, JOIN, GROUP BY and subqueries",
                             "Power BI: data modelling, DAX basics and dashboards",
                             "Python: pandas, NumPy and data visualization",
                             "Explain one analytics project using business insights"],
            "Python Developer": ["Python fundamentals, functions and OOP",
                                 "Data structures, exception handling and file handling",
                                 "SQL and database connectivity",
                                 "Build and document a Python application",
                                 "Practice coding problems and technical explanations"],
            "Data Scientist": ["Python, pandas, NumPy and visualization",
                               "Statistics, probability and data preprocessing",
                               "ML algorithms, evaluation metrics and model validation",
                               "Build an end-to-end ML project with a clear README",
                               "Explain model selection, limitations and results"],
            "Software Developer": ["Programming fundamentals and problem solving",
                                   "OOP, data structures and algorithms",
                                   "SQL, DBMS and basic operating-system concepts",
                                   "Build a small application and use Git/GitHub",
                                   "Practice technical interviews and coding questions"],
            "Business Analyst": ["Excel and business reporting",
                                 "SQL for extracting and summarizing data",
                                 "Power BI dashboards and KPI interpretation",
                                 "Requirements gathering and process understanding",
                                 "Practice case studies and communication"],
            "General Campus Placement": ["Aptitude and logical reasoning",
                                         "Programming fundamentals and SQL basics",
                                         "One or two strong projects",
                                         "Resume, self-introduction and mock interviews",
                                         "Research companies and practice role-based questions"]
        }

        st.divider()
        st.subheader(f"🚀 Suggested Placement Preparation Plan — {role_goal}")
        st.caption("A practical 4-week roadmap. Adjust the pace to your college schedule.")
        weekly_plan = [
            ("WEEK 1 · Strengthen fundamentals", role_topics[role_goal][0] + " • " + role_topics[role_goal][1]),
            ("WEEK 2 · Build practical skills", role_topics[role_goal][2]),
            ("WEEK 3 · Project and portfolio", role_topics[role_goal][3]),
            ("WEEK 4 · Interview readiness", role_topics[role_goal][4])
        ]
        for week, task in weekly_plan:
            st.markdown(
                f'<div class="plan-card"><b style="color:#20C7B5;">{week}</b>'
                f'<p style="margin:5px 0 0 0;color:#E1E9F5;">{task}</p></div>',
                unsafe_allow_html=True
            )

        with st.expander("🗓️ Daily preparation routine"):
            routine = pd.DataFrame({
                "Activity": ["Aptitude", "Technical learning", "Hands-on practice", "Communication", "Revision"],
                "Suggested time": ["25 minutes", "40 minutes", "40 minutes", "15 minutes", "10 minutes"]
            })
            st.dataframe(routine, use_container_width=True, hide_index=True)

        st.info(
            "Important: This prediction is based on the dataset and model trained in this app. "
            "It is an estimate, not a guarantee of selection. Actual placement depends on interviews, "
            "company requirements and many factors not included in the dataset."
        )

        result = {
            "Age": age,
            "Attendance": attendance,
            "CGPA": cgpa,
            "Internships": internships,
            "Projects": projects,
            "Aptitude": aptitude,
            "Communication": communication,
            "Technical": technical,
            "Target Role": role_goal,
            "Model": model_choice,
            "Prediction": "Placed" if prediction == 1 else "Not Placed",
            "Probability": round(placement_probability, 2)
        }
        st.session_state.history.append(result)



# MODEL COMPARISON

elif page == "🤖 Model Comparison":

    st.header(
        "🤖 Machine Learning Model Comparison"
    )


    st.dataframe(
        model_results,
        use_container_width=True
    )


    st.subheader(
        "📊 Accuracy Comparison"
    )


    fig, ax = plt.subplots()


    ax.bar(
        model_results["Model"],
        model_results["Accuracy"]
    )


    ax.set_xlabel("Model")

    ax.set_ylabel(
        "Accuracy (%)"
    )

    ax.set_title(
        "Machine Learning Model Accuracy"
    )


    plt.xticks(rotation=20)

    st.pyplot(fig)

    plt.close(fig)


    st.subheader(
        "📋 Confusion Matrix"
    )


    model_choice = st.selectbox(
        "Select Model",
        [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest"
        ]
    )


    if model_choice == "Logistic Regression":

        cm = confusion_matrix(
            y_test,
            logistic_prediction
        )


    elif model_choice == "Decision Tree":

        cm = confusion_matrix(
            y_test,
            decision_tree_prediction
        )


    else:

        cm = confusion_matrix(
            y_test,
            random_forest_prediction
        )


    st.dataframe(
        pd.DataFrame(
            cm,
            index=[
                "Actual Not Placed",
                "Actual Placed"
            ],
            columns=[
                "Predicted Not Placed",
                "Predicted Placed"
            ]
        )
    )


# FEATURE IMPORTANCE


elif page == "🔍 Feature Importance":

    st.header(
        "🔍 Important Placement Factors"
    )


    importance = (
        random_forest_model
        .feature_importances_
    )


    importance_data = pd.DataFrame({

        "Feature": features,

        "Importance": importance

    })


    importance_data = (
        importance_data
        .sort_values(
            "Importance",
            ascending=False
        )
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


    ax.set_xlabel(
        "Importance"
    )

    ax.set_ylabel(
        "Feature"
    )

    ax.set_title(
        "Random Forest Feature Importance"
    )


    ax.invert_yaxis()


    st.pyplot(fig)

    plt.close(fig)

# PREDICTION HISTORY


elif page == "📋 Prediction History":

    st.header(
        "📋 Prediction History"
    )


    if len(
        st.session_state.history
    ) == 0:

        st.info(
            "No predictions have been made yet."
        )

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
            "📥 Download Prediction Results",
            csv_data,
            "student_prediction_results.csv",
            "text/csv"
        )


        if st.button(
            "🗑️ Clear Prediction History"
        ):

            st.session_state.history = []

            st.rerun()



# AI CAREER ASSISTANT


elif page == "🤖 AI Career Assistant":

    st.header(
        "🤖 AI Student Career Assistant"
    )


    st.write(
        "Ask questions about placement, "
        "interviews, skills, projects and careers."
    )

    st.info(
        "Make sure Ollama is running and the llama3.2 model is installed."
    )


    question = st.chat_input(
        "Ask your career question..."
    )


    if question:

        st.chat_message(
            "user"
        ).write(question)


        prompt = f"""
You are a helpful student career assistant.

Give simple, practical and easy-to-understand answers
for diploma and college students.

Help with:
- Placement preparation
- Python
- SQL
- Machine Learning
- Data Analysis
- Projects
- Resume
- Interviews
- Communication skills
- Aptitude

User question:

{question}
"""


        try:

            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "llama3.2",
                    "prompt": prompt,
                    "stream": False
                },
                timeout=60
            )


            if response.status_code == 200:

                answer = response.json().get(
                    "response",
                    "No answer received from Ollama."
                )


                st.chat_message(
                    "assistant"
                ).write(answer)

            else:

                st.error(
                    f"Ollama returned an error. Status code: {response.status_code}"
                )

                st.info(
                    "Run: ollama list and check whether llama3.2 is installed."
                )

        except requests.exceptions.ConnectionError:

            st.error(
                "Ollama is not running."
            )

            st.info(
                "Open Ollama first, then run this Streamlit application again."
            )

        except requests.exceptions.Timeout:

            st.error(
                "Ollama took too long to respond."
            )

        except Exception as e:

            st.error(
                f"AI Assistant Error: {e}"
            )



# POWER BI


elif page == "📈 Power BI Dashboard":

    st.header(
        "📈 Power BI Dashboard"
    )


    st.write(
        "Paste your Power BI dashboard URL below."
    )


    powerbi_url = st.text_input(
        "Power BI Dashboard URL"
    )


    if powerbi_url:

        st.markdown(
            f"""
            <iframe
                width="100%"
                height="700"
                src="{powerbi_url}"
                frameborder="0"
                allowFullScreen="true">
            </iframe>
            """,
            unsafe_allow_html=True
        )

    else:

        st.info(
            "Enter your Power BI dashboard URL."
        )



# FOOTER

st.sidebar.divider()

st.sidebar.write(
    "🎓 Student Placement AI System"
)

st.sidebar.write(
    "Machine Learning + Data Analysis + AI"
)
