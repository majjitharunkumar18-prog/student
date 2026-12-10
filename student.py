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


# CSS

st.markdown("""
<style>

.stApp {
    background-color: white;
}

[data-testid="stSidebar"] {
    background-color: white;
}

h1, h2, h3, h4, h5, h6 {
    color: black !important;
}

p, label, span {
    color: black !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: black !important;
}

div.stButton > button {
    background-color: white;
    color: black;
    border: 1px solid black;
    border-radius: 8px;
}

div.stButton > button:hover {
    background-color: #eeeeee;
    color: black;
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

    st.header(
        "🔮 Student Placement Prediction"
    )

    st.write(
        "Enter student details to predict placement "
        "and get personalized improvement suggestions."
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
            value=75.0,
            step=1.0
        )


        cgpa = st.number_input(
            "CGPA",
            min_value=0.0,
            max_value=10.0,
            value=7.0,
            step=0.1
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
            value=70.0,
            step=1.0
        )


        communication = st.number_input(
            "Communication Skills",
            min_value=1.0,
            max_value=10.0,
            value=7.0,
            step=0.1
        )


        technical = st.number_input(
            "Technical Skills",
            min_value=1.0,
            max_value=10.0,
            value=7.0,
            step=0.1
        )


    model_choice = st.selectbox(
        "Select Prediction Model",
        [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest"
        ]
    )


    input_data = pd.DataFrame({

        "Age": [age],

        "Attendance": [attendance],

        "CGPA": [cgpa],

        "Internships": [internships],

        "Projects": [projects],

        "Aptitude_Score": [aptitude],

        "Communication_Skills": [
            communication
        ],

        "Technical_Skills": [
            technical
        ]

    })


    if st.button(
        "🔮 Predict Placement"
    ):

        if model_choice == "Logistic Regression":

            model = logistic_model


        elif model_choice == "Decision Tree":

            model = decision_tree_model


        else:

            model = random_forest_model


        prediction = model.predict(
            input_data
        )


        probability = model.predict_proba(
            input_data
        )


        placement_probability = (
            probability[0][1] * 100
        )


        st.subheader(
            "📋 Prediction Result"
        )


        if prediction[0] == 1:

            st.success(
                "🎉 Student is PLACED"
            )

        else:

            st.error(
                "❌ Student is NOT PLACED"
            )


        st.metric(
            "Placement Probability",
            f"{placement_probability:.2f}%"
        )


        
        # PERSONALIZED SUGGESTIONS
        

        st.subheader(
            "💡 Personalized Improvement Suggestions"
        )

        suggestions = []
        strengths = []

        # Attendance
        if attendance < 75:
            suggestions.append(
                "📚 Improve attendance to at least 75%."
            )
        else:
            strengths.append(
                "✅ Attendance is good."
            )

        # CGPA
        if cgpa < 7:
            suggestions.append(
                "📈 Try to improve your CGPA. Focus on important subjects and regular revision."
            )
        elif cgpa < 8:
            suggestions.append(
                "📈 Your CGPA is acceptable. Try to improve it further for more opportunities."
            )
        else:
            strengths.append(
                "✅ Your CGPA is strong."
            )

        # Internship
        if internships == 0:
            suggestions.append(
                "💼 Complete at least one internship to gain practical experience."
            )
        elif internships == 1:
            suggestions.append(
                "💼 Try to complete another internship or practical training."
            )
        else:
            strengths.append(
                "✅ You have good internship experience."
            )

        # Projects
        if projects < 2:
            suggestions.append(
                "🛠️ Build at least 2 practical projects and add them to your resume."
            )
        elif projects < 4:
            suggestions.append(
                "🛠️ Build one or two more quality projects with real-world applications."
            )
        else:
            strengths.append(
                "✅ You have good project experience."
            )

        # Aptitude
        if aptitude < 70:
            suggestions.append(
                "🧠 Practice aptitude, logical reasoning and quantitative questions daily."
            )
        elif aptitude < 80:
            suggestions.append(
                "🧠 Continue aptitude practice to improve your test performance."
            )
        else:
            strengths.append(
                "✅ Your aptitude score is good."
            )

        # Communication
        if communication < 7:
            suggestions.append(
                "🗣️ Improve communication by practicing English speaking, self-introduction and mock interviews."
            )
        elif communication < 8:
            suggestions.append(
                "🗣️ Practice communication regularly to become more confident in interviews."
            )
        else:
            strengths.append(
                "✅ Your communication skill level is good."
            )

        # Technical
        if technical < 7:
            suggestions.append(
                "💻 Improve technical skills in Python, SQL, DBMS, basic programming and your core subjects."
            )
        elif technical < 8:
            suggestions.append(
                "💻 Continue practicing coding and technical interview questions."
            )
        else:
            strengths.append(
                "✅ Your technical skill level is good."
            )

        # General suggestion based on prediction
        if prediction[0] == 0:
            suggestions.append(
                "🎯 Focus first on the improvement areas above and practice mock placement tests."
            )
        else:
            suggestions.append(
                "🎯 Continue improving your skills and prepare for aptitude, technical and HR interviews."
            )

        # Display suggestions
        if suggestions:

            for suggestion in suggestions:
                st.warning(suggestion)

        else:

            st.success(
                "🎉 No major improvement area was detected."
            )


        # Display strengths
        if strengths:

            st.subheader("🌟 Your Strengths")

            for strength in strengths:
                st.write(strength)


        # Career preparation plan
        st.subheader("🚀 Suggested Placement Preparation Plan")

        st.write(
            "1. Practice aptitude for 30 minutes every day."
        )

        st.write(
            "2. Practice Python/programming and SQL regularly."
        )

        st.write(
            "3. Complete practical projects and explain them clearly."
        )

        st.write(
            "4. Practice self-introduction and HR interview questions."
        )

        st.write(
            "5. Take mock placement tests every week."
        )


        # Save result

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

            "Prediction":
                "Placed"
                if prediction[0] == 1
                else "Not Placed",

            "Probability":
                round(
                    placement_probability,
                    2
                )

        }


        st.session_state.history.append(
            result
        )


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
