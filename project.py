
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# ---------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------

st.set_page_config(
    page_title="GradePilot | Student Score Predictor",
    page_icon="🎓",
    layout="wide"
)

# ---------------------------------------
# CUSTOM CSS
# ---------------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #10172a, #172554, #312e81);
    color: white;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #ffffff;
}

p, label {
    color: #dbeafe;
}

.hero {
    padding: 35px;
    border-radius: 22px;
    background: linear-gradient(120deg, #2563eb, #7c3aed);
    text-align: center;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 42px;
    margin-bottom: 8px;
}

.hero p {
    font-size: 17px;
    color: #e0e7ff;
}

.metric-card {
    background: #1e293b;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #334155;
    text-align: center;
}

.result-card {
    background: linear-gradient(120deg, #0f766e, #0369a1);
    padding: 28px;
    border-radius: 18px;
    text-align: center;
}

.result-number {
    font-size: 48px;
    font-weight: bold;
    color: white;
}

.section-card {
    background: #1e293b;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #334155;
}

div.stButton > button {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #6d28d9);
    color: white;
    border: none;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------------
# LOAD DATASET
# ---------------------------------------

@st.cache_data
def load_data():

    data = pd.read_csv("student-mat.csv", sep=";")

    return data


# ---------------------------------------
# TRAIN MACHINE LEARNING MODEL
# ---------------------------------------

@st.cache_resource
def train_model():

    data = load_data()

    features = ["studytime", "absences", "G1", "G2"]

    X = data[features]
    y = data["G3"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = LinearRegression()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    return model, mae, r2, data


# ---------------------------------------
# GET MODEL AND DATA
# ---------------------------------------

try:

    model, mae, r2, data = train_model()

except FileNotFoundError:

    st.error(
        "Dataset not found! Place student-mat.csv "
        "in the same folder as app.py."
    )

    st.stop()

except Exception as error:

    st.error(f"Something went wrong: {error}")
    st.stop()


# ---------------------------------------
# HEADER
# ---------------------------------------

st.markdown("""
<div class="hero">

    <h1>🎓 GradePilot</h1>

    <p>
        Your Smart Student Exam Score Estimator
        & Personal Study Planner
    </p>

    <p>
        Predict • Analyse • Improve • Achieve
    </p>

</div>
""", unsafe_allow_html=True)


# ---------------------------------------
# DASHBOARD METRICS
# ---------------------------------------

st.subheader("📊 Academic Dataset Dashboard")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Total Students", len(data))

with c2:
    st.metric("Average Final Grade", f"{data['G3'].mean():.2f}/20")

with c3:
    st.metric("Model MAE", f"{mae:.2f}")

with c4:
    st.metric("Model R²", f"{r2:.3f}")

st.caption(
    "Model evaluation uses a held-out test set. "
    "These metrics describe this dataset split, not guaranteed future accuracy."
)

st.divider()


# ---------------------------------------
# NAVIGATION TABS
# ---------------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "🏠 Home",
    "🔮 Score Predictor",
    "📚 Study Planner",
    "📊 Data Insights"
])


# =======================================
# TAB 1: HOME
# =======================================

with tab1:

    st.header("Welcome to GradePilot 🚀")

    st.write("""
    GradePilot uses Machine Learning to estimate a student's
    final mathematics grade using historical student data.

    Enter your academic information, explore your estimated result,
    and get suggestions to help organise your learning.
    """)

    left, right = st.columns(2)

    with left:

        st.markdown("""
        <div class="section-card">

        ### 🎯 What can you do?

        - Predict your final exam grade.
        - Explore your previous grades.
        - Understand the impact of study time.
        - Review your absence count.
        - Get a personalised study plan.

        </div>
        """, unsafe_allow_html=True)

    with right:

        st.markdown("""
        <div class="section-card">

        ### 🤖 Machine Learning

        **Algorithm:** Linear Regression

        **Dataset:** UCI Student Performance

        **Target:** G3 (Final Grade)

        **Features:** Study Time, Absences, G1 and G2

        </div>
        """, unsafe_allow_html=True)

    st.info(
        "This project uses historical mathematics student records. "
        "It is an educational prediction tool, not an official grading system."
    )


# =======================================
# TAB 2: SCORE PREDICTOR
# =======================================

with tab2:

    st.header("🔮 Predict Your Final Exam Grade")

    st.write(
        "Enter your academic information below to estimate your final grade."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("📖 Study Information")

        studytime = st.selectbox(
            "Weekly Study Time",
            [1, 2, 3, 4],
            format_func=lambda x: {
                1: "Less than 2 hours",
                2: "2 to 5 hours",
                3: "5 to 10 hours",
                4: "More than 10 hours"
            }[x]
        )

        absences = st.number_input(
            "Number of Absences",
            min_value=0,
            max_value=100,
            value=2
        )

    with col2:

        st.subheader("📝 Previous Grades")

        g1 = st.slider(
            "First Period Grade (G1)",
            min_value=0,
            max_value=20,
            value=12
        )

        g2 = st.slider(
            "Second Period Grade (G2)",
            min_value=0,
            max_value=20,
            value=15
        )

    st.divider()

    predict_button = st.button(
        "🚀 Predict My Final Grade"
    )

    if predict_button:

        student = pd.DataFrame([{
            "studytime": studytime,
            "absences": absences,
            "G1": g1,
            "G2": g2
        }])

        prediction = model.predict(student)[0]

        prediction = float(np.clip(prediction, 0, 20))

        st.success("Your prediction is ready!")

        st.markdown(f"""
        <div class="result-card">

            <h2>🎯 Estimated Final Grade</h2>

            <div class="result-number">
                {prediction:.2f} / 20
            </div>

            <p>Your estimated mathematics final grade</p>

        </div>
        """, unsafe_allow_html=True)

        st.progress(prediction / 20)

        if prediction >= 15:

            st.success(
                "🌟 Strong estimated performance! "
                "Continue your consistent learning habits."
            )

        elif prediction >= 10:

            st.info(
                "📈 There is room to improve. "
                "Review challenging topics and practise regularly."
            )

        else:

            st.warning(
                "💡 Consider getting extra academic support "
                "and revisiting the topics you find difficult."
            )

        st.subheader("📊 Your Academic Information")

        result_data = pd.DataFrame({
            "Category": [
                "Weekly Study Time",
                "Absences",
                "First Period Grade",
                "Second Period Grade",
                "Estimated Final Grade"
            ],

            "Value": [
                studytime,
                absences,
                g1,
                g2,
                round(prediction, 2)
            ]
        })

        st.dataframe(
            result_data,
            width="stretch",
            hide_index=True
        )


# =======================================
# TAB 3: STUDY PLANNER
# =======================================

with tab3:

    st.header("📚 Your Personal Study Planner")

    st.write(
        "Create a simple weekly learning plan based on your study habits."
    )

    st.subheader("Choose Your Study Goals")

    goal = st.selectbox(
        "Your preferred daily study session",
        [
            "30 minutes",
            "1 hour",
            "2 hours",
            "3 hours"
        ]
    )

    subjects = st.multiselect(
        "Select subjects or topics to revise",
        [
            "Algebra",
            "Geometry",
            "Trigonometry",
            "Statistics",
            "Calculus",
            "Previous Exam Questions"
        ],
        default=["Algebra", "Geometry"]
    )

    if st.button("✨ Generate My Study Plan"):

        study_plan = [
            ("Monday", "Review concepts"),
            ("Tuesday", "Solve practice problems"),
            ("Wednesday", "Revise difficult topics"),
            ("Thursday", "Work on previous questions"),
            ("Friday", "Review mistakes"),
            ("Saturday", "Take a practice test"),
            ("Sunday", "Light revision and recap")
        ]

        st.subheader("🗓️ Your Weekly Study Schedule")

        st.success(f"Daily study goal: {goal}")

        if subjects:

            st.write("Your selected topics:")

            st.write(", ".join(subjects))

        else:

            st.info("You haven't selected any topics yet.")

        for day, activity in study_plan:

            st.markdown(
                f"**{day}** — {activity}"
            )

        st.info(
            "Tip: Take short breaks, review your mistakes, "
            "and adjust the plan to your learning needs."
        )


# =======================================
# TAB 4: DATA INSIGHTS
# =======================================

with tab4:

    st.header("📊 Explore Student Performance")

    st.write(
        "Discover patterns in the UCI Student Performance dataset."
    )

    chart1, chart2 = st.columns(2)

    with chart1:

        st.subheader("Final Grade Distribution")

        grade_distribution = (
            data["G3"]
            .value_counts()
            .sort_index()
        )

        st.bar_chart(grade_distribution)

    with chart2:

        st.subheader("Study Time vs Average Final Grade")

        study_analysis = (
            data.groupby("studytime")["G3"]
            .mean()
            .rename("Average G3")
        )

        study_analysis.index = [
            "Less than 2 hours",
            "2 to 5 hours",
            "5 to 10 hours",
            "More than 10 hours"
        ]

        st.bar_chart(study_analysis)

    st.divider()

    st.subheader("Previous Grades vs Final Grades")

    grade_comparison = data[["G1", "G2", "G3"]].mean()

    st.bar_chart(grade_comparison)

    st.subheader("📋 Dataset Preview")

    st.dataframe(
        data.head(10),
        width="stretch"
    )

    st.caption(
        "The charts show patterns in the dataset. "
        "They do not prove that one factor directly causes a particular grade."
    )


# ---------------------------------------
# FOOTER
# ---------------------------------------

st.divider()

st.markdown("""
<center>

### 🎓 GradePilot

<p>
Built using Python | Streamlit | Pandas | Scikit-learn
</p>

<p>
Machine Learning Based Student Performance Estimation
</p>

</center>
""", unsafe_allow_html=True)
