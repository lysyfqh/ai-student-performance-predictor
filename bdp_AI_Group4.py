import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# PAGE SETUP
# --------------------------------------------------
st.set_page_config(
    page_title="AI Student GPA Predictor",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 AI Student GPA Predictor")

st.write(
    "This system estimates student GPA based on actual student "
    "study habits collected from UTHM students."
)

st.info(
    "The model uses actual survey responses from 50 UTHM students. "
    "It estimates GPA based on patterns in the collected data. "
    "It does not predict future semester GPA."
)


# --------------------------------------------------
# LOAD REAL STUDENT DATA
# --------------------------------------------------
@st.cache_data
def load_student_data():

    file_path = "AI Student Performance Predictor (Responses).xlsx"

    data = pd.read_excel(file_path, engine="openpyxl")

    data = data.rename(columns={
        "What is your previous semester GPA?":
            "Previous GPA",

        "How many hours do you study per day?":
            "Study Hours per Day",

        "What is your class attendance percentage?":
            "Attendance",

        "How many times do you revise your lesson per week? *at final exam week ":
            "Revision Frequency",

        "What is your referred study method?":
            "Study Method"
    })

    # Convert attendance categories into numerical values
    attendance_mapping = {
        "70 - 79%": 74.5,
        "80 - 89%": 84.5,
        "90 - 100%": 95.0
    }

    data["Attendance"] = data["Attendance"].map(
        attendance_mapping
    )

    # Convert revision categories into numerical values
    revision_mapping = {
        "0 times": 0,
        "1 - 2 times": 1.5,
        "3 - 4 times": 3.5,
        "5 - 6 times": 5.5,
        "More than 6 times": 7
    }

    data["Revision Frequency"] = data[
        "Revision Frequency"
    ].map(revision_mapping)

    # Keep only required columns
    data = data[
        [
            "Previous GPA",
            "Study Hours per Day",
            "Attendance",
            "Revision Frequency",
            "Study Method"
        ]
    ]

    # Remove incomplete records
    data = data.dropna()

    return data


try:
    student_data = load_student_data()

except Exception as e:
    st.error(
        "Unable to load the Excel file. "
        "Please check the file name and location."
    )
    st.code(str(e))
    st.stop()


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------
st.header("1. Student Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Students",
    len(student_data)
)

col2.metric(
    "Average GPA",
    f"{student_data['Previous GPA'].mean():.2f}"
)

col3.metric(
    "Highest GPA",
    f"{student_data['Previous GPA'].max():.2f}"
)

st.write("Actual student responses collected from UTHM students.")


# --------------------------------------------------
# TRAIN AI MODEL
# --------------------------------------------------
features = [
    "Study Hours per Day",
    "Attendance",
    "Revision Frequency",
    "Study Method"
]

target = "Previous GPA"

X = student_data[features]
y = student_data[target]

numeric_features = [
    "Study Hours per Day",
    "Attendance",
    "Revision Frequency"
]

categorical_features = [
    "Study Method"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            "passthrough",
            numeric_features
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=150,
                random_state=42,
                max_depth=5,
                min_samples_leaf=2
            )
        )
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model.fit(X_train, y_train)

test_predictions = model.predict(X_test)

mae = mean_absolute_error(
    y_test,
    test_predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        test_predictions
    )
)

r2 = r2_score(
    y_test,
    test_predictions
)


# --------------------------------------------------
# GPA ESTIMATION
# --------------------------------------------------
st.header("2. Estimate Student GPA")

st.write(
    "Enter the student's study habits to estimate GPA "
    "based on the collected UTHM student data."
)

with st.form("gpa_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        study_hours_input = st.number_input(
            "Study Hours per Day",
            min_value=0.0,
            max_value=24.0,
            value=3.0,
            step=0.5
        )

        attendance_input = st.selectbox(
            "Class Attendance",
            [
                "70 - 79%",
                "80 - 89%",
                "90 - 100%"
            ]
        )

    with col2:

        revision_input = st.selectbox(
            "Revision Sessions per Week",
            [
                "0 times",
                "1 - 2 times",
                "3 - 4 times",
                "5 - 6 times",
                "More than 6 times"
            ]
        )

        study_method_input = st.selectbox(
            "Preferred Study Method",
            [
                "Self-study",
                "Group study",
                "Online learning",
                "Mixed method"
            ]
        )

    submitted = st.form_submit_button(
        "Estimate GPA"
    )


if submitted:

    attendance_values = {
        "70 - 79%": 74.5,
        "80 - 89%": 84.5,
        "90 - 100%": 95.0
    }

    revision_values = {
        "0 times": 0,
        "1 - 2 times": 1.5,
        "3 - 4 times": 3.5,
        "5 - 6 times": 5.5,
        "More than 6 times": 7
    }

    input_data = pd.DataFrame({
        "Study Hours per Day": [
            study_hours_input
        ],

        "Attendance": [
            attendance_values[attendance_input]
        ],

        "Revision Frequency": [
            revision_values[revision_input]
        ],

        "Study Method": [
            study_method_input
        ]
    })

    predicted_gpa = float(
        model.predict(input_data)[0]
    )

    predicted_gpa = np.clip(
        predicted_gpa,
        0.00,
        4.00
    )

    st.subheader("GPA Estimation Result")

    st.metric(
        label="Estimated GPA",
        value=f"{predicted_gpa:.2f} / 4.00"
    )

    if predicted_gpa >= 3.50:

        st.success(
            "Estimated GPA is in the high range."
        )

    elif predicted_gpa >= 2.50:

        st.info(
            "Estimated GPA is in the moderate range."
        )

    else:

        st.warning(
            "Estimated GPA is in the lower range."
        )

    st.caption(
        "This is an estimate based on patterns in the "
        "50 collected UTHM student responses."
    )


# --------------------------------------------------
# LEARNING PATTERN ANALYSIS
# --------------------------------------------------
st.header("3. Learning Pattern Analysis")

st.write(
    "Comparison of actual GPA according to students' "
    "preferred study methods."
)

learning_pattern = (
    student_data.groupby("Study Method")["Previous GPA"]
    .agg(
        Number_of_Students="count",
        Average_GPA="mean",
        Lowest_GPA="min",
        Highest_GPA="max"
    )
    .reset_index()
)

learning_pattern[
    ["Average_GPA", "Lowest_GPA", "Highest_GPA"]
] = learning_pattern[
    ["Average_GPA", "Lowest_GPA", "Highest_GPA"]
].round(2)

st.dataframe(
    learning_pattern,
    use_container_width=True
)

st.subheader("Average GPA by Study Method")

st.bar_chart(
    learning_pattern.set_index("Study Method")[
        "Average_GPA"
    ],
    y_label="Average GPA"
)


# --------------------------------------------------
# GPA DISTRIBUTION
# --------------------------------------------------
st.header("4. GPA Distribution")

gpa_bins = [
    0.0,
    1.0,
    2.0,
    3.0,
    3.5,
    4.01
]

gpa_labels = [
    "0.00 - 0.99",
    "1.00 - 1.99",
    "2.00 - 2.99",
    "3.00 - 3.49",
    "3.50 - 4.00"
]

student_data["GPA Range"] = pd.cut(
    student_data["Previous GPA"],
    bins=gpa_bins,
    labels=gpa_labels,
    right=False,
    include_lowest=True
)

gpa_frequency = (
    student_data["GPA Range"]
    .value_counts(sort=False)
    .reindex(gpa_labels, fill_value=0)
    .reset_index()
)

gpa_frequency.columns = [
    "GPA Range",
    "Number of Students"
]

st.dataframe(
    gpa_frequency,
    use_container_width=True
)

st.bar_chart(
    gpa_frequency.set_index("GPA Range")[
        "Number of Students"
    ],
    y_label="Number of Students"
)


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------
st.header("5. Model Evaluation")

st.write(
    "The model is evaluated using 20% of the collected "
    "student data as test data."
)

metric_col1, metric_col2, metric_col3 = st.columns(3)

metric_col1.metric(
    "Mean Absolute Error (MAE)",
    f"{mae:.3f}"
)

metric_col2.metric(
    "Root Mean Squared Error (RMSE)",
    f"{rmse:.3f}"
)

metric_col3.metric(
    "R² Score",
    f"{r2:.3f}"
)

st.caption(
    "Evaluation results are based on a small dataset of "
    "50 UTHM student responses. They should not be "
    "interpreted as proof of future GPA prediction accuracy."
)


# --------------------------------------------------
# SUMMARY STATISTICS
# --------------------------------------------------
st.header("6. Student GPA Statistics")

gpa_statistics = student_data["Previous GPA"].describe()

statistics_table = pd.DataFrame({
    "Statistical Measure": [
        "Number of Students",
        "Mean GPA",
        "Standard Deviation",
        "Minimum GPA",
        "Maximum GPA"
    ],

    "Value": [
        gpa_statistics["count"],
        gpa_statistics["mean"],
        gpa_statistics["std"],
        gpa_statistics["min"],
        gpa_statistics["max"]
    ]
})

statistics_table["Value"] = statistics_table["Value"].round(2)

st.dataframe(
    statistics_table,
    use_container_width=True
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.divider()

st.caption(
    "AI Student GPA Predictor | UTHM Student Data | "
    "Academic Project"
)
