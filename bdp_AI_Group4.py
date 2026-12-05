import streamlit as st
import pandas as pd
import numpy as np
import re
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. PAGE SETUP
# --------------------------------------------------

st.set_page_config(
    page_title="AI Student GPA Predictor",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 AI Student GPA Predictor")

st.write(
    "This system estimates student GPA based on actual study "
    "habits collected from UTHM students."
)

st.info(
    "This model uses actual survey responses from UTHM students. "
    "It estimates GPA based on patterns in the collected data. "
    "It does not predict future semester GPA."
)


# --------------------------------------------------
# 2. LOAD ACTUAL EXCEL DATA
# --------------------------------------------------

FILE_PATH = (
    Path(__file__).parent /
    "AI Student Performance Predictor (Responses).xlsx"
)


def find_column(dataframe, keywords):

    for column in dataframe.columns:
        column_name = str(column).strip().lower()

        if all(word in column_name for word in keywords):
            return column

    raise ValueError(
        f"Cannot find column containing: {keywords}"
    )


def convert_range(value):

    if pd.isna(value):
        return np.nan

    if isinstance(value, (int, float, np.number)):
        return float(value)

    text = str(value).strip().lower()

    if "more than" in text:
        return 7.0

    numbers = re.findall(r"\d+(?:\.\d+)?", text)

    if len(numbers) == 0:
        return np.nan

    numbers = [float(number) for number in numbers]

    if len(numbers) == 1:
        return numbers[0]

    return sum(numbers) / len(numbers)


@st.cache_data
def load_student_data(file_path):

    raw_data = pd.read_excel(
        file_path,
        engine="openpyxl"
    )

    # Identify Google Form columns
    gpa_col = find_column(
        raw_data, ["previous", "gpa"]
    )

    hours_col = find_column(
        raw_data, ["hours", "study"]
    )

    attendance_col = find_column(
        raw_data, ["attendance"]
    )

    revision_col = find_column(
        raw_data, ["revise"]
    )

    method_col = find_column(
        raw_data, ["study", "method"]
    )

    # Prepare actual student records
    data = pd.DataFrame({

        "Previous GPA": pd.to_numeric(
            raw_data[gpa_col],
            errors="coerce"
        ),

        "Study Hours": pd.to_numeric(
            raw_data[hours_col],
            errors="coerce"
        ),

        "Attendance": raw_data[attendance_col].apply(
            convert_range
        ),

        "Revision Sessions": raw_data[revision_col].apply(
            convert_range
        ),

        "Study Method": raw_data[method_col].astype(
            "string"
        ).str.strip()

    })

    data["Study Method"] = data["Study Method"].replace(
        "", pd.NA
    )

    data = data.dropna()

    # Keep valid GPA and study habit values
    data = data[
        (data["Previous GPA"] >= 0) &
        (data["Previous GPA"] <= 4.00) &
        (data["Study Hours"] >= 0) &
        (data["Study Hours"] <= 24) &
        (data["Attendance"] >= 0) &
        (data["Attendance"] <= 100) &
        (data["Revision Sessions"] >= 0)
    ].copy()

    return data


try:

    student_data = load_student_data(str(FILE_PATH))

except Exception as error:

    st.error(
        "Unable to load the actual student Excel data."
    )

    st.exception(error)

    st.stop()


if len(student_data) < 10:

    st.error(
        "At least 10 valid student records are required "
        "to train this demonstration model."
    )

    st.stop()


st.success(
    f"Successfully loaded {len(student_data)} valid "
    "student records from the UTHM survey."
)


# --------------------------------------------------
# 3. PREPARE DATA AND TRAIN AI MODEL
# --------------------------------------------------

features = [
    "Study Hours",
    "Attendance",
    "Revision Sessions",
    "Study Method"
]

target = "Previous GPA"

X = student_data[features]
y = student_data[target]


numeric_features = [
    "Study Hours",
    "Attendance",
    "Revision Sessions"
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


def create_model():

    return Pipeline(

        steps=[

            ("preprocessor", preprocessor),

            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    random_state=42,
                    min_samples_leaf=2
                )
            )

        ]

    )


# Split actual data for model evaluation
X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.20,
    random_state=42

)


evaluation_model = create_model()

evaluation_model.fit(X_train, y_train)

test_predictions = evaluation_model.predict(X_test)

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


# Train final prediction model using all valid records
model = create_model()

model.fit(X, y)


# --------------------------------------------------
# 4. GPA PREDICTION
# --------------------------------------------------

st.header("1. Predict Student GPA")

st.write(
    "Enter the student's study habits to estimate "
    "their GPA based on the collected UTHM survey data."
)


study_methods = sorted(
    student_data["Study Method"].unique().tolist()
)


revision_options = {

    "0 times": 0.0,

    "1 - 2 times": 1.5,

    "3 - 4 times": 3.5,

    "5 - 6 times": 5.5,

    "More than 6 times": 7.0

}


with st.form("gpa_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        study_hours = st.number_input(

            "Study Hours per Day",

            min_value=0.0,
            max_value=24.0,
            value=3.0,
            step=0.5

        )

        attendance = st.slider(

            "Class Attendance (%)",

            min_value=0,
            max_value=100,
            value=90

        )

    with col2:

        revision_label = st.selectbox(

            "Revision Sessions per Week",

            list(revision_options.keys())

        )

        study_method = st.selectbox(

            "Preferred Study Method",

            study_methods

        )

    predict_button = st.form_submit_button(
        "Predict GPA"
    )


if predict_button:

    input_data = pd.DataFrame({

        "Study Hours": [study_hours],

        "Attendance": [float(attendance)],

        "Revision Sessions": [
            revision_options[revision_label]
        ],

        "Study Method": [study_method]

    })

    prediction = float(
        model.predict(input_data)[0]
    )

    prediction = np.clip(
        prediction,
        0.00,
        4.00
    )

    st.subheader("Prediction Result")

    st.metric(

        label="Estimated GPA",

        value=f"{prediction:.2f} / 4.00"

    )

    if prediction >= 3.50:

        st.success(
            "Estimated GPA range: Excellent"
        )

    elif prediction >= 3.00:

        st.success(
            "Estimated GPA range: Very Good"
        )

    elif prediction >= 2.00:

        st.info(
            "Estimated GPA range: Satisfactory"
        )

    else:

        st.warning(
            "Estimated GPA range: Low"
        )

    st.caption(
        "This is an estimate based on patterns in the collected "
        "survey data. It is not a guaranteed GPA result."
    )


# --------------------------------------------------
# 5. LEARNING PATTERN ANALYSIS
# --------------------------------------------------

st.header("2. Learning Pattern Analysis")

st.write(
    "This section analyses the relationship between "
    "students' preferred study methods and their GPA."
)


learning_pattern = (

    student_data.groupby("Study Method")["Previous GPA"]

    .agg(

        Students="count",

        Average_GPA="mean",

        Lowest_GPA="min",

        Highest_GPA="max"

    )

    .reset_index()

)


learning_pattern = learning_pattern.round(2)

st.dataframe(
    learning_pattern,
    use_container_width=True
)


st.subheader("Average GPA by Study Method")

average_gpa = (

    student_data.groupby("Study Method")["Previous GPA"]

    .mean()

)


st.bar_chart(average_gpa)


# --------------------------------------------------
# 6. GPA DISTRIBUTION
# --------------------------------------------------

st.header("3. Student GPA Distribution")

gpa_bins = [
    0.0,
    1.0,
    2.0,
    3.0,
    3.5,
    4.01
]

gpa_labels = [

    "0.00–0.99",

    "1.00–1.99",

    "2.00–2.99",

    "3.00–3.49",

    "3.50–4.00"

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

    .reindex(
        gpa_labels,
        fill_value=0
    )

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

    gpa_frequency.set_index(
        "GPA Range"
    )["Number of Students"]

)


# --------------------------------------------------
# 7. MEASURES OF DISPERSION
# --------------------------------------------------

st.header("4. Measures of Dispersion")

gpa_values = student_data["Previous GPA"]

mean_gpa = gpa_values.mean()

variance_gpa = gpa_values.var()

std_gpa = gpa_values.std()


col1, col2, col3 = st.columns(3)


col1.metric(
    "Mean GPA",
    f"{mean_gpa:.2f}"
)

col2.metric(
    "Variance",
    f"{variance_gpa:.4f}"
)

col3.metric(
    "Standard Deviation",
    f"{std_gpa:.4f}"
)


st.write(

    "Mean represents the average GPA among the surveyed students. "

    "Variance and standard deviation describe how spread out "
    "the GPA values are."

)


# --------------------------------------------------
# 8. MODEL EVALUATION
# --------------------------------------------------

st.header("5. Model Evaluation")

st.write(

    "The Random Forest model is evaluated using a test set "
    "containing 20% of the actual student records."

)


metric1, metric2, metric3 = st.columns(3)


metric1.metric(
    "Mean Absolute Error (MAE)",
    f"{mae:.3f}"
)

metric2.metric(
    "Root Mean Squared Error (RMSE)",
    f"{rmse:.3f}"
)

metric3.metric(
    "R² Score",
    f"{r2:.3f}"
)


st.caption(

    "Evaluation results are based on the collected UTHM survey "
    "records. The model performance may change with a larger "
    "and more representative dataset."

)


# --------------------------------------------------
# 9. ACTUAL DATA PREVIEW
# --------------------------------------------------

st.header("6. Actual UTHM Student Dataset")

st.write(
    "Preview of the cleaned survey records used to train the model."
)


st.dataframe(
    student_data,
    use_container_width=True
)


st.caption(
    f"Total valid student records used: {len(student_data)}"
)
