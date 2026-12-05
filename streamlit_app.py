import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
-----------------------------
1. Page setup
-----------------------------
st.set_page_config(
page_title="AI Student Performance Predictor",
page_icon="📘",
layout="wide"
)

st.title("📘 AI Student Performance Predictor")
st.write(
"Enter your learning habits and previous exam mark "
"to estimate your final examination mark."
)
-----------------------------
2. Create simulated dataset
-----------------------------
@st.cache_data
def create_dataset():
rng = np.random.default_rng(42)
number_of_students = 600

study_methods = rng.choice(
["Self-study", "Group study", "Online learning"],
size=number_of_students
)

study_hours = rng.uniform(0, 8, number_of_students)
revision_sessions = rng.integers(0, 8, number_of_students)
attendance = rng.uniform(50, 100, number_of_students)
previous_mark = rng.uniform(20, 100, number_of_students)

method_effect = pd.Series(study_methods).map({
"Self-study": 2,
"Group study": 4,
"Online learning": 1
}).to_numpy()

final_mark = (
0.40 * previous_mark
+ 3.0 * study_hours
+ 2.0 * revision_sessions
+ 0.15 * attendance
+ method_effect
+ rng.normal(0, 8, number_of_students)
)

final_mark = np.clip(final_mark, 0, 100)

return pd.DataFrame({
"Study Method": study_methods,
"Study Hours": study_hours,
"Revision Sessions": revision_sessions,
"Attendance": attendance,
"Previous Mark": previous_mark,
"Final Mark": final_mark
})

data = create_dataset()
-----------------------------
3. Prepare and train AI model
-----------------------------
input_columns = [
"Study Method",
"Study Hours",
"Revision Sessions",
"Attendance",
"Previous Mark"
]

X = pd.get_dummies(data[input_columns])
y = data["Final Mark"]

@st.cache_resource
def train_model(features, target):
ai_model = RandomForestRegressor(
n_estimators=100,
random_state=42
)
ai_model.fit(features, target)
return ai_model, list(features.columns)

model, model_columns = train_model(X, y)
-----------------------------
4. Student input form
-----------------------------
st.header("Enter Student Information")

with st.form("student_information"):
study_method = st.selectbox(
"Preferred study method",
["Self-study", "Group study", "Online learning"]
)

col1, col2 = st.columns(2)

with col1:
study_hours = st.slider(
"Study hours per day",
min_value=0.0,
max_value=12.0,
value=2.0,
step=0.5
)

revision_sessions = st.slider(
"Revision sessions per week",
min_value=0,
max_value=14,
value=3
)

with col2:
attendance = st.slider(
"Class attendance (%)",
min_value=0,
max_value=100,
value=80
)

previous_mark = st.number_input(
"Previous exam mark",
min_value=0.0,
max_value=100.0,
value=60.0,
step=1.0
)

predict_button = st.form_submit_button("Predict Final Mark")
-----------------------------
5. Predict final mark
-----------------------------
if predict_button:
student_data = pd.DataFrame([{
"Study Method": study_method,
"Study Hours": study_hours,
"Revision Sessions": revision_sessions,
"Attendance": attendance,
"Previous Mark": previous_mark
}])

# Convert the study method into the same format used for training
student_features = pd.get_dummies(student_data)
student_features = student_features.reindex(
columns=model_columns,
fill_value=0
)

prediction = float(model.predict(student_features)[0])
prediction = max(0, min(100, prediction))

st.subheader("Prediction Result")
st.metric("Estimated final mark", f"{prediction:.1f} / 100")

if prediction >= 80:
st.success("Estimated performance: Excellent")
elif prediction >= 60:
st.info("Estimated performance: Good")
elif prediction >= 40:
st.warning("Estimated performance: Average")
else:
st.error("Estimated performance: Needs improvement")

st.caption(
"This estimate is generated from simulated data. "
"It is not a guaranteed examination result."
)
-----------------------------
6. Learning pattern analysis
-----------------------------
st.header("Learning Pattern Analysis")
st.write(
"Compare the examination marks of students grouped by study method."
)

summary = data.groupby("Study Method")["Final Mark"].agg(
Mean="mean",
Variance="var",
Standard_Deviation="std"
).round(2)

st.dataframe(summary, use_container_width=True)

st.subheader("Average Final Mark by Study Method")
average_marks = data.groupby("Study Method")["Final Mark"].mean()
st.bar_chart(average_marks)
-----------------------------
7. Measures of dispersion
-----------------------------
st.header("Measures of Dispersion")

marks = data["Final Mark"]

mean_mark = marks.mean()
variance_mark = marks.var()
standard_deviation_mark = marks.std()

col1, col2, col3 = st.columns(3)

col1.metric("Mean", f"{mean_mark:.2f}")
col2.metric("Variance", f"{variance_mark:.2f}")
col3.metric("Standard deviation", f"{standard_deviation_mark:.2f}")

st.write(
"Mean represents the average mark. Variance and standard deviation "
"describe how spread out the marks are."
)

st.caption(
"This prototype uses simulated student data for demonstration. "
"Use verified, anonymised data to evaluate the model with real students."
)