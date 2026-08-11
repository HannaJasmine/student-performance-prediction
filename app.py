import streamlit as st
import pandas as pd
import joblib

model = joblib.load('models/model.pkl')

st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide"
)

st.title("Student Performance Prediction System")
st.write("This AI/ML application predicts a student's academic risk level" "using attendence,GPA,marks,study hours,failed subjects and participation")
st.divider()

st.sidebar.write("### Risk Categories")
st.sidebar.write("low Risk: The student is performing well academically and is at low risk of failing.")
st.sidebar.write("medium Risk: The student is showing some academic struggles and is at moderate risk of failing.")
st.sidebar.write("high Risk: The student is performing poorly academically and is at high risk of failing.")

st.header("Input Student Data")
col1, col2 = st.columns(2)
with col1:
    attendance = st.number_input(
        "Attendance(%)",
        min_value=0.0,
        max_value=100.0,
        value=75.0,
        key="attendance"
    )
    previous_gpa = st.number_input(
        "Previous GPA",
        min_value=0.0,
        max_value=8.0,
        value=3.0,
        key="previous_gpa"
    )
    internal_marks = st.number_input(
        "Internal Marks(%)",
        min_value=0.0,
        max_value=100.0,
        value=60.0,
        key="internal_marks"
    )
    assignment_marks = st.number_input(
        "Assignment Marks(%)",
        min_value=0.0,
        max_value=100.0,
        value=70.0,
        key="assignment_marks"
    )

with col2:
    study_hours = st.number_input(
        "Study Hours per Day",
        min_value=0.0,
        max_value=100.0,
        value=3.0,
        key="study_hours"
    )
    failed_subjects = st.number_input(
        "Failed Subjects",
        min_value=0,
        max_value=20,
        value=0,
        key="failed_subjects"
    )
    participation = st.number_input(
        "Participation Score",
        min_value=0.0,
        max_value=10.0,
        value=7.0,
        key="participation"
    )

st.divider()
if st.button("Predict", use_container_width=True):
    data = pd.DataFrame([
        [attendance, internal_marks, previous_gpa, assignment_marks, study_hours, failed_subjects, participation]
    ], columns=[
        "attendance",
        "internal_marks",
        "previous_gpa",
        "assignment_marks",
        "study_hours",
        "failed_subjects",
        "participation"
    ])
    prediction = model.predict(data)[0]
    probabilities = model.predict_proba(data)[0]
    confidence = max(probabilities) * 100

    st.header("Prediction Result")
    if prediction == "High":
        st.error("High Risk")
        st.write("The student may require additional academic guidance")
    elif prediction == "Medium":
        st.warning("Medium Risk")
        st.write("The student may benefit from additional academic guidance and support to improve their performance")
    else:
        st.success("Low Risk")
        st.write("The student is performing well academically and is at low risk of failing.")
        st.metric("Prediction Confidence", f"{confidence:.2f}%")

        st.subheader("Student Information")
        summary = pd.DataFrame({
            "Feature": ["Attendance", "Previous GPA", "Internal Marks", "Assignment Marks", "Study Hours per Day", "Failed Subjects", "Participation Score"],
            "Value": [attendance, previous_gpa, internal_marks, assignment_marks, study_hours, failed_subjects, participation]
        })
        st.table(summary)
        st.divider()
        st.caption("Note: This prediction is based on the provided input data and the trained model. It is not a definitive assessment of a student's academic performance. Please use this information as a reference and consult with academic advisors for a comprehensive evaluation.")


