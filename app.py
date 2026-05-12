import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

# load and train
df = pd.read_csv("cleaned_student_data.csv")

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
for col in df.select_dtypes(include="object").columns:
    df[col] = le.fit_transform(df[col])

X = df.drop(columns=["G3"])
y = df["G3"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# regression model
model_lr = LinearRegression()
model_lr.fit(X_train, y_train)

# pass/fail model
y_class = (y >= 10).astype(int)
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y_class, test_size=0.2, random_state=42)
model_dt = DecisionTreeClassifier(max_depth=4, random_state=42)
model_dt.fit(X_train_c, y_train_c)

# low/average/high model
def grade_category(g):
    if g < 10:
        return "Low"
    elif g <= 14:
        return "Average"
    else:
        return "High"

y_multi = y.apply(grade_category)
X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(X, y_multi, test_size=0.2, random_state=42)
model_multi = DecisionTreeClassifier(max_depth=4, random_state=42)
model_multi.fit(X_train_m, y_train_m)

# page title
st.title("🎓 Student Performance Predictor")
st.write("Fill in the student details below to predict the final grade.")

st.header("Student Details")

col1, col2 = st.columns(2)

with col1:
    school     = st.selectbox("School",          [0, 1], format_func=lambda x: "GP" if x == 0 else "MS")
    sex        = st.selectbox("Sex",             [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
    age        = st.slider("Age",                15, 22, 17)
    address    = st.selectbox("Address",         [0, 1], format_func=lambda x: "Rural" if x == 0 else "Urban")
    famsize    = st.selectbox("Family Size",     [0, 1], format_func=lambda x: "GT3" if x == 0 else "LE3")
    reason     = st.selectbox("Reason",          [0, 1, 2, 3], format_func=lambda x: ["Course","Home","Other","Reputation"][x])
    traveltime = st.slider("Travel Time",        1, 4, 1)
    studytime  = st.slider("Study Time",         1, 4, 2)
    failures   = st.slider("Past Failures",      0, 3, 0)
    schoolsup  = st.selectbox("School Support",  [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

with col2:
    famsup     = st.selectbox("Family Support",  [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    paid       = st.selectbox("Paid Classes",    [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    activities = st.selectbox("Activities",      [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    internet   = st.selectbox("Internet",        [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    freetime   = st.slider("Free Time",          1, 5, 3)
    health     = st.slider("Health",             1, 5, 3)
    absences   = st.slider("Absences",           0, 30, 4)
    G1         = st.slider("First Period Grade", 0, 20, 10)
    G2         = st.slider("Second Period Grade",0, 20, 10)

if st.button("Predict"):
    new_student = pd.DataFrame([[
        school, sex, age, address, famsize, reason, traveltime,
        studytime, failures, schoolsup, famsup, paid, activities,
        internet, freetime, health, absences, G1, G2
    ]], columns=X.columns)

    score    = model_lr.predict(new_student)[0]
    result   = model_dt.predict(new_student)[0]
    category = model_multi.predict(new_student)[0]

    st.header("Results")
    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Grade",   f"{score:.1f} / 20")
    col2.metric("Pass / Fail",       "PASS" if result == 1 else "FAIL")
    col3.metric("Performance Level", category)

    if category == "High":
        st.success("Excellent! Keep it up ")
    elif category == "Average":
        st.warning("Good effort! A little more study will help ")
    else:
        st.error("Needs improvement. Focus on attendance and study time ")