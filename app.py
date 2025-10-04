import streamlit as st
import face_recognition
import cv2
import numpy as np
import pandas as pd
import pickle
import os
from datetime import datetime
from PIL import Image
import io

# File paths
EXCEL_FILE = "attendance.xlsx"
ENCODINGS_FILE = "face_encodings.pkl"
STUDENTS_FILE = "students.xlsx"  # For student info

# Initialize session state
if 'encodings' not in st.session_state:
    st.session_state.encodings = {}
if 'students_df' not in st.session_state:
    st.session_state.students_df = pd.DataFrame(columns=['ID', 'Name', 'Photo_Path'])
if 'attendance_df' not in st.session_state:
    st.session_state.attendance_df = pd.DataFrame()

@st.cache_data
def load_encodings():
    if os.path.exists(ENCODINGS_FILE):
        with open(ENCODINGS_FILE, 'rb') as f:
            return pickle.load(f)
    return {}

@st.cache_data
def load_students():
    if os.path.exists(STUDENTS_FILE):
        return pd.read_excel(STUDENTS_FILE)
    return pd.DataFrame(columns=['ID', 'Name', 'Photo_Path'])

@st.cache_data
def load_attendance():
    if os.path.exists(EXCEL_FILE):
        return pd.read_excel(EXCEL_FILE, sheet_name=None)  # Load all sheets
    return {}

def save_encodings(encodings):
    with open(ENCODINGS_FILE, 'wb') as f:
        pickle.dump(encodings, f)

def save_students(df):
    df.to_excel(STUDENTS_FILE, index=False)

def save_attendance(attendance_data, date_str):
    if os.path.exists(EXCEL_FILE):
        with pd.ExcelWriter(EXCEL_FILE, mode='a', if_sheet_exists='replace', engine='openpyxl') as writer:
            for sheet, df in attendance_data.items():
                df.to_excel(writer, sheet_name=sheet, index=False)
    else:
        with pd.ExcelWriter(EXCEL_FILE, engine='openpyxl') as writer:
            for sheet, df in attendance_data.items():
                df.to_excel(writer, sheet_name=sheet, index=False)

def register_student(name, student_id, photo_bytes):
    # Save photo temporarily
    photo_path = f"photos/{student_id}.jpg"
    os.makedirs("photos", exist_ok=True)
    image = Image.open(io.BytesIO(photo_bytes))
    image.save(photo_path)

    # Encode face
    image_rgb = face_recognition.load_image_file(photo_path)
    encoding = face_recognition.face_encodings(image_rgb)[0]  # Assume one face

    # Update encodings and students
    st.session_state.encodings[student_id] = encoding
    new_row = pd.DataFrame({'ID': [student_id], 'Name': [name], 'Photo_Path': [photo_path]})
    st.session_state.students_df = pd.concat([st.session_state.students_df, new_row], ignore_index=True)

    save_encodings(st.session_state.encodings)
    save_students(st.session_state.students_df)
    st.success(f"Registered {name} (ID: {student_id})")

def mark_attendance(test_image_bytes):
    test_image = Image.open(io.BytesIO(test_image_bytes))
    test_rgb = np.array(test_image.convert('RGB'))
    test_encoding = face_recognition.face_encodings(test_rgb)[0]  # Assume one face

    today = datetime.now().strftime("%Y-%m-%d")
    date_str = today.replace("-", "")  # e.g., 20231005 for sheet name

    # Find match
    for student_id, known_encoding in st.session_state.encodings.items():
        matches = face_recognition.compare_faces([known_encoding], test_encoding, tolerance=0.6)
        if matches[0]:
            name = st.session_state.students_df[st.session_state.students_df['ID'] == student_id]['Name'].iloc[0]
            
            # Update attendance
            if date_str not in st.session_state.attendance_df.columns:
                st.session_state.attendance_df[date_str] = 'Absent'
            st.session_state.attendance_df.loc[st.session_state.attendance_df['ID'] == student_id, date_str] = 'Present'
            
            # Save to Excel (merged records)
            attendance_dict = load_attendance()
            if date_str not in attendance_dict:
                today_df = st.session_state.students_df[['ID', 'Name']].copy()
                today_df[date_str] = 'Absent'
                today_df.loc[today_df['ID'] == student_id, date_str] = 'Present'
                attendance_dict[date_str] = today_df
            else:
                today_df = attendance_dict[date_str]
                today_df.loc[today_df['ID'] == student_id, date_str] = 'Present'
                attendance_dict[date_str] = today_df
            save_attendance(attendance_dict, date_str)
            
            st.success(f"Attendance marked for {name} (ID: {student_id}) on {today}")
            return True
    st.error("No match found. Please register or try again.")
    return False

def display_performance():
    if os.path.exists(EXCEL_FILE):
        attendance_dict = load_attendance()
        if attendance_dict:
            # Summary sheet for performance
            summary_df = pd.DataFrame()
            for date, df in attendance_dict.items():
                present_count = (df[date] == 'Present').sum()
                total = len(df)
                pct = (present_count / total) * 100 if total > 0 else 0
                summary_row = pd.DataFrame({'Date': [date], 'Present': [present_count], 'Total': [total], 'Percentage': [f"{pct:.1f}%"]})
                summary_df = pd.concat([summary_df, summary_row], ignore_index=True)
            
            st.subheader("Real-Time Performance Dashboard")
            st.dataframe(summary_df)
            
            # Per-student stats
            if 'summary' not in attendance_dict:
                # Compute per-student (append if needed)
                all_df = pd.DataFrame()
                for date, df in attendance_dict.items():
                    all_df = pd.concat([all_df, df.set_index('ID')], axis=1, join='outer').fillna('Absent')
                all_df.reset_index(inplace=True)
                all_df['Total Present'] = all_df.iloc[:, 2:].apply(lambda row: (row == 'Present').sum(), axis=1)
                all_df['Total Days'] = all_df.iloc[:, 2:-1].shape[1]
                all_df['Attendance %'] = (all_df['Total Present'] / all_df['Total Days']) * 100
                attendance_dict['summary'] = all_df[['ID', 'Name', 'Total Present', 'Total Days', 'Attendance %']]
                save_attendance(attendance_dict, 'summary')
            
            st.subheader("Student-Wise Performance")
            st.dataframe(attendance_dict.get('summary', pd.DataFrame()))
        else:
            st.info("No attendance data yet. Mark some attendance first.")

# Streamlit App
st.set_page_config(page_title="Facial Recognition Attendance System", layout="wide")

st.title("College Facial Recognition Attendance System")

# Load data on startup
st.session_state.encodings = load_encodings()
st.session_state.students_df = load_students()
st.session_state.attendance_df = pd.DataFrame(st.session_state.students_df[['ID', 'Name']])

# Sidebar for navigation
page = st.sidebar.selectbox("Choose Action", ["Register Student", "Mark Attendance", "View Performance"])

if page == "Register Student":
    st.header("Register New Student")
    name = st.text_input("Student Name")
    student_id = st.text_input("Student ID (unique)")
    photo = st.camera_input("Take/Upload Photo")  # Uses device camera
    
    if st.button("Register") and name and student_id and photo:
        register_student(name, student_id, photo.getvalue())

elif page == "Mark Attendance":
    st.header("Mark Attendance (Take Snapshot)")
    test_photo = st.camera_input("Take Photo for Recognition")
    
    if st.button("Submit Attendance") and test_photo:
        mark_attendance(test_photo.getvalue())
    
    # Optional: Local webcam extension (run this separately for continuous video)
    if st.checkbox("Run Local Webcam Mode (Advanced - Copy to Local Script)"):
        st.code("""
# local_webcam.py - Run locally with: python local_webcam.py
import cv2
cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb)
    for enc in encodings:
        # Match logic as above
        pass
    cv2.imshow('Webcam', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
        """)

elif page == "View Performance":
    display_performance()

# Footer
st.sidebar.markdown("---")
st.sidebar.info("Deployed on Streamlit Cloud. Refresh for real-time updates.")
