import streamlit as st
import psycopg2
import pandas as pd
import numpy as np
import faiss
from google import genai
from streamlit_calendar import calendar
import base64
import matplotlib.pyplot as plt
from datetime import date, timedelta
from dotenv import load_dotenv
import os
import json
from main import extract_text_from_pdf
import time
from groq import Groq

load_dotenv()
Groq_API_KEY = os.getenv("Recruitment_API_KEY")
API_KEY = os.getenv("API_KEY")
db_password = os.getenv("DB_Password")

# PDF VIEW FUNCTION 
def get_pdf_display(file_path):
    try:
        with open(file_path, "rb") as f:
            pdf_bytes = f.read()

        base64_pdf = base64.b64encode(pdf_bytes).decode("utf-8")

        pdf_display = f"""
        <iframe src="data:application/pdf;base64,{base64_pdf}"
        width="700" height="500" type="application/pdf"></iframe>
        """

        return pdf_display
    except:
        return "Resume not found"

# DIALOG (POPUP) 
@st.dialog("Resume Viewer")
def show_resume(file_path, name):
    st.write(f"### {name}'s Resume")
    resume_html = get_pdf_display(file_path)
    st.markdown(resume_html, unsafe_allow_html=True)

#  CONFIG 
client = Groq(api_key = Groq_API_KEY)
genai_client = genai.Client(api_key = API_KEY)
index = faiss.read_index("faiss_index.index")

# DB CONNECTION 
def get_connection():
    return psycopg2.connect(
        host="localhost", 
        database="recruitment",
        user="postgres",
        password=db_password
    )

#  EMBEDDING 
def get_embedding(text):
    result = genai_client.models.embed_content(
        model="gemini-embedding-2-preview",
        contents=text
    )
    emb = np.array(result.embeddings[0].values, dtype="float32")
    norm = np.linalg.norm(emb)
    if norm != 0:
        emb = emb / norm
    return emb

# Skill extraction (LLM + cache)
@st.cache_data
def extract_jd_skills(job_desc):
    prompt = f"""
You are an expert technical recruiter.

Extract the most important CORE technical skills from the job description.

STRICT RULES:
1. Identify ONLY essential, high-level skills required for the role.
2. Skills can belong to ANY domain, such as:
   - Programming languages
   - Technical domains or fields
   - Frameworks (only if core to the role)
   - Tools or platforms (only if truly essential)

3. DO NOT include:
   - Libraries, packages, or minor tools
   - Repeated or similar terms
   - Generic words (developer, engineer, problem-solving, etc.)
   - Soft skills

4. Prefer broader, meaningful skills over specific implementations:
   - Example: choose "machine learning" instead of listing specific libraries
   - Example: choose "frontend development" instead of listing minor tools

5. Return ONLY the TOP 3 to 6 most important skills.

6. Normalize skill names where possible:
   - Expand abbreviations if needed (e.g., ML → machine learning)

OUTPUT FORMAT (STRICT JSON):
["skill1", "skill2", "skill3"]


    Job Description:
    {job_desc}
    """

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        temperature=0,
        messages=[{"role": "user", "content": prompt}]
    )

    text = response.choices[0].message.content.strip()

    try:
        start = text.find("[")
        end = text.rfind("]") + 1
        skills = json.loads(text[start:end])
        return [s.lower() for s in skills]
    except:
        return []


# Skill score calculation
def compute_skill_score(jd_skills, candidate_skills_str):
    candidate_skills = [s.strip().lower() for s in candidate_skills_str.split(",")]

    matched = []

    for jd_skill in jd_skills:
        for c_skill in candidate_skills:
            if jd_skill in c_skill or c_skill in jd_skill:
                matched.append(jd_skill)
                break

    if not jd_skills:
        return 0

    return (len(matched) / len(jd_skills)) * 100

#Match candidates code logic function, so we can reuse in tabs

def run_matching_pipeline(job_desc):
    jd_skills = extract_jd_skills(job_desc)
    print(jd_skills)
    if not jd_skills:
        st.warning(" Skill extraction failed. Continuing without skill filtering.")

    job_emb = get_embedding(job_desc).reshape(1, -1)

    top_dist, ids = index.search(job_emb, k=1)
    top_score = top_dist[0][0]
    radius = top_score * 0.7

    lims, distances, ids = index.range_search(job_emb, radius)

    results = []
    for i in range(lims[0], lims[1]):
        cid = int(ids[i])
        score = float(distances[i]) * 100
        results.append((cid, score))

    results = sorted(results, key=lambda x: x[1], reverse=True)

    candidate_pool = [r for r in results if r[1] > 40]  
    if not candidate_pool:
        st.warning("No candidates found")
        st.stop()
    
    conn = get_connection()
    cursor = conn.cursor()

    shortlisted_data = []
    ids_tuple = tuple([cid for cid, _ in candidate_pool])

    if len(ids_tuple) == 1:
        ids_tuple = f"({ids_tuple[0]})"
    cursor.execute(f"""
        SELECT id, name, email, skills, experience, combined_text, resume_path
        FROM candidates
        WHERE id IN {ids_tuple}
    """)

    rows = cursor.fetchall() 
    candidate_dict = {row[0]: row for row in rows}   

    # STEP 4: Evaluate ALL candidates in pool (NO early stopping)
    for cid, faiss_score in candidate_pool:
            if cid not in candidate_dict:
                print("Missing candidate:", cid)
                continue

            cid, name, email, skills, experience, combined_text, resume_path = candidate_dict[cid]
            # Skill score
            skill_score = compute_skill_score(jd_skills, skills)

            #  Filter weak candidates
            if jd_skills and skill_score < 30:
                faiss_score *= 0.85 

            # ✅ Build structured candidate text (NO resume parsing)
            candidate_text = f"""
            Skills: {skills}
            Experience: {experience} years

            Projects and Work:
            {combined_text}
            """

            prompt = f"""

        You are an expert technical recruiter.

        Your task is to evaluate how well a candidate matches a job description.

        EVALUATION GUIDELINES:

        1. Focus on CORE SKILLS:
        - Check if the candidate has the main required skills.
        - Do NOT penalize heavily for missing tools, libraries, or minor technologies.

        2. PROJECT EXPERIENCE (VERY IMPORTANT):
        - If the candidate has implemented relevant technologies in projects, treat it as valid experience.
        - Practical experience is as important as listed skills.

        3. FLEXIBLE MATCHING:
        - If the candidate matches most core skills OR shows strong related experience → consider them a good match.
        - Do NOT strictly reject based on missing keywords.

        4. EXPERIENCE LEVEL:
        - Consider internships and academic projects as valid experience for junior roles.
        - Slightly penalize if experience is far below requirement, but do not automatically reject.

        5. OVERALL THINKING:
        - Evaluate the candidate holistically like a human recruiter.
        - Prioritize capability over exact keyword matching.

        SCORING RULES:
        - 80–100 → Strong match (clearly suitable)
        - 60–79 → Good match (can be shortlisted)
        - 40–59 → Moderate match (borderline)
        - Below 40 → Weak match

        Job Description:
        {job_desc}

        Candidate Profile:
        {candidate_text}

        Return ONLY valid JSON:
        {{
            "match_score": number (0-100),
            "decision": "Shortlist" or "Reject"
        }}
        """    
            response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            temperature=0,
            messages=[
                {"role": "user", "content": prompt}
            ]
            )

            response_text = (response.choices[0].message.content or "").strip()
            try:
                start = response_text.find("{")
                end = response_text.rfind("}") + 1
                json_text = response_text[start:end]
                data = json.loads(json_text)

                llm_score = data.get("match_score", 0)
                decision = data.get("decision", "Reject")
            except:
                llm_score = 0
                decision = "Reject"
            if jd_skills:
                final_score = 0.5 * faiss_score + 0.4 * llm_score + 0.1 * skill_score
            else:
                final_score = 0.6 * faiss_score + 0.4 * llm_score

            if decision == "Shortlist" and final_score > 45:

                cursor.execute("""
                    UPDATE candidates
                    SET status='Shortlisted',                                   
                    match_score=%s
                    WHERE id=%s
                """, (final_score, cid))

                shortlisted_data.append({
                    "ID": cid,
                    "Name": name,
                    "Email": email,
                    "Skills": skills,
                    "Experience": experience,
                    "Match Score (%)": round(final_score, 2),
                    "Status": "Shortlisted",
                    "Resume" : resume_path
                })
            # if decision == "Reject":
            #     final_score = min(final_score, 50)    

            else:
                cursor.execute("""
                    UPDATE candidates
                    SET status='Rejected',
                    match_score=%s
                    WHERE id=%s
                """, (final_score, cid))

    conn.close()
    results_df = pd.DataFrame(shortlisted_data)
    return results_df

#display selected candidates 
def display_results(results_df, tab_name):
    st.subheader("Shortlisted Candidates")

    count = len(results_df)
    st.write(f"Total Shortlisted Candidates: {count}")
    for i, (_, row) in enumerate(results_df.iterrows()):
    # for _, row in results_df.iterrows():
        st.divider()
        col1, col2 = st.columns([3, 1])

        with col1:
            st.write(f"**Name:** {row['Name']}")
            st.write(f"**Email:** {row['Email']}")
            st.write(f"**Skills:** {row['Skills']}")
            st.write(f"**Experience:** {row['Experience']}")
            st.write(f"**Match Score:** {row['Match Score (%)']}%")

        with col2:
            if st.button("View Resume", key=f"resume_{tab_name}_{row['ID']}_{i}"):
                show_resume(row["Resume"], row["Name"])

#  SIDEBAR 
st.sidebar.title("Q Hire")
st.sidebar.header("HR DashBoard")
page = st.sidebar.radio(
    "Menu",
    ["Home", "Match Candidates", "Update Status", "Calendar", "Applicants", "Analysis and Insights"]
)

#  HOME Page
if page == "Home":
    st.title("Welcome to HR Dashboard")
    st.subheader("Schedule Overview")

    today = date.today()
    tomorrow = today + timedelta(days=1)

    conn = get_connection()

    df = pd.read_sql("""
        SELECT name, email,
            interview_date, interview_time,
            assessment_date, assessment_time
        FROM candidates
    """, conn)
    conn.close()

    #  SESSION STATE 
    if "show_today" not in st.session_state:
        st.session_state.show_today = False

    if "show_tomorrow" not in st.session_state:
        st.session_state.show_tomorrow = False

    #  FILTER DATA 
    today_list = []
    tomorrow_list = []

    for _, row in df.iterrows():

        # TODAY
        if row["interview_date"] == today:
            today_list.append(("Interview", row["name"], row["interview_time"]))

        if row["assessment_date"] == today:
            today_list.append(("Assessment", row["name"], row["assessment_time"]))

        # TOMORROW
        if row["interview_date"] == tomorrow:
            tomorrow_list.append(("Interview", row["name"], row["interview_time"]))

        if row["assessment_date"] == tomorrow:
            tomorrow_list.append(("Assessment", row["name"], row["assessment_time"]))

    #  COUNTS
    today_interviews = sum(1 for x in today_list if x[0] == "Interview")
    today_assessments = sum(1 for x in today_list if x[0] == "Assessment")

    tomorrow_interviews = sum(1 for x in tomorrow_list if x[0] == "Interview")
    tomorrow_assessments = sum(1 for x in tomorrow_list if x[0] == "Assessment")

    #  Dashboard (UI) 
    col1, col2 = st.columns(2)

    # TODAY 
    with col1:
        st.markdown("### Today")
        
        st.success(f"Interviews: {today_interviews}")
        st.info(f"Assessments: {today_assessments}")

        if st.button("View Today’s Schedule"):
            st.session_state.show_today = not st.session_state.show_today

    # TOMORROW 
    with col2:
        st.markdown("### Tomorrow")

        st.success(f"Interviews: {tomorrow_interviews}")
        st.info(f"Assessments: {tomorrow_assessments}")

        if st.button("View Upcoming"):
            st.session_state.show_tomorrow = not st.session_state.show_tomorrow

    #  SHOW TODAY DETAILS 
    if st.session_state.show_today:
        st.markdown("### Today’s Detailed Schedule")
        if not today_list:
            st.info("No events today")
        else:
            for event in today_list:
                with st.container():
                    # st.markdown("---")
                    st.divider()
                    st.write(f"{event[0]}")
                    st.write(f"{event[1]}")
                    st.write(f"{event[2]}")

    #  SHOW TOMORROW DETAILS 
    if st.session_state.show_tomorrow:
        st.markdown("### Tomorrow’s Schedule")
        if not tomorrow_list:
            st.info("No events tomorrow")
        else:
            for event in tomorrow_list:
                with st.container():
                    st.divider()
                    st.write(f" {event[0]}")
                    st.write(f" {event[1]}")
                    st.write(f" {event[2]}")       

 
#  MATCH CANDIDATES 
elif page == "Match Candidates":
    st.title("Match Candidates")
    tab1, tab2, tab3 = st.tabs(["Manual JD","Select Job","Add Job"])
    with tab1:
        st.subheader("Enter Job Description")

        job_desc = st.text_area("Paste Job Description")

        if st.button("Find Candidates (Manual)"):
            if job_desc:
                with st.spinner("Matching candidates..."):
                    results_df = run_matching_pipeline(job_desc)

                if results_df.empty:
                    st.warning("No candidates found")
    
                st.session_state["results_tab1"] = results_df        
            else:
                st.warning("Enter job description")
        if st.session_state.get("results_tab1") is not None:
            display_results(st.session_state["results_tab1"],"tab1")    
    with tab2:
        st.subheader("Select Job Role")

        conn = get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT id, role, description 
            FROM job_descriptions 
            WHERE status = 'Active'
        """)
        jobs = cursor.fetchall()

        if jobs:
            job_map = {job[1]: (job[0], job[2]) for job in jobs}

            # 🧠 STEP 1: Maintain selected role (fix rerun issue)
            if "selected_role" not in st.session_state:
                st.session_state.selected_role = list(job_map.keys())[0]

            selected_role = st.selectbox(
                "Select Role",
                list(job_map.keys()),
                index=list(job_map.keys()).index(st.session_state.selected_role)
            )

            # update session
            st.session_state.selected_role = selected_role

            selected_job_id, job_desc = job_map[selected_role]

            # 🧠 STEP 2: Reset edit mode when role changes
            if "last_selected_role" not in st.session_state:
                st.session_state.last_selected_role = None

            if st.session_state.last_selected_role != selected_role:
                st.session_state.edit_mode = False
                st.session_state.last_selected_role = selected_role

            # 🏷️ Show selected role
            st.write(f"### 💼 {selected_role}")

            # 🧠 STEP 3: View + Edit inside expander
            with st.expander("View / Edit Job Description"):

                st.write("### Current Description")
                st.write(job_desc)

                # ✏️ Edit button
                if st.button("✏️ Edit JD", key=f"edit_btn_{selected_job_id}"):
                    st.session_state.edit_mode = True

                # 📝 Edit mode
                if st.session_state.get("edit_mode", False):

                    updated_desc = st.text_area(
                        "Edit Job Description",
                        value=job_desc,
                        key=f"edit_jd_{selected_job_id}"
                    )

                    col1, col2 = st.columns(2)

                    # 💾 Save
                    with col1:
                        if st.button("💾 Save Changes", key=f"save_{selected_job_id}"):

                            cursor.execute("""
                                UPDATE job_descriptions
                                SET description = %s
                                WHERE id = %s
                            """, (updated_desc, selected_job_id))

                            conn.commit()

                            st.success("Job description updated!")

                            # reset edit mode
                            st.session_state.edit_mode = False

                            st.rerun()

                    # ❌ Cancel
                    with col2:
                        if st.button("❌ Cancel", key=f"cancel_{selected_job_id}"):
                            st.session_state.edit_mode = False
                            st.rerun()

            # 🔍 STEP 4: Matching
            if st.button("Find Candidates (Selected Job)"):

                with st.spinner("Matching candidates..."):
                    results_df = run_matching_pipeline(job_desc)

                if results_df.empty:
                    st.warning("No candidates found")

                st.session_state["results_tab2"] = results_df

            # 📊 STEP 5: Show results (only for Tab2)
            if st.session_state.get("results_tab2") is not None:
                display_results(st.session_state["results_tab2"], "tab2")

        else:
            st.warning("No jobs found. Add one in Tab 3")

        cursor.close()
        conn.close()
    with tab3:
        st.subheader("Add New Job")

        # 🔥 Show toast if exists
        if st.session_state.get("job_added_toast"):
            st.toast(st.session_state["job_added_toast"])
            st.session_state["job_added_toast"] = None

        # 🔥 Reset fields when tab loads
        if "reset_form" not in st.session_state:
            st.session_state.reset_form = True

        if st.session_state.reset_form:
            st.session_state["job_role"] = ""
            st.session_state["job_desc"] = ""
            st.session_state.reset_form = False

        role = st.text_input("Job Role", key="job_role")
        description = st.text_area("Job Description", key="job_desc")

        if st.button("Save Job"):
            if role and description:

                # 🔥 Normalize role (ADD THIS)
                role_normalized = role.strip().lower()

                conn = get_connection()
                cursor = conn.cursor()

                cursor.execute("""
                    INSERT INTO job_descriptions (role, description, status, role_normalized)
                    VALUES (%s, %s, 'Active', %s)
                    ON CONFLICT (role_normalized)
                    DO UPDATE SET
                        description = EXCLUDED.description,
                        status = 'Active'
                """, (role, description, role_normalized))

                conn.commit()
                cursor.close()
                conn.close()

                # ✅ Toast message
                st.session_state["job_added_toast"] = f"'{role}' added/updated successfully 🎉"

                # 🔥 Reset form
                st.session_state.reset_form = True

                st.rerun()

            else:
                st.warning("Please fill all fields")
    # with tab3:
    #     st.subheader("Add New Job")

    #     # 🔥 Reset fields when tab loads
    #     if "reset_form" not in st.session_state:
    #         st.session_state.reset_form = True

    #     if st.session_state.reset_form:
    #         st.session_state["job_role"] = ""
    #         st.session_state["job_desc"] = ""
    #         st.session_state.reset_form = False

    #     role = st.text_input("Job Role", key="job_role")
    #     description = st.text_area("Job Description", key="job_desc")
       
    #     if st.button("Save Job"):
    #         if role and description:
    #             conn = get_connection()
    #             cursor = conn.cursor()

    #             cursor.execute("""
    #                 INSERT INTO job_descriptions (role, description, status)
    #                 VALUES (%s, %s, 'Active')
    #             """, (role, description))

    #             conn.commit()
    #             cursor.close()
    #             conn.close()

    #             st.success("Job added successfully!")

    #             # 🔥 Reset after saving
    #             st.session_state.reset_form = True
    #             st.rerun()

    #         else:
    #             st.warning("Please fill all fields")
    #         print("Button clicked")    
    

#  UPDATE STATUS page
elif page == "Update Status":
    st.title("Schedule Interviews / Assessments")
    conn = get_connection()
    df = pd.read_sql("""
        SELECT id, name, email, match_score
        FROM candidates
        WHERE status='Shortlisted'
    """, conn)

    if df.empty:
        st.warning("No shortlisted candidates")

    else:
        for _, row in df.iterrows():
            st.divider()
            col1, col2, col3 = st.columns([3, 2, 2])
            col1.write(f"{row['name']}")
            col1.write(f"{row['email']}")
            col1.write(f"Score: {row['match_score']}")

            stage = col2.selectbox(
                "Stage",
                ["Interview Scheduled", "Assessment Scheduled"],
                key=f"stage_{row['id']}"
            )

            date = col2.date_input("Select Date", key=f"date_{row['id']}")
            time = col2.time_input("Select Time", key=f"time_{row['id']}")

            final_status = col3.selectbox(
                "Final Status",
                ["Shortlisted", "Selected", "Rejected"],
                key=f"status_{row['id']}"
            )

            if st.button(f"Update {row['id']}"):
                cursor = conn.cursor()
                if stage == "Interview Scheduled":
                    cursor.execute("""
                        UPDATE candidates
                        SET stage=%s,
                            interview_date=%s,
                            interview_time=%s,
                            status=%s
                        WHERE id=%s
                    """, (stage, date, time, final_status, row["id"]))

                else:
                    cursor.execute("""
                        UPDATE candidates
                        SET stage=%s,
                            assessment_date=%s,
                            assessment_time=%s,
                            status=%s
                        WHERE id=%s
                    """, (stage, date, time, final_status, row["id"]))

                conn.commit()
                cursor.close()

                st.success(f"Updated {row['name']}")
    conn.close()

#  CALENDAR Page
elif page == "Calendar":
    st.title("Interview & Assessment Calendar")
    conn = get_connection()
    df = pd.read_sql("""
        SELECT id, name, email, stage,
               interview_date, interview_time,
               assessment_date, assessment_time,
               match_score
        FROM candidates
        WHERE stage IS NOT NULL
    """, conn)
    conn.close()

    #  SESSION STATE 
    if "selected_event" not in st.session_state:
        st.session_state.selected_event = None

    #  BUILD EVENTS 
    events = []

    for _, row in df.iterrows():
        if row["stage"] == "Interview Scheduled" and row["interview_date"] and row["interview_time"]:
            events.append({
                "title": f"Interview - {row['name']}",
                "start": f"{row['interview_date']}T{row['interview_time']}",
                "color": "green",
                "extendedProps": {
                    "id": row["id"],
                    "name": row["name"],
                    "email": row["email"],
                    "type": "Interview",
                    "score": row["match_score"]
                }
            })

        if row["stage"] == "Assessment Scheduled" and row["assessment_date"] and row["assessment_time"]:
            events.append({
                "title": f"Assessment - {row['name']}",
                "start": f"{row['assessment_date']}T{row['assessment_time']}",
                "color": "blue",
                "extendedProps": {
                    "id": row["id"],
                    "name": row["name"],
                    "email": row["email"],
                    "type": "Assessment",
                    "score": row["match_score"]
                }
            })

    # CALENDAR 
    calendar_options = {
        "initialView": "dayGridMonth",
        "height": 650,
        "dayMaxEvents": True,
        "headerToolbar": {
            "left": "prev,next today",
            "center": "title",
            "right": "dayGridMonth,timeGridWeek,timeGridDay"
        }
    }
    calendar_data = calendar(events=events, options=calendar_options)
        # Handle clicks properly
    if calendar_data and "eventClick" in calendar_data:
        st.session_state.selected_event = calendar_data["eventClick"]["event"]

    elif calendar_data and "dateClick" in calendar_data:
        st.session_state.selected_event = None
    #  DIALOG 
    if st.session_state.selected_event:

        event = st.session_state.selected_event
        props = event["extendedProps"]

        @st.dialog("Manage Event")
        def manage_event():
            st.subheader(f"{props['type']} Details")
            st.write(f"Name: {props['name']}")
            st.write(f"Email: {props['email']}")
            st.write(f"Match Score: {props['score']}")

            #  RESCHEDULE 
            new_date = st.date_input("New Date")
            new_time = st.time_input("New Time")

            col1, col2 = st.columns(2)

            # RESCHEDULE BUTTON 
            if col1.button("Reschedule"):

                conn = get_connection()
                cursor = conn.cursor()

                if props["type"] == "Interview":
                    cursor.execute("""
                        UPDATE candidates
                        SET interview_date=%s,
                            interview_time=%s
                        WHERE id=%s
                    """, (new_date, new_time, props["id"]))
                else:
                    cursor.execute("""
                        UPDATE candidates
                        SET assessment_date=%s,
                            assessment_time=%s
                        WHERE id=%s
                    """, (new_date, new_time, props["id"]))
                conn.commit()
                cursor.close()
                conn.close()

                st.success("Rescheduled successfully ")
                st.session_state.selected_event = None
                st.rerun()

            #  CANCEL BUTTON 
            if col2.button("Cancel Event"):
                conn = get_connection()
                cursor = conn.cursor()

                if props["type"] == "Interview":
                    cursor.execute("""
                        UPDATE candidates
                        SET interview_date=NULL,
                            interview_time=NULL,
                            stage=NULL
                        WHERE id=%s
                    """, (props["id"],))
                else:
                    cursor.execute("""
                        UPDATE candidates
                        SET assessment_date=NULL,
                            assessment_time=NULL,
                            stage=NULL
                        WHERE id=%s
                    """, (props["id"],))

                conn.commit()
                cursor.close()
                conn.close()

                st.warning("Event Cancelled ")
                st.session_state.selected_event = None
                st.rerun()

        manage_event()
#Applicants 
elif page == "Applicants":     
    st.title("Applicants")
    search = st.text_input("Search by Name, Email, or Skills", key="search")
     #  SESSION STATE 
    default_values = {
        "search": "",
        "skills": "",
        "status": "All",
        "experience": (0, 10),
        "selected": None,
        "apply_filters" : False
    }
    for key, value in default_values.items():
        if key not in st.session_state:
            st.session_state[key] = value

    conn = get_connection()
    df = pd.read_sql("SELECT * FROM candidates", conn)
    conn.close()

    #  LAYOUT 
    col1, col2 = st.columns([1, 3])
    #  FILTERS 
    with col1:
        st.subheader("Filters")

        temp_experience = st.slider(
            "Experience (Years)",
            0, 20,
            st.session_state["experience"]
        )
        temp_skills = st.text_input(
            "Skills (comma separated)",
            value=st.session_state["skills"]
        )
        temp_status = st.selectbox(
            "Status",
            ["All", "Shortlisted", "Not Shortlisted","Selected", "Rejected"],
            index=["All", "Shortlisted", "Not Shortlisted", "Selected", "Rejected"].index(st.session_state["status"])
        )

            # APPLY FILTERS BUTTON
        if st.button("Apply Filters"):
            st.session_state["experience"] = temp_experience
            st.session_state["skills"] = temp_skills
            st.session_state["status"] = temp_status
            st.session_state["filters_applied"] = True

        if st.button("Clear Filters"):
            st.session_state.update({
                "experience" : (0, 10),
                "skills" : "",
                "status" : "All",
                "filters_applied" : False
            })
           
            st.rerun()

    #  FILTER LOGIC 
    filtered_df = df.copy()
    if st.session_state.get("search"):
        query = st.session_state["search"].strip().lower()
    
        filtered_df = filtered_df[
            filtered_df["name"].astype(str).str.lower().str.contains(query, na=False) |
            filtered_df["email"].astype(str).str.lower().str.contains(query, na=False) |
            filtered_df["skills"].astype(str).str.lower().str.contains(query, na=False)
        ]
    if st.session_state.get("filters_applied", False):
        skills_list = [s.strip().lower() for s in st.session_state["skills"].split(",") if s ] 

        # Skills (OR logic)
        if skills_list:
            filtered_df = filtered_df[
                filtered_df["skills"].str.lower().apply(
                    lambda x: any(skill in x for skill in skills_list)
                )
            ]

        # Experience
        filtered_df = filtered_df[
            (filtered_df["experience"] >= st.session_state["experience"][0]) &
            (filtered_df["experience"] <= st.session_state["experience"][1])
        ]

        # Status
        if st.session_state["status"] != "All":
            filtered_df = filtered_df[filtered_df["status"] == st.session_state["status"]]

    #  CANDIDATE LIST 
    with col2:
        st.subheader("Candidates Details")
        if filtered_df.empty:
            st.write("No candidates found")
        else:
            for _, row in filtered_df.iterrows():
                with st.container():
                    st.divider()

                    colA, colB = st.columns([3, 1])
                    #  LEFT SIDE 
                    with colA:
                        st.subheader(f"{row['name']}")
                        st.write(f"{row['email']}")
                        st.write(f" Skills: {row['skills']}")

                        colX, colY, colZ = st.columns(3)
                        with colX:
                            st.write(f"**Experience** : {row['experience']} yrs")
                        with colY:
                            if "match_score" in filtered_df.columns:
                                st.write(f"**score** : {row['match_score']}")
                        with colZ:
                            if "status" in filtered_df.columns:
                                status_color = {
                                    "Shortlisted": "🟢",
                                    "Rejected": "🔴",
                                    "Selected": "🟣",
                                    "Applied": "🟡"
                                }
                                st.write(f"{status_color.get(row['status'], '')} {row['status']}")
                    #  RIGHT SIDE 
                    with colB:

                        if st.button(" Resume", key=f"resume_{row['id']}"):
                            show_resume(row["resume_path"], row["name"])    

elif page == "Analysis and Insights":
    st.title("Insights & Analytics")

    conn = get_connection()
    df = pd.read_sql("SELECT * FROM candidates", conn)
    conn.close()

    if df.empty:
        st.warning("No data available")
        st.stop()

    #  PIPELINE METRICS 
    st.subheader("Pipeline Overview")
    total_applied = len(df)
    selected = (df["status"] == "Selected").sum()
    rejected = (df["status"] == "Rejected").sum()

    # Cumulative shortlisted (includes next stages)
    shortlisted = df[df["status"].isin([
        "Shortlisted",
        "Selected",
        "Rejected"
    ])].shape[0]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Applied", total_applied)
    col2.metric("Shortlisted", shortlisted)
    col3.metric("Selected", selected)
    col4.metric("Rejected", rejected)

    st.subheader("Pipeline Overview (Bar Chart)")

    #  DATA 
    stages = ["Applied", "Shortlisted", "Selected", "Rejected"]
    counts = [total_applied,shortlisted, selected,  rejected]

    #  PLOT 
    fig, ax = plt.subplots()
    ax.bar(stages, counts)
    ax.set_xlabel("Stages")
    ax.set_ylabel("Number of Candidates")
    ax.set_title("Hiring Pipeline Overview")
    for i, v in enumerate(counts):
        ax.text(i, v, str(v), ha='center', va='bottom')
    #  SHOW 
    st.pyplot(fig)
     
    st.subheader("Complete Data")
    st.dataframe(df, width="content") 
    
       