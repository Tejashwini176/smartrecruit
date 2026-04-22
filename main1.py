import os
import fitz 
import pandas as pd
import numpy as np
import faiss
import psycopg2
from google import genai
import json
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
Groq_API_KEY = os.getenv("Recruitment_API_KEY")
API_KEY = os.getenv("API_KEY")
db_password = os.getenv("DB_Password")

genai_client = genai.Client(api_key = API_KEY)
groq_client = Groq(api_key = Groq_API_KEY)

RESUME_FOLDER = "data/resumes"
CSV_PATH = "data/csv/candidates.csv"
FAISS_INDEX_PATH = "faiss_index.index"

def extract_text_from_pdf(path):
    text = ""
    with fitz.open(path) as doc:
        for page in doc:
            text += page.get_text()        
    return text

def extract_details_llm(text):
    prompt = f"""
    Extract structured information from the resume.

    STRICT RULES:
    1. NAME & EMAIL
    - Extract full name and email accurately.
    2. EXPERIENCE
    - Return total experience as a NUMBER (years).
    - If fresher, return 0.
    3. TECHNICAL SKILLS (VERY IMPORTANT)
    Extract CORE TECHNICAL SKILLS from the ENTIRE resume (not just the skills section).

    INCLUDE:
    - Programming languages, domains, databases, core frameworks/technologies

    EXCLUDE:
    - Soft skills (teamwork, communication, etc.)
    - Generic terms (developer, engineer)
    - Low-level libraries/tools (TensorFlow, Pandas, NumPy, etc.)

    SMART RULE:
    - If a technology is used in projects/work, treat it as a skill
    - Prefer high-level skills (e.g., "machine learning" instead of specific libraries)

    NORMALIZE:
    - ML → machine learning
    - AI → artificial intelligence
    - DL → deep learning

    OUTPUT:
    - JSON list only
    - 3 to 8 skills
    - lowercase, no duplicates

    4. WORK EXPERIENCE
    Extract ALL jobs:

    For each job:
    - role
    - company
    - duration
    - description (what they did, technologies used, impact)

    DO NOT mix with personal projects.

    5. PROJECTS 
    Extract ONLY standalone projects (college/personal).

    For each project include:
    - title
    - description
    - technologies_used (list)

    Focus on:
    - What was built
    - What technologies were used

    OUTPUT RULES
    - Return ONLY valid JSON
    - Use double quotes only
    - No explanation
    - If missing, return empty list or 0

    OUTPUT FORMAT
    {{
        "name": "",
        "email": "",
        "experience": 0,
        "skills": [],
        "work_experience": [
            {{
                "role": "",
                "company": "",
                "duration": "",
                "description": ""
            }}
        ],
        "projects": [
            {{
                "title": "",
                "description": "",
                "technologies_used": []
            }}
        ]
    }}

    Resume:
    {text[:6000]}
    """
    response = groq_client.chat.completions.create(
    model="llama-3.1-8b-instant",
    temperature=0,
    messages=[
        {"role": "user", "content": prompt}
    ]
    )


    try:
        response_text = response.choices[0].message.content.strip() 

        # Extract only JSON part
        start = response_text.find("{")
        end = response_text.rfind("}") + 1
        if start != -1 and end != -1:
            json_text = response_text[start:end]
            data = json.loads(json_text)

    except Exception as e:
        print("LLM parsing error:", e)
        data = {
            "name": "",
            "email": "",
            "experience": 0,
            "skills": [],
            "work_experience": [],
            "projects": []
        }
    return data


def build_candidate_dataframe(resume_folder):
    data = []
    for file in os.listdir(resume_folder):
        if file.endswith(".pdf"):
            path = os.path.join(resume_folder, file)
            text = extract_text_from_pdf(path) 
            details = extract_details_llm(text)

            name = details.get("name", "")
            email = details.get("email","")
            try:
                experience = float(details.get("experience", 0))
            except:
                experience = 0.0
                
            skills_list = details.get("skills",[])
            skills = ", ".join(skills_list) 
            work_experience = details.get("work_experience", [])
            projects = details.get("projects", [])
            combined_text = f"""
            Skills: {skills}
            Work Experience: {work_experience}
            Projects: {projects}
            """
            data.append({
                "name": name,
                "email": email,
                "experience": experience,
                "skills": skills,
                "work_experience": json.dumps(work_experience), 
                "projects": json.dumps(projects), 
                "resume_path": path,
                "combined_text": combined_text,
                "full_text": text 
            })
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    df = pd.DataFrame(data)
    df.to_csv(CSV_PATH, index=False)
    return df

def insert_candidates_to_db(df, conn):
    cursor = conn.cursor()    
    try:
        for idx, row in df.iterrows():
            cursor.execute("""
                INSERT INTO candidates (name, email, experience, skills, work_experience, projects, resume_path,combined_text, status)
                VALUES (%s, %s, %s, %s, %s, %s, %s,%s, %s)
                ON CONFLICT (email)
                DO UPDATE SET
                    name = EXCLUDED.name,
                    experience = EXCLUDED.experience,
                    skills = EXCLUDED.skills,
                    work_experience = EXCLUDED.work_experience,
                    projects = EXCLUDED.projects,
                    resume_path = EXCLUDED.resume_path,
                    status = EXCLUDED.status,
                    combined_text = EXCLUDED.combined_text;                       
            """, (
                row['name'], row['email'],row['experience'],row['skills'],row['work_experience'], row['projects'] , row['resume_path'], row['combined_text'],"Applied"))
        conn.commit()
    except Exception as e:
        conn.rollback()
        print("DB Error:", e)
    finally :        
        cursor.close()

def get_embedding(combined_text):
    result = genai_client.models.embed_content(model="gemini-embedding-2-preview",contents=combined_text)
    emb = np.array(result.embeddings[0].values, dtype="float32")
    norm = np.linalg.norm(emb)
    if norm != 0:
        emb = emb / norm        
    return emb

def generate_faiss_index(df):
    embeddings = [get_embedding(text) for text in df['combined_text']]
    embeddings = np.array(embeddings).astype("float32") 
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index = faiss.IndexIDMap(index)
    ids = df["id"].values.astype("int64")
    index.add_with_ids(embeddings, ids)
    faiss.write_index(index, FAISS_INDEX_PATH)
    return index


if __name__ == "__main__":

    force_refresh = True        
    print(" Checking for existing CSV...")

    conn = psycopg2.connect(
        host="localhost",
        database="recruitment",
        user="postgres",
        password= db_password
    )

    if os.path.exists(CSV_PATH) and not force_refresh:
        print(" CSV found! Loading existing data (Skipping LLM extraction)...")
        df = pd.read_csv(CSV_PATH)
        df["work_experience"] = df["work_experience"].apply(json.loads)
        df["projects"] = df["projects"].apply(json.loads)
        # for _, row in df.iterrows():
        #     insert_candidates_to_db(row)
    else:
        print(" No CSV found. Extracting resumes using LLM...")
        df = build_candidate_dataframe(RESUME_FOLDER)
        print(" CSV file created!")

    print(" Inserting candidates into database")
    insert_candidates_to_db(df, conn)

    df_db = pd.read_sql("""
        SELECT id, combined_text
        FROM candidates
    """, conn)

    index = generate_faiss_index(df_db)

    # insert_candidates_to_db(df, conn)
    print("Data inserted into DB!")
    print(" Generating FAISS embeddings.")
    # index = generate_faiss_index(df)
    print(" FAISS index created and stored!")

    conn.close()
