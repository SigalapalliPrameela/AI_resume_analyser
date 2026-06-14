from flask import Flask, render_template, request
import os
import pdfplumber
from docx import Document
from skills import skills_list
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from werkzeug.utils import secure_filename

#create flask
app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"]=UPLOAD_FOLDER

#Extract text from PDF file

def extract_pdf_text(path):
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text += page_text + "\n"
    return text.lower()

#Extract text from docx

def extract_doc_text(path):
    doc = Document(path)
    text = "".join([paragraph.text for paragraph in doc.paragraphs])
    return text.lower()

# Extract the skills
def extract_skills(text):
    found_skills=[]
    for skill in skills_list:
        if skill.lower() in text:
            found_skills.append(skill)

    return list(set(found_skills))


# match score
def calculate_similarity(resume , jd):
    text = [resume,jd]
    cv=CountVectorizer()
    matrix = cv.fit_transform(text)
    similarity = cosine_similarity(matrix)[0][1]
    return round(similarity*100,2)

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    if request.method == 'POST':
        jd = request.form.get("job_description", "")
        file = request.files.get("resume")

        if not file or file.filename == "":
            return render_template("index.html", result={"error": "No file uploaded"})

        # ensure upload folder exists
        os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        # read resume text depending on extension
        fname = filename.lower()
        if fname.endswith(".pdf"):
            resume_text = extract_pdf_text(filepath)
        elif fname.endswith(".docx"):
            resume_text = extract_doc_text(filepath)
        else:
            return render_template("index.html", result={"error": "Unsupported file type"})

        # skills extraction
        resume_skills = extract_skills(resume_text)
        jd_skills = extract_skills(jd.lower())

        # missing_skills
        missing_skills = sorted(list(set(jd_skills) - set(resume_skills)))

        # similarity score
        try:
            score = calculate_similarity(resume_text, jd)
        except Exception:
            score = 0.0

        result = {
            "resume_skills": resume_skills,
            "jd_skills": jd_skills,
            "missing_skills": missing_skills,
            "score": score,
            "filename": filename,
        }

    return render_template("index.html", result=result)

if __name__=="__main__":
    app.run(debug=True)

#run the application
