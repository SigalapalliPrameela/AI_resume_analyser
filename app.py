import os
import re
import string
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import pdfplumber
from docx import Document

# Machine learning & NLP
import spacy
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from skills import skills_list

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    from spacy.cli import download
    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

# Load NLTK datasets
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab")

# Create Flask app
app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Extract text from PDF file (preserving original casing for NLP)
def extract_pdf_text(path):
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text += page_text + "\n"
    return text

# Extract text from DOCX (preserving original casing for NLP)
def extract_doc_text(path):
    doc = Document(path)
    text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
    return text

# Helper to check if a specific skill is matched in the text with proper boundaries
def match_skill(skill, text_lower):
    escaped = re.escape(skill.lower())
    # If the skill ends in a special non-word character (like C++, C#, .NET, Node.js),
    # use space/punctuation boundaries. Otherwise, use standard word boundaries.
    if re.match(r'.*[\+\#\.]', skill) or skill.lower().endswith('.js'):
        pattern = r'(?:^|\s|[.,;:?!()\[\]{}])' + escaped + r'(?:$|\s|[.,;:?!()\[\]{}])'
    else:
        pattern = r'\b' + escaped + r'\b'
    return bool(re.search(pattern, text_lower))

# Extract skills using the static list
def extract_static_skills(text_lower):
    found_skills = []
    for skill in skills_list:
        if match_skill(skill, text_lower):
            found_skills.append(skill)
    return found_skills

# Extract proper nouns and noun phrases dynamically from Job Description
def extract_dynamic_keywords(text):
    # Run NLP on the text
    doc = nlp(text)
    keywords = set()
    
    # 1. Look for noun chunks that are not stop words
    for chunk in doc.noun_chunks:
        chunk_text = chunk.text.strip().lower()
        # Keep chunks of 2-3 words that don't contain stopwords and are alphabetic
        words = [w.text.lower() for w in chunk if not w.is_stop and (w.is_alpha or '+' in w.text or '#' in w.text or '.' in w.text)]
        if 2 <= len(words) <= 3:
            keywords.add(" ".join(words))
            
    # 2. Look for Proper Nouns (PROPN) that are single words
    for token in doc:
        if token.pos_ in ("PROPN") and not token.is_stop and (token.is_alpha or '+' in token.text or '#' in token.text or '.' in token.text):
            if len(token.text) > 2: # Ignore short terms unless specific
                keywords.add(token.text.lower())
                
    # Filter keywords to make sure they aren't generic terms
    generic_words = {
        "candidate", "requirement", "description", "experience", "role", "responsibility",
        "job", "team", "year", "years", "skills", "ability", "knowledge", "company",
        "work", "position", "opportunity", "qualification", "degree", "success", "support",
        "duties", "qualifications", "responsibilities", "requirements", "benefit", "benefits",
        "salary", "compensation", "environment", "business", "service", "services", "product",
        "expert", "expertise", "industry", "practice", "project", "projects", "client", "clients",
        "hands", "hand", "background"
    }
    
    filtered_keywords = []
    for kw in keywords:
        # Check if the keyword consists only of generic words
        kw_parts = kw.split()
        if any(part in generic_words for part in kw_parts):
            continue
        # Only add keywords if they are not entirely numeric
        if kw.replace(" ", "").isdigit():
            continue
        filtered_keywords.append(kw)
        
    return list(set(filtered_keywords))

# Extract all keywords from Job Description
def extract_all_jd_keywords(jd_text):
    # Static skills
    static_skills = extract_static_skills(jd_text.lower())
    # Dynamic noun phrases / proper nouns
    dynamic_skills = extract_dynamic_keywords(jd_text)
    # Combine and deduplicate
    all_jd_skills = list(set(static_skills + dynamic_skills))
    
    # Filter redundant sub-keywords (e.g. discard "learning" if "machine learning" is present)
    # unless the shorter keyword is in our static skills list (like "python" in "senior python developer")
    cleaned_skills = []
    sorted_skills = sorted(all_jd_skills, key=len, reverse=True)
    
    for skill in sorted_skills:
        if len(skill.split()) == 1:
            # Check if it is a sub-word of any longer skill in the list
            is_sub = False
            for other_skill in sorted_skills:
                if len(other_skill.split()) > 1 and skill in other_skill.split():
                    is_sub = True
                    break
            
            # If it is a sub-word, only keep it if it's in our static skills list
            if is_sub and skill not in skills_list:
                continue
                
        cleaned_skills.append(skill)
        
    return sorted(list(set(cleaned_skills)))

# Extract skills from Resume
def extract_resume_skills(resume_text, jd_skills_list):
    # Extract static skills
    resume_static = extract_static_skills(resume_text.lower())
    
    # Also search for any specific skills found in the JD (dynamic or static)
    resume_matched_jd_skills = []
    for skill in jd_skills_list:
        if match_skill(skill, resume_text.lower()):
            resume_matched_jd_skills.append(skill)
            
    # Combine and deduplicate
    all_resume_skills = list(set(resume_static + resume_matched_jd_skills))
    return sorted(all_resume_skills)

# Clean and lemmatize text for semantic similarity
def preprocess_text(text):
    # Translate table to remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Parse with spaCy
    doc = nlp(text.lower())
    # Keep alphabetic tokens that are not stop words
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]
    return " ".join(tokens)

# Calculate Cosine Similarity of TF-IDF vectors
def calculate_semantic_similarity(resume_text, jd_text):
    clean_resume = preprocess_text(resume_text)
    clean_jd = preprocess_text(jd_text)
    
    if not clean_resume or not clean_jd:
        return 0.0
        
    vectorizer = TfidfVectorizer()
    try:
        tfidf_matrix = vectorizer.fit_transform([clean_resume, clean_jd])
        similarity = cosine_similarity(tfidf_matrix)[0][1]
        # Power scale similarity to fit human expectations (0.0 - 1.0 -> 0.0 - 100%)
        scaled_score = (similarity ** 0.5) * 100
        return round(min(100.0, scaled_score), 2)
    except Exception:
        return 0.0

# Check structure of the resume
def check_resume_structure(resume_text):
    text_lower = resume_text.lower()
    
    section_checks = {
        "contact_info": {
            "name": "Contact Information",
            "keywords": ["phone", "email", "mobile", "linkedin", "github", "address", "contact", "@"],
            "regex": [r'[\w\.-]+@[\w\.-]+\.\w+'],
            "score": 5
        },
        "experience": {
            "name": "Work Experience",
            "keywords": ["experience", "work history", "employment", "professional history", "career history", "work experience", "professional experience", "internship", "positions held"],
            "score": 5
        },
        "education": {
            "name": "Education",
            "keywords": ["education", "academic", "university", "college", "degree", "schooling", "bachelor", "master", "phd", "gpa"],
            "score": 5
        },
        "skills": {
            "name": "Skills",
            "keywords": ["skills", "technical skills", "technologies", "proficiencies", "core competencies", "expertise", "technical proficiencies"],
            "score": 5
        },
        "projects": {
            "name": "Projects",
            "keywords": ["projects", "personal projects", "academic projects", "key projects", "selected projects", "portfolio"],
            "score": 5
        }
    }
    
    detected_sections = {}
    structure_score = 0
    suggestions = []
    
    # 1. Check Contact Info
    has_contact = False
    for pattern in section_checks["contact_info"]["regex"]:
        if re.search(pattern, text_lower):
            has_contact = True
            break
    if not has_contact:
        for kw in section_checks["contact_info"]["keywords"]:
            if re.search(r'\b' + re.escape(kw) + r'\b', text_lower):
                has_contact = True
                break
                
    detected_sections["contact_info"] = has_contact
    if has_contact:
        structure_score += section_checks["contact_info"]["score"]
    else:
        suggestions.append("Missing Contact Details: Add a clear section containing your email address, phone number, and links to your GitHub/LinkedIn profile.")
        
    # 2. Check other sections
    for sec_key, sec_data in section_checks.items():
        if sec_key == "contact_info":
            continue
            
        found = False
        for kw in sec_data["keywords"]:
            if re.search(r'\b' + re.escape(kw) + r'\b', text_lower):
                found = True
                break
                
        detected_sections[sec_key] = found
        if found:
            structure_score += sec_data["score"]
        else:
            suggestions.append(f"Missing Section: Add a dedicated '{sec_data['name']}' section to make it easier for ATS parses to categorize your credentials.")
            
    # Word count penalty/bonus
    word_count = len(resume_text.split())
    if word_count < 100:
        structure_score = max(0, structure_score - 10)
        suggestions.append("Content Depth: Your resume is very short (under 100 words). Add more details about your work experience and achievements.")
    elif word_count > 1500:
        structure_score = max(0, structure_score - 5)
        suggestions.append("Resume Length: Your resume is longer than 1500 words. Condense it to 1-2 pages for better impact and clarity.")
        
    # Scale structure score to 100 (from max 25)
    final_structure_score = structure_score * 4
    
    return final_structure_score, detected_sections, suggestions

# Master scoring engine
def calculate_ats_score(resume_text, jd_text):
    # 1. Extract skills from Job Description
    jd_skills = extract_all_jd_keywords(jd_text)
    
    # 2. Extract skills from Resume
    resume_skills = extract_resume_skills(resume_text, jd_skills)
    
    # 3. Calculate Skill Match Score
    if len(jd_skills) > 0:
        matched_jd_skills = [s for s in jd_skills if s in resume_skills]
        skill_score = (len(matched_jd_skills) / len(jd_skills)) * 100
    else:
        skill_score = 100.0
        
    # 4. Calculate Semantic Similarity
    semantic_score = calculate_semantic_similarity(resume_text, jd_text)
    
    # 5. Calculate Structure Score
    structure_score, detected_sections, structure_suggestions = check_resume_structure(resume_text)
    
    # 6. Final Weighted ATS Score
    # Weights: Skill Match (40%), Semantic Similarity (35%), Structure/Formatting (25%)
    final_score = (0.40 * skill_score) + (0.35 * semantic_score) + (0.25 * structure_score)
    final_score = round(final_score, 2)
    
    # Missing skills gap
    missing_skills = sorted(list(set(jd_skills) - set(resume_skills)))
    
    # Build suggestions list
    suggestions = []
    if missing_skills:
        suggestions.append(f"Skill Gap: Incorporate these missing keywords from the job description: {', '.join(missing_skills[:6])}" + ("..." if len(missing_skills) > 6 else ""))
    
    suggestions.extend(structure_suggestions)
    
    if semantic_score < 40:
        suggestions.append("Semantic Fit: Tailor your professional summary and project statements to reflect the phrasing and context of the job description.")
    elif semantic_score >= 75:
        suggestions.append("Semantic Fit: Excellent vocabulary alignment. Your work matches the description's context closely.")
        
    return {
        "score": final_score,
        "sub_scores": {
            "skills": round(skill_score, 2),
            "semantic": round(semantic_score, 2),
            "structure": round(structure_score, 2)
        },
        "resume_skills": resume_skills,
        "jd_skills": jd_skills,
        "missing_skills": missing_skills,
        "detected_sections": detected_sections,
        "suggestions": suggestions
    }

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

        # Run our new advanced ATS scoring engine
        try:
            analysis = calculate_ats_score(resume_text, jd)
            result = {
                "score": analysis["score"],
                "sub_scores": analysis["sub_scores"],
                "resume_skills": analysis["resume_skills"],
                "jd_skills": analysis["jd_skills"],
                "missing_skills": analysis["missing_skills"],
                "detected_sections": analysis["detected_sections"],
                "suggestions": analysis["suggestions"],
                "filename": filename,
                "jd_text": jd,
            }
        except Exception as e:
            return render_template("index.html", result={"error": f"Error during analysis: {str(e)}"})

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
