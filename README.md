# 📄 ATS Resume Scorer

An intelligent resume analyzer that scores your CV against ATS (Applicant Tracking System) criteria using AI-powered semantic analysis.

## 🚀 Features

- **Multi-Section Analysis**: Evaluates 7 key resume sections
- **AI-Powered Scoring**: Uses SentenceTransformers for semantic similarity analysis
- **Entity Extraction**: Identifies names, organizations, locations, and other entities
- **Interactive Visualizations**: Gauge charts, bar charts, and radar plots
- **Actionable Recommendations**: Specific feedback on weak sections with templates
- **Export Reports**: Download results as JSON or CSV

### Analyzed Sections

| Section | Weight | Icon |
|---------|--------|------|
| Professional Summary | 10% | 👤 |
| Skills & Competencies | 25% | 🛠️ |
| Work Experience | 30% | 💼 |
| Education | 15% | 🎓 |
| Certifications | 8% | 📜 |
| Achievements & Impact | 8% | ⭐ |
| Contact & Formatting | 4% | 📧 |

---

## 📋 Requirements

- Python 3.8+
- 4GB+ RAM (for ML models)
- Internet connection (for first-time model download)

---

## 🔧 Installation

### 1. Clone or download the project files

```bash
# Ensure you have both files:
# - app.py (Streamlit frontend)
# - ats_backend.py (Backend logic)
```

### 2. Create a virtual environment (recommended)

```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install streamlit pandas plotly
pip install sentence-transformers spacy torch
pip install pdfplumber
python -m spacy download en_core_web_sm
```

---

## 🎯 Quick Start

### Run the Streamlit App

```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`

### Using the Backend Directly

```python
from ats_backend import create_scorer

# Initialize scorer
scorer = create_scorer()

# Analyze a PDF or TXT file
cv_text = scorer.process_resume_file("resume.pdf")

# Get ATS score
result = scorer.compute_ats_score(cv_text)

print(f"ATS Score: {result['ats_score']}/100")
print(f"Section Scores: {result['section_scores']}")

# Extract candidate info
candidate = scorer.extract_candidate_info(cv_text)
print(f"Name: {candidate['name']}")

# Get improvement suggestions
missing = scorer.analyze_missing_sections(cv_text, result['section_scores'])
for section, feedback in missing.items():
    print(f"{feedback['name']}: {feedback['improvement']}")
```

---

## 📁 File Structure

```
├── app.py                    # Streamlit web interface
├── ats_backend.py           # Core ATS scoring logic
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

---

## 📊 How It Works

### 1. **Resume Processing**
   - Extracts text from PDF or TXT files
   - Splits into sentences for analysis

### 2. **Semantic Analysis**
   - Uses `all-MiniLM-L6-v2` model for embeddings
   - Compares resume content against ATS keywords
   - Calculates cosine similarity scores

### 3. **Weighted Scoring**
   - Scores each section independently
   - Applies section weights to compute overall ATS score
   - Normalizes scores to 0-100 scale

### 4. **Entity Extraction**
   - Uses spaCy NER to identify entities
   - Extracts names, organizations, dates, etc.

### 5. **Recommendations**
   - Identifies weak sections (score < 60%)
   - Provides specific improvement suggestions
   - Includes template examples for each section

---

## 💡 Tips for Better ATS Scores

### ✅ Do's
- Use **clear section headers** (Professional Summary, Skills, Experience, etc.)
- Include **relevant keywords** from job descriptions
- **Quantify achievements** (increased by 30%, saved $200K, etc.)
- Use **standard fonts** (Arial, Calibri, Times New Roman)
- Place **contact information prominently** at the top
- Use **bullet points** for readability
- Add **measurable results** and metrics

### ❌ Don'ts
- Avoid **fancy designs or graphics**
- Don't use **columns or tables** for layout
- Avoid **images, logos, or icons**
- Don't use **special characters** or decorative fonts
- Avoid **multiple fonts** in the same resume
- Don't **skip contact information**
- Avoid **vague descriptions** without metrics

---

## 📈 Understanding Your Score

### Score Ranges

| Score | Status | Recommendation |
|-------|--------|-----------------|
| 75-100 | ✅ Excellent | Your resume is ATS-optimized |
| 60-74 | ✔️ Good | Minor improvements recommended |
| 40-59 | ⚠️ Moderate | Significant improvements needed |
| 0-39 | ❌ Weak | Major overhaul recommended |

### What Each Section Means

- **Professional Summary (10%)**: Brief overview of your background and goals
- **Skills & Competencies (25%)**: Technical and soft skills listed clearly
- **Work Experience (30%)**: Job titles, companies, dates, and achievements
- **Education (15%)**: Degrees, universities, graduation dates, GPA
- **Certifications (8%)**: Professional credentials and licenses
- **Achievements & Impact (8%)**: Metrics, awards, and measurable results
- **Contact & Formatting (4%)**: Email, phone, LinkedIn, and proper structure

---

## 🔌 API Reference

### ATSScorer Class

#### Methods

```python
class ATSScorer:
    # Process files
    process_resume_file(file_path: str) -> str
    extract_text_from_pdf(file_path: str) -> str
    
    # Main scoring
    compute_ats_score(cv_text: str) -> Dict[str, Any]
    
    # Information extraction
    extract_entities(text: str) -> List[Dict[str, str]]
    extract_candidate_info(cv_text: str) -> Dict[str, str]
    
    # Analysis
    analyze_missing_sections(cv_text: str, section_scores: Dict) -> Dict[str, Any]
    
    # Utilities
    normalize_score(raw_cosine: float) -> float
    score_section(sentences: List[str], sentence_embs: Any, anchor_phrases: List[str]) -> float
```

#### Return Values

**compute_ats_score() returns:**
```python
{
    "ats_score": 72.45,                    # Overall ATS score (0-100)
    "max_score": 100,
    "keywords_checked": 7,                 # Number of sections analyzed
    "section_scores": {                    # Scores per section
        "professional_summary": 65.2,
        "skills": 78.5,
        "work_experience": 70.0,
        # ... other sections
    },
    "entities": [                          # Extracted named entities
        {"text": "John Smith", "label": "PERSON"},
        {"text": "Google", "label": "ORG"},
        # ... more entities
    ],
    "cv_text": "..."                        # Original resume text
}
```

---

## 🐛 Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'streamlit'"
**Solution:**
```bash
pip install streamlit
```

### Issue: "spaCy model not found"
**Solution:**
```bash
python -m spacy download en_core_web_sm
```

### Issue: "CUDA out of memory" errors
**Solution:**
- Reduce batch size or restart the app
- Ensure you have 4GB+ available RAM
- Close other applications

### Issue: PDF extraction fails
**Solution:**
- Ensure the PDF is text-based (not scanned image)
- Try converting to TXT first
- Check file permissions

### Issue: Slow performance
**Solution:**
- First run downloads models (~500MB) - this is one-time
- Subsequent runs will be much faster
- Close other applications to free up RAM

---

## 📊 Example Output

```
ATS Score: 72.45/100 ✔️ Good

Section Breakdown:
─────────────────────────────────────
Professional Summary: 65.2%  ⚠️ Weak
Skills & Competencies: 78.5% ✅ Strong
Work Experience: 70.0%       ⚠️ Moderate
Education: 82.1%             ✅ Strong
Certifications: 55.0%        ⚠️ Weak
Achievements & Impact: 68.5% ⚠️ Moderate
Contact & Formatting: 90.0%  ✅ Strong

Extracted Entities (Sample):
- John Smith (PERSON)
- Microsoft (ORG)
- Stanford University (ORG)
- Python, JavaScript (LANGUAGE HEURISTIC)
- 2020-2023 (DATE)

Recommendations:
1. Professional Summary (65.2% → 75%+)
   Add: "5+ years experience in [field]"
   
2. Certifications (55.0% → 65%+)
   Add: "AWS Certified Solutions Architect"
```

---

## 🎓 Model Information

- **Sentence Embeddings**: `all-MiniLM-L6-v2` from Hugging Face
  - Lightweight yet effective
  - ~22M parameters
  - Optimized for semantic similarity
  
- **NER (Named Entity Recognition)**: spaCy `en_core_web_sm`
  - Fast and accurate entity extraction
  - Recognizes PERSON, ORG, GPE, DATE, etc.

---

## 📝 License

This project is provided as-is for educational and personal use.

---

## 🙏 Acknowledgments

Built with:
- [Streamlit](https://streamlit.io/) - Web app framework
- [Sentence Transformers](https://www.sbert.net/) - Semantic similarity
- [spaCy](https://spacy.io/) - NLP and entity extraction
- [Plotly](https://plotly.com/) - Interactive visualizations
- [pdfplumber](https://github.com/jamesturk/pdfplumber) - PDF text extraction

---

## ⚠️ Disclaimer

This tool is for informational purposes. While it uses industry-standard ATS criteria, actual ATS systems vary by vendor and may use different algorithms. Always customize your resume for specific job postings.

---

## 📞 Support

For issues or questions:
1. Check the Troubleshooting section above
2. Review the error message for specific guidance
3. Ensure all dependencies are installed correctly

---

**Happy resume optimizing! 🚀**
