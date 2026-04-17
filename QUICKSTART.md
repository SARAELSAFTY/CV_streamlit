# 🚀 Quick Start Guide - ATS Resume Scorer

Get up and running in 5 minutes!

---

## Step 1: Install Python (if needed)

Download Python 3.8+ from https://www.python.org/downloads/

Verify installation:
```bash
python --version
```

---

## Step 2: Download Project Files

You should have these 4 files:
- ✅ `app.py` - Web interface
- ✅ `ats_backend.py` - Scoring engine
- ✅ `requirements.txt` - Dependencies
- ✅ `README.md` - Full documentation

---

## Step 3: Create Virtual Environment (Recommended)

### Windows:
```bash
python -m venv venv
venv\Scripts\activate
```

### macOS/Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` in your terminal.

---

## Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

⏱️ **First install takes 2-3 minutes** (downloads ML models)

Verify installation:
```bash
pip list
```

You should see: `streamlit`, `sentence-transformers`, `spacy`, etc.

---

## Step 5: Download spaCy Language Model

```bash
python -m spacy download en_core_web_sm
```

---

## Step 6: Run the App

```bash
streamlit run app.py
```

✅ App opens automatically in your browser at http://localhost:8501

---

## 📖 Using the App

### Tab 1: Analyze
1. **Upload Resume**
   - Click "Choose a resume file" and select PDF or TXT
   - OR paste text directly
   
2. **Click Analyze Button**
   - Wait for processing (30 seconds first time)
   - See your ATS score appear!

### Tab 2: Results
- **Gauge Chart**: Your overall score
- **Section Breakdown**: Scores for each section
- **Entity Extraction**: Found names, companies, etc.
- **Resume Preview**: Text we extracted

### Tab 3: Recommendations
- **Weak Sections**: What to improve
- **How to Fix**: Specific suggestions
- **Templates**: Copy-paste examples
- **Export**: Save results as JSON/CSV

---

## 💻 Command Reference

| Task | Command |
|------|---------|
| Start app | `streamlit run app.py` |
| Stop app | Press `Ctrl+C` in terminal |
| Activate environment | `source venv/bin/activate` (Mac/Linux) or `venv\Scripts\activate` (Windows) |
| Deactivate environment | `deactivate` |
| Update dependencies | `pip install --upgrade -r requirements.txt` |
| Check installation | `pip list \| grep streamlit` |

---

## 🆘 Quick Troubleshooting

### "streamlit: command not found"
```bash
pip install streamlit
```

### "No module named 'sentence_transformers'"
```bash
pip install sentence-transformers
```

### "spaCy model not found"
```bash
python -m spacy download en_core_web_sm
```

### App runs slow first time
- ✅ This is normal - downloading 500MB+ models
- Next runs will be fast!

### Port 8501 already in use
```bash
streamlit run app.py --server.port 8502
```

---

## 📊 What You Get

After analyzing a resume, you'll see:

✅ **ATS Score** (0-100)
✅ **Section Scores** breakdown
✅ **Visual Charts** (gauge, bar, radar)
✅ **Extracted Info** (name, email, phone)
✅ **Weak Areas** identified
✅ **Improvement Tips** with examples
✅ **Export Options** (JSON, CSV)

---

## 🎯 Example Workflow

```
1. Open http://localhost:8501
2. Click "📊 Analyze" tab
3. Upload your resume (PDF or TXT)
4. Click "🔍 Analyze Resume"
5. View results in "📈 Results" tab
6. Get tips in "💡 Recommendations" tab
7. Download your report
8. Improve your resume based on feedback
9. Re-run analysis to see improvement!
```

---

## 📧 Sample Resume for Testing

If you don't have a resume ready, here's a quick sample to test:

```
JOHN SMITH
Email: john@example.com | Phone: (555) 123-4567
LinkedIn: linkedin.com/in/johnsmith | GitHub: github.com/johnsmith

PROFESSIONAL SUMMARY
Results-driven Software Engineer with 5+ years of experience in full-stack development. 
Expertise in Python, React, and cloud infrastructure. Seeking a Senior Developer role.

TECHNICAL SKILLS
Languages: Python, JavaScript, Java, SQL
Frameworks: React, Django, Spring Boot
Tools: Git, Docker, Jenkins, VS Code
Databases: PostgreSQL, MongoDB, Redis
Cloud: AWS, Google Cloud Platform

WORK EXPERIENCE
Senior Software Developer | TechCorp Inc. | Jan 2021 - Present
• Led development of microservices architecture, reducing API latency by 40%
• Mentored team of 5 junior developers and improved code quality by 25%
• Deployed 15+ features to production, serving 100K+ active users

Software Developer | StartupXYZ | Jun 2019 - Dec 2020
• Developed and maintained React components used by 50K+ users
• Reduced bundle size by 35% through optimization
• Implemented automated testing, improving coverage from 40% to 85%

EDUCATION
Bachelor of Science in Computer Science
Stanford University, Stanford, CA | Graduated: May 2019 | GPA: 3.7/4.0

CERTIFICATIONS
AWS Certified Solutions Architect - Professional | 2023
Google Cloud Professional Cloud Architect | 2022

ACHIEVEMENTS & AWARDS
• Increased application performance by 50% through optimization
• Saved company $200K annually by automating manual processes
• Recognized as Employee of the Month - 2 times in 2023
```

---

## 🎓 Next Steps

1. **Analyze Your Resume** using the app
2. **Review Results** carefully
3. **Follow Recommendations** to improve weak areas
4. **Re-analyze** to track improvements
5. **Export Report** to share or keep for reference

---

## 📚 Learn More

- Full documentation: See `README.md`
- Backend API: Check `ats_backend.py` for code examples
- Models used: SentenceTransformers, spaCy

---

## ⚡ Performance Tips

- **First run**: 2-3 minutes (downloading models)
- **Subsequent runs**: 30-60 seconds
- **Model size**: ~500MB total
- **RAM required**: 4GB minimum

---

## ✅ You're Ready!

Run this command and start analyzing:
```bash
streamlit run app.py
```

**Happy resume optimizing! 🚀**

---

## 📞 Stuck?

1. Check `README.md` for full documentation
2. Verify `requirements.txt` installed: `pip list`
3. Reinstall if needed: `pip install --force-reinstall -r requirements.txt`
4. Check Python version: `python --version` (needs 3.8+)
