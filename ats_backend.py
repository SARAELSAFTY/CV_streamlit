"""
ATS Resume Scorer Backend
Handles resume analysis, scoring, and entity extraction
"""

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import spacy
import pdfplumber
import torch
from sentence_transformers import SentenceTransformer, util


# ============================================================================
# ATS CONFIGURATION
# ============================================================================

ATS_SECTIONS = [
    {
        "name": "professional_summary",
        "weight": 0.10,
        "display_name": "Professional Summary",
        "icon": "👤",
        "anchor_phrases": [
            "professional summary career objective",
            "about me profile overview",
            "seeking a position as",
            "experienced professional with background in",
        ],
    },
    {
        "name": "skills",
        "weight": 0.25,
        "display_name": "Skills & Competencies",
        "icon": "🛠️",
        "anchor_phrases": [
            "technical skills programming languages",
            "core competencies tools and technologies",
            "software proficiency frameworks libraries",
            "proficient in experienced with",
        ],
    },
    {
        "name": "work_experience",
        "weight": 0.30,
        "display_name": "Work Experience",
        "icon": "💼",
        "anchor_phrases": [
            "work experience employment history",
            "professional experience job responsibilities",
            "years of experience worked at",
            "responsible for managed developed",
        ],
    },
    {
        "name": "education",
        "weight": 0.15,
        "display_name": "Education",
        "icon": "🎓",
        "anchor_phrases": [
            "education degree university college",
            "bachelor master PhD graduated",
            "academic background GPA",
            "studied majored in",
        ],
    },
    {
        "name": "certifications",
        "weight": 0.08,
        "display_name": "Certifications",
        "icon": "📜",
        "anchor_phrases": [
            "certifications professional certificates licensed",
            "certified AWS Google Microsoft",
            "credential accreditation",
        ],
    },
    {
        "name": "achievements",
        "weight": 0.08,
        "display_name": "Achievements & Impact",
        "icon": "⭐",
        "anchor_phrases": [
            "achievements accomplishments awards recognition",
            "led reduced improved increased saved",
            "key contributions delivered results",
            "exceeded targets promoted",
        ],
    },
    {
        "name": "contact_formatting",
        "weight": 0.04,
        "display_name": "Contact & Formatting",
        "icon": "📧",
        "anchor_phrases": [
            "email phone LinkedIn GitHub",
            "contact information address",
            "portfolio website profile",
        ],
    },
]

# Normalization range
NORM_LOW = 0.10
NORM_HIGH = 0.55


# ============================================================================
# MODEL INITIALIZATION
# ============================================================================

class ATSScorer:
    """Main ATS Scorer class handling all resume analysis."""
    
    def __init__(self):
        """Initialize sentence transformer and spaCy models."""
        self.sentence_model = None
        self.nlp = None
        self._load_models()
    
    def _load_models(self):
        """Load required ML models."""
        try:
            # Load sentence transformer for semantic similarity
            self.sentence_model = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception as e:
            print(f"Error loading SentenceTransformer: {e}")
            self.sentence_model = None
        
        try:
            # Load spaCy for NER
            self.nlp = spacy.load("en_core_web_lg")
        except OSError:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                print("Warning: spaCy models not found. Install with: python -m spacy download en_core_web_sm")
                self.nlp = None
    
    # ========================================================================
    # TEXT PROCESSING & EXTRACTION
    # ========================================================================
    
    def normalize_score(self, raw_cosine: float) -> float:
        """Map raw cosine similarity to 0-100 scale."""
        clamped = max(NORM_LOW, min(NORM_HIGH, raw_cosine))
        return round((clamped - NORM_LOW) / (NORM_HIGH - NORM_LOW) * 100, 2)
    
    def extract_entities(self, text: str) -> List[Dict[str, str]]:
        """Extract named entities from text using spaCy NER."""
        if not self.nlp:
            return []
        
        doc = self.nlp(text[:100_000])
        seen = set()
        ents = []
        
        for ent in doc.ents:
            key = (ent.text.strip(), ent.label_)
            if key not in seen and ent.text.strip():
                seen.add(key)
                ents.append({"text": ent.text.strip(), "label": ent.label_})
        
        return ents
    
    def score_section(
        self,
        sentences: List[str],
        sentence_embs: Any,
        anchor_phrases: List[str]
    ) -> float:
        """Score one ATS section using sentence-level matching."""
        if not sentences or not self.sentence_model:
            return 0.0
        
        anchor_embs = self.sentence_model.encode(anchor_phrases, convert_to_tensor=True)
        sims = util.pytorch_cos_sim(anchor_embs, sentence_embs)
        
        best_per_anchor = [float(sims[i].max()) for i in range(len(anchor_phrases))]
        mean_raw = sum(best_per_anchor) / len(best_per_anchor)
        
        return self.normalize_score(mean_raw)
    
    # ========================================================================
    # MAIN SCORING ENGINE
    # ========================================================================
    
    def compute_ats_score(self, cv_text: str) -> Dict[str, Any]:
        """Compute multi-section ATS score."""
        if not self.sentence_model:
            raise RuntimeError("SentenceTransformer model not loaded")
        
        # Split CV into sentences
        sentences = [
            s.strip()
            for s in cv_text.replace("\n", ". ").split(". ")
            if len(s.strip()) > 5
        ]
        
        if not sentences:
            raise ValueError("CV text is too short or contains no readable sentences.")
        
        # Encode all sentences once
        sentence_embs = self.sentence_model.encode(sentences, convert_to_tensor=True)
        
        section_scores = {}
        composite = 0.0
        
        for section in ATS_SECTIONS:
            score = self.score_section(
                sentences,
                sentence_embs,
                section["anchor_phrases"]
            )
            section_scores[section["name"]] = score
            composite += score * section["weight"]
        
        composite = round(composite, 2)
        entities = self.extract_entities(cv_text)
        
        return {
            "ats_score": composite,
            "max_score": 100,
            "keywords_checked": len(ATS_SECTIONS),
            "section_scores": section_scores,
            "entities": entities,
            "cv_text": cv_text,
        }
    
    # ========================================================================
    # FILE PROCESSING
    # ========================================================================
    
    @staticmethod
    def extract_text_from_pdf(file_path: str) -> str:
        """Extract text from PDF file."""
        text = []
        try:
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text.append(page_text)
            return "\n".join(text)
        except Exception as e:
            raise ValueError(f"Failed to extract PDF: {e}")
    
    @staticmethod
    def process_resume_file(file_path: str) -> str:
        """Process resume file (PDF or TXT)."""
        if file_path.lower().endswith('.pdf'):
            return ATSScorer.extract_text_from_pdf(file_path)
        elif file_path.lower().endswith('.txt'):
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        else:
            raise ValueError("Unsupported file format. Use PDF or TXT.")
    
    # ========================================================================
    # INFORMATION EXTRACTION
    # ========================================================================
    
    def extract_candidate_info(self, cv_text: str) -> Dict[str, str]:
        """Extract candidate name, email, and phone from CV."""
        # Extract name (usually first PERSON entity)
        name = "Candidate"
        if self.nlp:
            doc = self.nlp(cv_text[:5000])
            for ent in doc.ents:
                if ent.label_ == "PERSON":
                    name = ent.text
                    break
        
        # Extract email
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        email_match = re.search(email_pattern, cv_text)
        email = email_match.group(0) if email_match else "Not found"
        
        # Extract phone
        phone_pattern = r'\b(?:\+?1[-.\\s]?)?\\(?([0-9]{3})\\)?[-.\\s]?([0-9]{3})[-.\\s]?([0-9]{4})\\b'
        phone_match = re.search(phone_pattern, cv_text)
        phone = phone_match.group(0) if phone_match else "Not found"
        
        return {
            "name": name,
            "email": email,
            "phone": phone
        }
    
    # ========================================================================
    # ANALYSIS UTILITIES
    # ========================================================================
    
    def analyze_missing_sections(
        self,
        cv_text: str,
        section_scores: Dict[str, float]
    ) -> Dict[str, Any]:
        """Identify missing or weak sections in CV."""
        
        section_details = {
            "professional_summary": {
                "name": "Professional Summary",
                "keywords": ["summary", "objective", "profile", "overview", "about"],
                "missing_msg": "❌ No professional summary/objective found at the top of CV.",
                "improvement": "Add a 2-3 sentence overview highlighting years of experience, key skills, and career goals.",
                "example": "Results-driven Software Engineer with 5+ years of experience in full-stack development. Specialized in Python, React, and cloud infrastructure. Seeking a Senior Developer role to lead innovative projects."
            },
            "skills": {
                "name": "Skills & Competencies",
                "keywords": ["skills", "technical", "proficiency", "languages", "tools", "technologies"],
                "missing_msg": "❌ No dedicated skills section found or very limited skills listed.",
                "improvement": "Create a clear 'Skills' section with categories: Programming Languages, Frameworks, Tools, Databases, Cloud Platforms.",
                "example": "TECHNICAL SKILLS\nLanguages: Python, JavaScript, Java, SQL\nFrameworks: React, Django, Spring Boot\nTools: Git, Docker, Jenkins\nDatabases: PostgreSQL, MongoDB, Redis\nCloud: AWS, Google Cloud Platform"
            },
            "work_experience": {
                "name": "Work Experience",
                "keywords": ["work experience", "employment", "position", "role", "responsible", "managed", "developed"],
                "missing_msg": "❌ Work experience section is missing details or uses weak action verbs.",
                "improvement": "For each role: Company, Title, Duration, and 3-4 bullet points with strong action verbs and quantifiable metrics.",
                "example": "Senior Software Developer | TechCorp Inc. | Jan 2021 - Present\n• Led development of microservices architecture, reducing API latency by 40%\n• Mentored team of 5 junior developers and improved code quality by 25%\n• Deployed 15+ features to production, serving 100K+ active users"
            },
            "education": {
                "name": "Education",
                "keywords": ["degree", "university", "college", "bachelor", "master", "phd", "graduated"],
                "missing_msg": "❌ Education section is missing, unclear, or incomplete.",
                "improvement": "Clearly list: Degree Type, University Name, Graduation Year, and GPA (if 3.5 or higher).",
                "example": "EDUCATION\nBachelor of Science in Computer Science\nStanford University, Stanford, CA | Graduated: May 2019\nGPA: 3.7/4.0"
            },
            "certifications": {
                "name": "Certifications",
                "keywords": ["certified", "certification", "credential", "aws", "google", "microsoft", "license"],
                "missing_msg": "❌ No certifications listed or certification section is missing.",
                "improvement": "Add relevant professional certifications with issuing organization and date.",
                "example": "CERTIFICATIONS\nAWS Certified Solutions Architect - Professional | 2023\nGoogle Cloud Professional Cloud Architect | 2022"
            },
            "achievements": {
                "name": "Achievements & Impact",
                "keywords": ["achievement", "award", "recognition", "accomplishment", "led", "improved", "increased"],
                "missing_msg": "❌ Achievements section is weak or missing quantifiable results.",
                "improvement": "Add specific metrics: % improvements, $ saved, time reduced, users impacted, awards received.",
                "example": "ACHIEVEMENTS & AWARDS\n• Increased application performance by 50% through optimization\n• Saved company $200K annually by automating manual processes\n• Recognized as Employee of the Month - 2 times in 2023"
            },
            "contact_formatting": {
                "name": "Contact & Formatting",
                "keywords": ["email", "phone", "linkedin", "github", "portfolio", "contact"],
                "missing_msg": "❌ Contact information is missing or not properly formatted.",
                "improvement": "Place at the top: Full Name, Phone, Email, LinkedIn URL, GitHub/Portfolio link.",
                "example": "JOHN SMITH\n📧 john.smith@email.com | 📱 (555) 123-4567\n🔗 linkedin.com/in/johnsmith | 🐙 github.com/johnsmith"
            }
        }
        
        missing_feedback = {}
        
        for section_name, score in section_scores.items():
            section_info = section_details.get(section_name, {})
            
            is_missing = score < 30
            is_weak = 30 <= score < 60
            
            if is_missing or is_weak:
                missing_feedback[section_name] = {
                    "name": section_info.get("name", section_name),
                    "score": score,
                    "status": "MISSING" if is_missing else "WEAK",
                    "message": section_info.get("missing_msg", "Section needs improvement"),
                    "improvement": section_info.get("improvement", "Add more content to this section"),
                    "example": section_info.get("example", "")
                }
        
        return missing_feedback


# ============================================================================
# FACTORY FUNCTION
# ============================================================================

def create_scorer() -> ATSScorer:
    """Factory function to create and initialize an ATS scorer."""
    return ATSScorer()
