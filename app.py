"""
ATS Resume Scorer - Streamlit Frontend
Interactive web application for resume analysis and ATS scoring
"""

import os
import streamlit as st
import pandas as pd
from io import BytesIO
import json
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px

from ats_backend import create_scorer, ATS_SECTIONS
import llm_chat


# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="ATS Resume Scorer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .score-excellent {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
    }
    .score-good {
        background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
    }
    .score-moderate {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
    }
    .score-poor {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
    }
    .st-emotion-cache-10trblm {
        font-size: 16px;
    }
    </style>
    """, unsafe_allow_html=True)


# ============================================================================
# SESSION STATE
# ============================================================================

if "scorer" not in st.session_state:
    with st.spinner("⚙️ Loading AI models..."):
        st.session_state.scorer = create_scorer()

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

if "cv_text" not in st.session_state:
    st.session_state.cv_text = None

if "candidate_info" not in st.session_state:
    st.session_state.candidate_info = None

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

if "chat_max_new_tokens" not in st.session_state:
    st.session_state.chat_max_new_tokens = 512

if "chat_backend" not in st.session_state:
    st.session_state.chat_backend = llm_chat.normalize_backend(os.getenv("CHAT_BACKEND", "local"))


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================


def _secret_str(name: str) -> str:
    try:
        return str(st.secrets[name]).strip()
    except Exception:
        return ""


'''def _effective_hf_token() -> str:
    return (
        (st.session_state.get("hf_chat_token") or "").strip()
        or os.getenv("HF_TOKEN", "").strip()
        or os.getenv("HUGGINGFACE_HUB_TOKEN", "").strip()
        or _secret_str("HF_TOKEN")
        or _secret_str("HUGGINGFACE_HUB_TOKEN")
    )'''

def _effective_hf_token() -> str:
    return (
        (st.session_state.get("hf_chat_token") or "").strip()
        or os.getenv("HF_TOKEN", "").strip()
        or os.getenv("HUGGINGFACE_HUB_TOKEN", "").strip()
        or _secret_str("HF_TOKEN")
        or _secret_str("HUGGINGFACE_HUB_TOKEN")
        or _secret_str("cv_test")
    )

def get_score_color_class(score: float) -> str:
    """Return CSS class based on score."""
    if score >= 75:
        return "score-excellent"
    elif score >= 60:
        return "score-good"
    elif score >= 40:
        return "score-moderate"
    else:
        return "score-poor"


def get_score_label(score: float) -> str:
    """Get human-readable label for score."""
    if score >= 75:
        return "✅ Excellent"
    elif score >= 60:
        return "✔️ Good"
    elif score >= 40:
        return "⚠️ Moderate"
    else:
        return "❌ Needs Work"


def create_score_gauge(score: float, max_score: float = 100):
    """Create a gauge chart for the ATS score."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "ATS Score"},
        delta={'reference': 75, 'suffix': " from target"},
        gauge={
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 40], 'color': "#ff4444"},
                {'range': [40, 60], 'color': "#ffaa44"},
                {'range': [60, 75], 'color': "#44aaff"},
                {'range': [75, 100], 'color': "#44ff44"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 75
            }
        }
    ))
    fig.update_layout(height=400, margin=dict(l=0, r=0, t=50, b=0))
    return fig


def create_sections_chart(section_scores: dict):
    """Create a bar chart for section scores."""
    sections = [s["display_name"] for s in ATS_SECTIONS]
    scores = [section_scores.get(s["name"], 0) for s in ATS_SECTIONS]
    
    fig = px.bar(
        x=sections,
        y=scores,
        labels={'x': 'Section', 'y': 'Score (%)'},
        title="Section Scores",
        color=scores,
        color_continuous_scale="RdYlGn",
        range_color=[0, 100],
        text=scores
    )
    
    fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
    fig.update_layout(
        height=400,
        xaxis_tickangle=-45,
        showlegend=False,
        hovermode='x unified'
    )
    
    return fig


def create_radar_chart(section_scores: dict):
    """Create a radar/spider chart for section scores."""
    sections = [s["display_name"] for s in ATS_SECTIONS]
    scores = [section_scores.get(s["name"], 0) for s in ATS_SECTIONS]
    
    fig = go.Figure(data=go.Scatterpolar(
        r=scores,
        theta=sections,
        fill='toself',
        name='Your Score',
        line=dict(color='#667eea'),
        fillcolor='rgba(102, 126, 234, 0.3)'
    ))
    
    fig.add_trace(go.Scatterpolar(
        r=[60] * len(sections),
        theta=sections,
        fill='toself',
        name='Target (60%)',
        line=dict(color='#f59e0b', dash='dash'),
        fillcolor='rgba(245, 158, 11, 0.1)'
    ))
    
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=True,
        height=500
    )
    
    return fig


def format_entities_table(entities: list) -> pd.DataFrame:
    """Format entities into a DataFrame."""
    if not entities:
        return pd.DataFrame()
    
    df = pd.DataFrame(entities)
    return df.head(20)  # Limit to 20 entities


# ============================================================================
# HEADER
# ============================================================================

st.title("📄 ATS Resume Scorer")
st.markdown("""
    Analyze your resume against ATS (Applicant Tracking System) criteria using AI-powered scoring.
    Get detailed feedback on professional sections, skills, experience, and more.
""")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    st.markdown("---")
    st.subheader("About")
    st.info("""
        **ATS Resume Scorer** analyzes your resume across 7 dimensions:
        - Professional Summary (10%)
        - Skills & Competencies (25%)
        - Work Experience (30%)
        - Education (15%)
        - Certifications (8%)
        - Achievements (8%)
        - Contact & Formatting (4%)
    """)
    
    st.markdown("---")
    with st.expander("💬 Chat", expanded=False):
        st.selectbox(
            "Backend",
            options=["local", "huggingface"],
            format_func=lambda x: (
                "This PC (Transformers)"
                if x == "local"
                else "Hugging Face Inference API"
            ),
            key="chat_backend",
            help="Inference API avoids downloading weights to your machine (needs a free HF token).",
        )
        st.caption(f"Model id: `{llm_chat.model_id()}` — override with **HF_CHAT_MODEL_ID**.")
        st.slider(
            "Max new tokens",
            min_value=128,
            max_value=1024,
            step=64,
            key="chat_max_new_tokens",
            help="Lower = faster; higher = longer answers.",
        )
        if st.session_state.chat_backend == "huggingface":
            st.text_input(
                "Hugging Face token",
                type="password",
                key="hf_chat_token",
                placeholder="hf_... (or set HF_TOKEN / HUGGINGFACE_HUB_TOKEN)",
                help="Create at huggingface.co/settings/tokens (read is enough).",
            )
        if st.session_state.chat_backend == "local":
            if st.button("Load chat model now", use_container_width=True):
                with st.spinner("Loading tokenizer & weights..."):
                    llm_chat.ensure_chat_model_loaded()
                st.success("Chat model ready.")

    st.markdown("---")
    st.subheader("Tips for Best Results")
    st.markdown("""
        ✅ Use clear section headers  
        ✅ Include relevant keywords  
        ✅ Use standard fonts (no creative designs)  
        ✅ Quantify achievements  
        ✅ Keep to 1-2 pages  
    """)


# ============================================================================
# MAIN CONTENT - UPLOAD & ANALYSIS
# ============================================================================

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Analyze", "📈 Results", "💡 Recommendations", "💬 Chat"]
)

with tab1:
    st.header("Upload Your Resume")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### Supported Formats")
        uploaded_file = st.file_uploader(
            "Choose a resume file",
            type=["pdf", "txt"],
            help="Upload a PDF or TXT resume"
        )
    
    with col2:
        st.markdown("### Or Paste Text")
        paste_text = st.text_area(
            "Paste resume content",
            height=150,
            placeholder="Paste your resume content here...",
            label_visibility="collapsed"
        )
    
    # Process uploaded file or pasted text
    analyze_button = st.button("🔍 Analyze Resume", type="primary", use_container_width=True)
    
    if analyze_button:
        cv_text = None
        filename = None
        
        try:
            if uploaded_file is not None:
                filename = uploaded_file.name
                
                if uploaded_file.type == "application/pdf":
                    with st.spinner("📄 Extracting PDF..."):
                        # Save temp file
                        import tempfile
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                            tmp.write(uploaded_file.getbuffer())
                            cv_text = st.session_state.scorer.process_resume_file(tmp.name)
                else:  # txt
                    cv_text = uploaded_file.getvalue().decode("utf-8")
            
            elif paste_text.strip():
                cv_text = paste_text.strip()
                filename = "pasted_resume.txt"
            
            if cv_text:
                st.session_state.cv_text = cv_text
                
                with st.spinner("🤖 Computing ATS score..."):
                    # Compute ATS score
                    result = st.session_state.scorer.compute_ats_score(cv_text)
                    st.session_state.analysis_result = result
                    
                    # Extract candidate info
                    candidate_info = st.session_state.scorer.extract_candidate_info(cv_text)
                    st.session_state.candidate_info = candidate_info
                
                st.success("✅ Resume analyzed successfully!")
                st.balloons()
                
                # Show quick summary
                with st.container():
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        score = result["ats_score"]
                        st.metric("ATS Score", f"{score:.1f}/100", get_score_label(score))
                    
                    with col2:
                        st.metric("Sections Analyzed", result["keywords_checked"])
                    
                    with col3:
                        st.metric("Entities Found", len(result["entities"]))
                    
                    with col4:
                        st.metric("Characters", f"{len(cv_text):,}")
            
            else:
                st.warning("Please upload a file or paste resume content")
        
        except Exception as e:
            st.error(f"❌ Error processing resume: {str(e)}")


# ============================================================================
# RESULTS TAB
# ============================================================================

with tab2:
    if st.session_state.analysis_result:
        result = st.session_state.analysis_result
        candidate_info = st.session_state.candidate_info or {}
        
        st.header("📊 Analysis Results")
        
        # Candidate info
        if candidate_info.get("name"):
            st.markdown(f"""
                **Candidate:** {candidate_info.get('name')}  
                **Email:** {candidate_info.get('email', 'N/A')}  
                **Phone:** {candidate_info.get('phone', 'N/A')}
            """)
            st.divider()
        
        # Overall score
        st.subheader("Overall ATS Score")
        col1, col2 = st.columns([1, 2])
        
        with col1:
            score = result["ats_score"]
            score_class = get_score_color_class(score)
            st.markdown(f"""
                <div class="metric-card {score_class}">
                    <h2>{score:.1f}/100</h2>
                    <p>{get_score_label(score)}</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.plotly_chart(create_score_gauge(score), use_container_width=True)
        
        st.divider()
        
        # Section scores - multiple visualizations
        st.subheader("📋 Section Breakdown")
        
        viz_col1, viz_col2 = st.columns(2)
        
        with viz_col1:
            st.plotly_chart(create_sections_chart(result["section_scores"]), use_container_width=True)
        
        with viz_col2:
            st.plotly_chart(create_radar_chart(result["section_scores"]), use_container_width=True)
        
        st.divider()
        
        # Detailed section scores table
        st.subheader("Section Scores Details")
        
        section_data = []
        for section in ATS_SECTIONS:
            score = result["section_scores"].get(section["name"], 0)
            section_data.append({
                "Icon": section["icon"],
                "Section": section["display_name"],
                "Score": f"{score:.1f}%",
                "Weight": f"{section['weight']*100:.0f}%",
                "Status": "✅ Strong" if score >= 75 else "⚠️ Moderate" if score >= 50 else "❌ Weak"
            })
        
        df_sections = pd.DataFrame(section_data)
        st.dataframe(df_sections, use_container_width=True, hide_index=True)
        
        st.divider()
        
        # Extracted entities
        st.subheader("📍 Extracted Entities")
        
        if result["entities"]:
            df_entities = format_entities_table(result["entities"])
            
            col1, col2 = st.columns(2)
            with col1:
                entity_counts = df_entities["label"].value_counts() if not df_entities.empty else pd.Series()
                if not entity_counts.empty:
                    fig = px.bar(
                        x=entity_counts.index,
                        y=entity_counts.values,
                        labels={'x': 'Entity Type', 'y': 'Count'},
                        title="Entity Type Distribution",
                        color=entity_counts.values,
                        color_continuous_scale="Viridis"
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.write("**Top Entities Found:**")
                for idx, entity in enumerate(result["entities"][:10], 1):
                    st.caption(f"{idx}. {entity['text']} ({entity['label']})")
        
        else:
            st.info("No entities extracted from the resume")
        
        st.divider()
        
        # CV Preview
        st.subheader("📄 Resume Preview")
        with st.expander("View extracted text (first 1000 characters)"):
            st.text_area("", value=st.session_state.cv_text[:1000], height=250, disabled=True)
    
    else:
        st.info("👈 Upload a resume in the 'Analyze' tab to see results")


# ============================================================================
# RECOMMENDATIONS TAB
# ============================================================================

with tab3:
    if st.session_state.analysis_result:
        result = st.session_state.analysis_result
        cv_text = st.session_state.cv_text
        
        st.header("💡 Improvement Recommendations")
        
        # Analyze missing sections
        missing_sections = st.session_state.scorer.analyze_missing_sections(
            cv_text, result["section_scores"]
        )
        
        if missing_sections:
            st.warning(f"Found {len(missing_sections)} sections that need improvement")
            
            for section_name, feedback in missing_sections.items():
                status = feedback["status"]
                score = feedback["score"]
                name = feedback["name"]
                
                # Color coding
                if status == "MISSING":
                    color = "🔴"
                    emoji = "❌"
                else:
                    color = "🟡"
                    emoji = "⚠️"
                
                with st.expander(f"{emoji} {name} (Score: {score:.1f}%)", expanded=(score < 40)):
                    st.markdown(f"**Status:** {color} {status}")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("### What's Missing")
                        st.info(feedback["message"])
                        
                        st.markdown("### How to Improve")
                        st.markdown(feedback["improvement"])
                    
                    with col2:
                        st.markdown("### Example Template")
                        st.code(feedback["example"], language="text")
        
        else:
            st.success("""
                ✅ **Excellent Coverage!**
                
                Your resume covers all major sections well. Now focus on:
                1. Adding more metrics and quantifiable results
                2. Using stronger action verbs
                3. Expanding weak sections with more detail
                4. Ensuring consistent formatting
            """)
        
        st.divider()
        
        # General ATS tips
        st.subheader("📋 General ATS Best Practices")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
                **Do's ✅**
                - Use clear section headers
                - Include relevant keywords
                - Quantify achievements (%, $, time)
                - Use standard fonts (Arial, Calibri)
                - Include contact info prominently
                - Use bullet points for readability
                - Add measurable results
            """)
        
        with col2:
            st.markdown("""
                **Don'ts ❌**
                - Avoid fancy designs/graphics
                - Don't use columns or tables
                - Avoid images and logos
                - Don't use special characters
                - Avoid multiple fonts
                - Don't skip contact information
                - Avoid vague descriptions
            """)
        
        st.divider()
        
        # Export results
        st.subheader("📥 Export Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # JSON export
            json_data = {
                "timestamp": datetime.now().isoformat(),
                "ats_score": result["ats_score"],
                "section_scores": result["section_scores"],
                "candidate_info": st.session_state.candidate_info or {},
                "entities_found": len(result["entities"]),
                "recommendations": missing_sections
            }
            
            json_str = json.dumps(json_data, indent=2)
            st.download_button(
                label="📊 Download JSON Report",
                data=json_str,
                file_name="ats_report.json",
                mime="application/json"
            )
        
        with col2:
            # CSV export of section scores
            df_export = pd.DataFrame([
                {
                    "Section": s["display_name"],
                    "Score": result["section_scores"].get(s["name"], 0),
                    "Weight": f"{s['weight']*100:.0f}%"
                }
                for s in ATS_SECTIONS
            ])
            
            csv = df_export.to_csv(index=False)
            st.download_button(
                label="📈 Download CSV Report",
                data=csv,
                file_name="ats_scores.csv",
                mime="text/csv"
            )
    
    else:
        st.info("👈 Upload a resume in the 'Analyze' tab to see recommendations")


# ============================================================================
# CHAT TAB (LLM)
# ============================================================================

with tab4:
    st.header("💬 Chat with your resume coach")
    st.markdown(
        "Ask follow-up questions about your resume, ATS scores, or rewrites. "
        "If you already ran **Analyze**, the model sees your latest score breakdown and resume text."
    )

    _backend = llm_chat.normalize_backend(st.session_state.chat_backend)
    if _backend == "huggingface":
        st.caption("Backend: **Hugging Face Inference API** — no local model download.")
        if not _effective_hf_token():
            st.warning(
                "Add a **Hugging Face token** in the sidebar (Chat → Hugging Face Inference) or set "
                "**HF_TOKEN** / **HUGGINGFACE_HUB_TOKEN** (or `.streamlit/secrets.toml`)."
            )
    else:
        st.caption("Backend: **This PC** — first run may download weights for the model below.")
    st.caption(f"Model: `{llm_chat.model_id()}`")

    if st.session_state.analysis_result and st.session_state.cv_text:
        st.success("Context loaded: latest ATS analysis + resume text will be sent with each reply.")
    elif st.session_state.cv_text:
        st.info("Resume text is available; run **Analyze** to also attach ATS scores to the chat context.")
    else:
        st.caption("Tip: analyze a resume first so answers can reference your real content and scores.")

    c_clear, _ = st.columns([1, 3])
    with c_clear:
        if st.button("Clear chat history", use_container_width=True):
            st.session_state.chat_messages = []
            st.rerun()

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("Ask about your resume, keywords, layout, or next edits...")
    _hf_ok = _backend != "huggingface" or bool(_effective_hf_token())
    if user_prompt and not _hf_ok:
        st.warning("Configure a Hugging Face token before using Inference API chat.")

    if user_prompt and _hf_ok:
        coach_system = (
            "You are an expert resume coach and ATS strategist. "
            "Be concise; use bullets when helpful. "
            "Ground advice in the provided resume/ATS context when present; "
            "do not invent employers, dates, or metrics unless clearly labeled as a hypothetical example."
        )
        context_block = llm_chat.build_resume_context(
            st.session_state.cv_text,
            st.session_state.analysis_result,
        )
        system_prompt = f"{coach_system}\n\n{context_block}"

        pending = st.session_state.chat_messages + [{"role": "user", "content": user_prompt}]
        with st.chat_message("user"):
            st.markdown(user_prompt)
        with st.chat_message("assistant"):
            try:
                _spin = (
                    "Calling Hugging Face Inference…"
                    if _backend == "huggingface"
                    else "Loading model if needed, then generating…"
                )
                with st.spinner(_spin):
                    reply = llm_chat.chat_reply(
                        pending,
                        system_prompt=system_prompt,
                        max_new_tokens=int(st.session_state.chat_max_new_tokens),
                        backend=_backend,
                        hf_token=_effective_hf_token() or None,
                    )
                st.markdown(reply)
                st.session_state.chat_messages.append({"role": "user", "content": user_prompt})
                st.session_state.chat_messages.append({"role": "assistant", "content": reply})
            except Exception as exc:
                st.error(f"**Chat error:** `{exc}`")


# ============================================================================
# FOOTER
# ============================================================================

st.divider()
st.markdown("""
    <div style='text-align: center; color: #888; padding: 20px;'>
        <p>📄 <strong>ATS Resume Scorer</strong> v1.0</p>
        <p>Powered by SentenceTransformers, spaCy &amp; Qwen2 (local or HF Inference chat)</p>
        <p style='font-size: 12px;'>⚠️ This tool is for informational purposes. Actual ATS systems may vary.</p>
    </div>
""", unsafe_allow_html=True)
