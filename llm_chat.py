"""
LLM chat helper for resume / ATS coaching.

Backends (pick in the app sidebar or set CHAT_BACKEND=local|huggingface):
- local: Transformers on this machine (default model Qwen2-1.5B-Instruct).
- huggingface: Hugging Face Serverless Inference API (HF_TOKEN / HUGGINGFACE_HUB_TOKEN).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

#DEFAULT_MODEL_ID = "Qwen/Qwen2-1.5B-Instruct"
DEFAULT_MODEL_ID = "meta-llama/Llama-2-7b-chat-hf"

_tokenizer: Any = None
_model: Any = None
_device: Any = None


def model_id() -> str:
    return os.getenv("HF_CHAT_MODEL_ID", DEFAULT_MODEL_ID).strip() or DEFAULT_MODEL_ID


def normalize_backend(raw: str) -> str:
    b = (raw or "local").strip().lower()
    if b in ("hf", "huggingface", "hub"):
        return "huggingface"
    return "local"


def default_backend() -> str:
    return normalize_backend(os.getenv("CHAT_BACKEND", "local"))


def _max_new_tokens() -> int:
    raw = os.getenv("CHAT_MAX_NEW_TOKENS", "512").strip()
    try:
        return max(32, min(2048, int(raw)))
    except ValueError:
        return 512


def _resolve_hf_token(hf_token: Optional[str]) -> str:
    t = (hf_token or "").strip()
    if not t:
        t = os.getenv("HF_TOKEN", "").strip()
    if not t:
        t = os.getenv("HUGGINGFACE_HUB_TOKEN", "").strip()
    if not t:
        raise RuntimeError(
            "Missing Hugging Face token. Add it in the app sidebar, or set HF_TOKEN / "
            "HUGGINGFACE_HUB_TOKEN (see https://huggingface.co/settings/tokens )."
        )
    return t


def ensure_chat_model_loaded() -> None:
    """Load tokenizer + weights once (local backend only)."""
    global _tokenizer, _model, _device
    if _model is not None and _tokenizer is not None:
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mid = model_id()
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if _device.type == "cuda" else torch.float32

    _tokenizer = AutoTokenizer.from_pretrained(mid, use_fast=True)
    if _tokenizer.pad_token_id is None:
        _tokenizer.pad_token_id = _tokenizer.eos_token_id

    _model = AutoModelForCausalLM.from_pretrained(
        mid,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    _model.to(_device)
    _model.eval()


def build_resume_context(
    cv_text: Optional[str],
    analysis: Optional[Dict[str, Any]],
    max_cv_chars: int = 6000,
) -> str:
    parts: List[str] = []
    if analysis:
        parts.append(
            "ATS analysis snapshot (use as ground truth; do not invent scores):\n"
            f"- Overall ATS score: {analysis.get('ats_score')}\n"
            f"- Section scores: {analysis.get('section_scores')}\n"
            f"- Keywords/sections checked: {analysis.get('keywords_checked')}\n"
        )
    if cv_text:
        snippet = cv_text[:max_cv_chars]
        if len(cv_text) > max_cv_chars:
            snippet += "\n\n[... resume truncated for length ...]"
        parts.append(f"Resume text:\n{snippet}")
    if not parts:
        return "No resume text or analysis is loaded yet. Ask the user to run Analyze first or paste resume content."
    return "\n\n".join(parts)


def _chat_reply_local(
    messages: List[Dict[str, str]],
    *,
    system_prompt: str,
    max_new_tokens: Optional[int],
) -> str:
    import torch

    ensure_chat_model_loaded()
    assert _tokenizer is not None and _model is not None and _device is not None

    chat_messages = [{"role": "system", "content": system_prompt}, *messages]
    prompt = _tokenizer.apply_chat_template(
        chat_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = _tokenizer(prompt, return_tensors="pt").to(_device)
    max_tokens = max_new_tokens if max_new_tokens is not None else _max_new_tokens()

    with torch.inference_mode():
        out = _model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=0.4,
            top_p=0.9,
            pad_token_id=_tokenizer.pad_token_id,
        )

    in_len = inputs["input_ids"].shape[1]
    gen_ids = out[0, in_len:]
    text = _tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    if not text:
        raise RuntimeError("Empty response from chat model")
    return text


def _chat_reply_hf_inference(
    messages: List[Dict[str, str]],
    *,
    system_prompt: str,
    max_new_tokens: Optional[int],
    hf_token: Optional[str],
) -> str:
    from huggingface_hub import InferenceClient

    token = _resolve_hf_token(hf_token)
    mid = model_id()
    client = InferenceClient(model=mid, token=token, provider="hf-inference")
    full_messages = [{"role": "system", "content": system_prompt}, *messages]
    max_t = max_new_tokens if max_new_tokens is not None else _max_new_tokens()

    out = client.chat_completion(
        messages=full_messages,
        max_tokens=max_t,
        temperature=0.4,
        top_p=0.9,
    )
    choice = out.choices[0]
    content = choice.message.content
    if not content:
        raise RuntimeError("Empty response from Hugging Face Inference API")
    return str(content).strip()


def chat_reply(
    messages: List[Dict[str, str]],
    *,
    system_prompt: str,
    max_new_tokens: Optional[int] = None,
    backend: Optional[str] = None,
    hf_token: Optional[str] = None,
) -> str:
    """
    messages: list of {"role": "user"|"assistant", "content": str}
    Returns assistant text.
    """
    b = normalize_backend(backend if backend is not None else default_backend())
    if b == "huggingface":
        return _chat_reply_hf_inference(
            messages,
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens,
            hf_token=hf_token,
        )
    return _chat_reply_local(
        messages,
        system_prompt=system_prompt,
        max_new_tokens=max_new_tokens,
    )
