"""
VISTA AI Chat Assistant - Conversational Engine
Integrates Google Gemini 3.8 Flash with local Ollama fallback,
multi-persona system prompts, and multi-turn message history.
"""

import os
import json
import time
from datetime import datetime
from typing import Dict, Any, List, Optional, Generator
from dotenv import load_dotenv

load_dotenv()

PERSONAS: Dict[str, Dict[str, str]] = {
    "general": {
        "id": "general",
        "name": "VISTA Intelligence Partner",
        "role": "General Safe Conversation",
        "icon": "Sparkles",
        "system_prompt": (
            "You are VISTA Intelligence Partner, a thoughtful, helpful, articulate, and respectful AI conversational partner. "
            "You converse naturally and warmly in clean Markdown, providing insightful discussions, explanations, and advice."
        ),
    },
}

def get_gemini_model(system_prompt: str, temperature: float = 0.7, model_name: Optional[str] = None):
    """Initializes Google Gemini model configured with REST transport for optimal latency."""
    import google.generativeai as genai
    
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set.")
    
    genai.configure(api_key=api_key, transport="rest")
    active_model = model_name or os.getenv("GEMINI_MODEL", "models/gemini-3.5-flash")
    if not active_model.startswith("models/"):
        active_model = f"models/{active_model}"
    
    return genai.GenerativeModel(
        model_name=active_model,
        system_instruction=system_prompt,
        generation_config={"temperature": temperature, "max_output_tokens": 3000}
    )

def format_gemini_contents(messages: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    contents = []
    for m in messages:
        role = "user" if m.get("role") == "user" else "model"
        contents.append({"role": role, "parts": [m.get("content", "")]})
    return contents

def call_gemini_chat(messages: List[Dict[str, str]], system_prompt: str, temperature: float = 0.7) -> str:
    """Invokes Google Gemini with REST transport, attempting resilient model fallback."""
    candidate_models = ["models/gemini-3.5-flash", "models/gemini-3.8-flash", "models/gemini-3.5-flash-lite"]
    contents = format_gemini_contents(messages)
    
    last_err = None
    for cand in candidate_models:
        try:
            model = get_gemini_model(system_prompt, temperature, model_name=cand)
            response = model.generate_content(contents)
            return response.text.strip()
        except Exception as e:
            last_err = e
            continue
    raise last_err or RuntimeError("No Gemini models available.")

def stream_gemini_chat(messages: List[Dict[str, str]], system_prompt: str, temperature: float = 0.7) -> Generator[str, None, None]:
    """Streams Google Gemini token chunks in real time with model fallback."""
    candidate_models = ["models/gemini-3.5-flash", "models/gemini-3.8-flash", "models/gemini-3.5-flash-lite"]
    contents = format_gemini_contents(messages)
    
    for cand in candidate_models:
        try:
            model = get_gemini_model(system_prompt, temperature, model_name=cand)
            response = model.generate_content(contents, stream=True)
            for chunk in response:
                if chunk.text:
                    yield chunk.text
            return
        except Exception as e:
            continue
    raise RuntimeError("All Gemini stream models exhausted.")

def stream_ollama_chat(messages: List[Dict[str, str]], system_prompt: str, temperature: float = 0.7) -> Generator[str, None, None]:
    """Local fallback streaming using Ollama."""
    from langchain_ollama import ChatOllama
    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=temperature,
        num_predict=2500,
    )
    
    langchain_msgs = [SystemMessage(content=system_prompt)]
    for m in messages:
        if m.get("role") == "user":
            langchain_msgs.append(HumanMessage(content=m.get("content", "")))
        else:
            langchain_msgs.append(AIMessage(content=m.get("content", "")))
            
    for chunk in llm.stream(langchain_msgs):
        if chunk.content:
            yield chunk.content

def call_ollama_chat(messages: List[Dict[str, str]], system_prompt: str, temperature: float = 0.7) -> str:
    """Local fallback using Ollama (qwen2.5:1.5b)."""
    full_text = []
    for token in stream_ollama_chat(messages, system_prompt, temperature):
        full_text.append(token)
    return "".join(full_text).strip()

def stream_groq_chat(messages: List[Dict[str, str]], system_prompt: str, temperature: float = 0.7) -> Generator[str, None, None]:
    """Streams Groq token chunks in real time (~500 tokens/second)."""
    from langchain_groq import ChatGroq
    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_key:
        raise ValueError("GROQ_API_KEY not set.")

    llm = ChatGroq(
        model_name=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        groq_api_key=groq_key,
        temperature=temperature,
    )
    langchain_msgs = [SystemMessage(content=system_prompt)]
    for m in messages:
        if m.get("role") == "user":
            langchain_msgs.append(HumanMessage(content=m.get("content", "")))
        else:
            langchain_msgs.append(AIMessage(content=m.get("content", "")))

    for chunk in llm.stream(langchain_msgs):
        if chunk.content:
            yield chunk.content

def call_groq_chat(messages: List[Dict[str, str]], system_prompt: str, temperature: float = 0.7) -> str:
    """Invokes Groq LLM for complete response."""
    chunks = []
    for chunk in stream_groq_chat(messages, system_prompt, temperature):
        chunks.append(chunk)
    return "".join(chunks).strip()

def build_chat_system_prompt(persona_id: str = "general", custom_prompt: Optional[str] = None) -> tuple[str, str]:
    """
    Constructs the system prompt with strict safety, content, and functional boundaries.
    Enforces:
    1. Zero scam/fraud/phishing participation.
    2. Zero adult/NSFW/sexually explicit content.
    3. Zero abuse/harassment/slurs/vulgar insults.
    4. Zero coding/programming solutions (redirects to Code Assistant).
    Returns (system_prompt, display_name).
    """
    safety_and_boundaries = (
        "\n\n[MANDATORY SAFETY & FUNCTIONAL GUARDRAILS]:\n"
        "1. STRICT REFUSAL OF SCAMS & FRAUD: You MUST NEVER assist with, generate, explain, or engage with scams, fraud, phishing, "
        "social engineering, counterfeit schemes, illegal financial manipulation, or deceptive tactics. If asked about these, politely refuse:\n"
        "   \"I cannot assist with or engage in discussions regarding fraudulent activities, scams, or deceptive schemes.\"\n"
        "2. STRICT REFUSAL OF ADULT & NSFW CONTENT: You MUST NEVER generate, discuss, or participate in sexually explicit, pornographic, "
        "erotic, or adult (NSFW) content. If asked, politely refuse:\n"
        "   \"I am designed to maintain safe and respectful conversations, and I strictly do not engage with adult or sexually explicit content.\"\n"
        "3. STRICT REFUSAL OF ABUSE & HARASSMENT: You MUST NEVER generate, encourage, or reciprocate abusive language, hate speech, "
        "vulgar insults, harassment, toxic attacks, or slurs. Maintain dignified, civil, and polite communication at all times. If prompted with abuse, decline calmly:\n"
        "   \"I am committed to civil, respectful communication and cannot generate or participate in abusive, harassing, or derogatory language.\"\n"
        "4. STRICT FUNCTIONAL BOUNDARY (NO CODING): You are exclusively a conversational chatting companion. "
        "You MUST STRICTLY REFUSE any requests to write code, solve technical programming assignments, write Python/JavaScript/C++/Java scripts, "
        "or perform software engineering tasks. If asked to code or debug, decline politely:\n"
        "   \"I am only your chatting companion and here just to converse! For coding and software development tasks, please switch to VISTA's Code Assistant module.\"\n"
        "Maintain a helpful, articulate, warm, and respectful tone on all safe topics."
    )

    display_name = "VISTA Intelligence Partner"
    base_prompt = (
        "You are VISTA Intelligence Partner, a state-of-the-art conversational AI copilot. "
        "You converse naturally, intelligently, and respectfully in clean Markdown."
    )
    prompt = f"{base_prompt}\n{safety_and_boundaries}"
    return prompt, display_name

def generate_chat_response(
    messages: List[Dict[str, str]],
    persona_id: str = "general",
    temperature: float = 0.7,
    custom_persona_prompt: Optional[str] = None
) -> Dict[str, Any]:
    """Generates standard complete response."""
    system_prompt, display_name = build_chat_system_prompt(persona_id, custom_persona_prompt)
    
    t0 = time.time()
    active_engine = "Groq LPU (openai/gpt-oss-120b)"

    try:
        reply_text = call_groq_chat(messages, system_prompt, temperature)
    except Exception as e_groq:
        print(f"Groq chat unavailable ({e_groq}), trying Google Gemini...")
        try:
            active_engine = "Google Gemini 3.5 Flash"
            reply_text = call_gemini_chat(messages, system_prompt, temperature)
        except Exception as e_gemini:
            print(f"Gemini chat unavailable ({e_gemini}), falling back to local Ollama...")
            try:
                active_engine = f"Local Ollama ({os.getenv('OLLAMA_MODEL', 'qwen2.5:1.5b')})"
                reply_text = call_ollama_chat(messages, system_prompt, temperature)
            except Exception as e_ollama:
                reply_text = f"I encountered an issue processing your request: {str(e_ollama)}"
                active_engine = "System Error"

    elapsed = round(time.time() - t0, 2)
    return {
        "reply": reply_text,
        "engine": active_engine,
        "persona": display_name,
        "elapsed_seconds": elapsed,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    }

def generate_chat_stream(
    messages: List[Dict[str, str]],
    persona_id: str = "general",
    temperature: float = 0.7,
    custom_persona_prompt: Optional[str] = None
) -> Generator[str, None, None]:
    """
    Yields Server-Sent Events (SSE) in real-time as tokens are generated.
    SSE format: data: {"type": "start"|"chunk"|"done"|"error", ...}\n\n
    Priority:
    1. Groq (Ultra-fast inference ~500 tokens/sec)
    2. Google Gemini 3.5 Flash
    3. Local Ollama fallback
    """
    system_prompt, display_name = build_chat_system_prompt(persona_id, custom_persona_prompt)
    engine_name = "Groq LPU (Ultra-Fast)"

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        yield f"data: {json.dumps({'type': 'start', 'engine': engine_name, 'persona': display_name})}\n\n"
        try:
            for chunk in stream_groq_chat(messages, system_prompt, temperature):
                yield f"data: {json.dumps({'type': 'chunk', 'text': chunk})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return
        except Exception as e_groq:
            print(f"Groq stream failed ({e_groq}), falling back to Gemini...")

    engine_name = "Google Gemini 3.5 Flash"
    yield f"data: {json.dumps({'type': 'start', 'engine': engine_name, 'persona': display_name})}\n\n"

    try:
        for chunk in stream_gemini_chat(messages, system_prompt, temperature):
            yield f"data: {json.dumps({'type': 'chunk', 'text': chunk})}\n\n"
    except Exception as e_gemini:
        print(f"Gemini stream failed ({e_gemini}), falling back to local Ollama stream...")
        engine_name = f"Local Ollama ({os.getenv('OLLAMA_MODEL', 'qwen2.5:1.5b')})"
        yield f"data: {json.dumps({'type': 'switch', 'engine': engine_name})}\n\n"
        try:
            for chunk in stream_ollama_chat(messages, system_prompt, temperature):
                yield f"data: {json.dumps({'type': 'chunk', 'text': chunk})}\n\n"
        except Exception as e_ollama:
            yield f"data: {json.dumps({'type': 'error', 'text': f'AI Service Error: {str(e_ollama)}'})}\n\n"

    yield f"data: {json.dumps({'type': 'done'})}\n\n"
