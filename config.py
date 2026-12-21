import os
from dotenv import load_dotenv
from crewai import LLM
import crewai.llms.cache as _crewai_cache

load_dotenv()

# CrewAI marks messages with cache_breakpoint=True for Anthropic prompt caching.
# Non-Anthropic providers (Groq, Ollama) never strip this field, causing API errors.
# The executor imports mark_cache_breakpoint lazily (inside function bodies),
# so patching the module attribute here takes effect before any LLM call.
_crewai_cache.mark_cache_breakpoint = lambda msg: msg


def get_llm() -> LLM:
    """
    Returns a CrewAI LLM instance.
    Switch between Ollama (local) and Groq via LLM_PROVIDER env var.
    """
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()

    if provider == "groq":
        # Use openai/ prefix + Groq base_url instead of groq/ prefix.
        # The groq/ prefix triggers LiteLLM's Groq-specific path that injects
        # cache_breakpoint into messages, which Groq rejects for most models.
        return LLM(
            model=f"openai/{os.getenv('GROQ_MODEL', 'llama-3.1-8b-instant')}",
            base_url="https://api.groq.com/openai/v1",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0.1,
        )

    # default: ollama (openai-compatible local endpoint)
    return LLM(
        model=f"ollama/{os.getenv('OLLAMA_MODEL', 'qwen2.5:1.5b')}",
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.1,
    )
