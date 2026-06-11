"""
start.py — Run from the DEMO/ root: python start.py

Supports .env file:
    ANTHROPIC_API_KEY=sk-ant-api03-...
    OPSPLAN_MODEL=haiku          # haiku | sonnet | opus | groq | ollama
    GROQ_API_KEY=gsk_...         # only needed for groq model
    OLLAMA_MODEL=llama3.1        # only needed for ollama model
"""
import sys, os
from pathlib import Path

ROOT = Path(__file__).parent.resolve()


env_file = ROOT / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


for folder in ["tools", "engine", "agent", "app"]:
    sys.path.insert(0, str(ROOT / folder))

os.environ["PLANT_DATA_DIR"] = str(ROOT / "plant_data")
os.environ["EXPORTS_DIR"]    = str(ROOT / "exports")
(ROOT / "exports").mkdir(exist_ok=True)


if __name__ == "__main__":
    import uvicorn

    has_key  = bool(os.environ.get("ANTHROPIC_API_KEY"))
    has_groq = bool(os.environ.get("GROQ_API_KEY"))
    model    = os.environ.get("OPSPLAN_MODEL", "haiku")

    model_cost = {"haiku": "~$0.03/demo", "sonnet": "~$0.15/demo", "opus": "~$0.75/demo"}
    model_name = {"haiku": "claude-haiku-4-5", "sonnet": "claude-sonnet-4-6", "opus": "claude-opus-4-5"}

    print(f"\n  OPSPLAN // Planning Workbench")
    print(f"  Root : {ROOT}")

    if has_key and model in model_name:
        print(f"  Mode : AGENT — {model_name[model]} | prompt caching ON | {model_cost[model]}")
    elif has_groq and model == "groq":
        print(f"  Mode : AGENT — Groq llama-3.3-70b (free tier)")
    elif model == "ollama":
        print(f"  Mode : AGENT — Ollama local ({os.environ.get('OLLAMA_MODEL','llama3.1')})")
    else:
        print(f"  Mode : MOCK — add ANTHROPIC_API_KEY to .env to use real Claude")

    print(f"\n  Model options (set OPSPLAN_MODEL in .env):")
    print(f"    haiku   cheapest Anthropic   ~$0.03/demo  [default]")
    print(f"    sonnet  balanced              ~$0.15/demo")
    print(f"    opus    best quality          ~$0.75/demo")
    print(f"    groq    free (add GROQ_API_KEY from console.groq.com)")
    print(f"    ollama  free local (needs Ollama running + llama3.1 pulled)")
    print(f"\n  Open http://localhost:8000\n")

    uvicorn.run(
        "main:app",
        app_dir=str(ROOT / "app"),
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="warning",
    )