# Law Agent

An AI-powered agent that **listens** to your legal questions and returns structured, law-based analysis.

## Features

- 🎤 **Voice input** – speak directly using your browser's Web Speech API (Chrome/Edge)
- 💬 **Text input** – type any legal question or situation
- ⚖️ **Legal analysis** – structured output covering the legal issue, applicable law, analysis, and a practical conclusion
- 🔄 **Multi-turn conversations** – the agent maintains context across turns in the same session
- 🔒 **Powered by OpenAI** – configurable model (default `gpt-4o`)

## Quick Start

### 1. Clone and install dependencies

```bash
git clone https://github.com/samstill/law-agent.git
cd law-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 3. Run the server

```bash
uvicorn app.main:app --reload
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Web UI |
| `POST` | `/analyze` | Analyze a legal question (`{"message": "..."}`) |
| `POST` | `/reset` | Reset conversation history |
| `GET` | `/history` | Get conversation history |
| `GET` | `/health` | Health check |

### Example

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"message": "My landlord has not returned my security deposit after 60 days. What are my legal options?"}'
```

## Tests

```bash
python -m pytest tests/ -v
```

## Disclaimer

This tool provides general legal information and analysis for educational purposes only. It is **not** a substitute for advice from a qualified attorney.
