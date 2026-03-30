# RAGBot — Setup Guide (macOS)

Offline AI study assistant. No API keys. No cloud. Runs 100% on your Mac.

---

## Step 1 — Install Python dependencies

```bash
cd /Users/devikaverma/Desktop/HackeXTREME/ragbot
pip install -r requirements.txt
```

---

## Step 2 — Install Ollama (the offline LLM engine)

```bash
brew install ollama
```

If you don't have Homebrew:
```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

---

## Step 3 — Download a model (one-time, ~4 GB)

```bash
ollama pull mistral
```

Other good options:
```bash
ollama pull llama3        # Meta LLaMA 3 — very capable
ollama pull phi3          # Microsoft Phi-3 — smaller, faster
ollama pull gemma2        # Google Gemma 2
```

---

## Step 4 — Start Ollama (keep this terminal open)

```bash
ollama serve
```

---

## Step 5 — Run RAGBot (new terminal)

```bash
cd /Users/devikaverma/Desktop/HackeXTREME/ragbot
python main.py
```

---

## How to use it

### Add documents
- Drop your PDF / TXT / MD files into the `knowledge/` folder
- Choose option **1 → Ingest all files**

### Ask questions
- Choose option **2** and type any question
- RAGBot retrieves relevant passages and answers using Mistral

### Generate a quiz
- Choose option **5**
- Pick MCQ / Short Answer / True-False
- Set topic, number of questions, difficulty
- Save to `data/exports/`

### Extract key exam questions
- Choose option **6**
- RAGBot finds the most important questions from your docs

---

## Project structure

```
ragbot/
├── main.py          ← entry point (run this)
├── ingest.py        ← PDF/TXT → ChromaDB
├── retriever.py     ← semantic search
├── llm.py           ← Ollama / GPT4All wrapper
├── qa.py            ← Q&A, explain, summarize
├── quiz.py          ← quiz generation + export
├── requirements.txt
├── knowledge/       ← DROP YOUR FILES HERE
└── data/
    ├── chroma/      ← vector store (auto-created)
    └── exports/     ← saved quizzes & questions
```

---

## Change the model

By default RAGBot uses `mistral`. To switch:

```bash
RAGBOT_MODEL=llama3 python main.py
```

Or set it permanently in a `.env` file:
```
RAGBOT_MODEL=llama3
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Ollama is not running` | Run `ollama serve` in a separate terminal |
| `model not found` | Run `ollama pull mistral` |
| Slow responses | Use a smaller model: `ollama pull phi3` |
| `No module named 'fitz'` | `pip install PyMuPDF` |
| `No module named 'chromadb'` | `pip install chromadb` |
| `No module named 'sentence_transformers'` | `pip install sentence-transformers` |
