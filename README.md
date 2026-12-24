# AI Tutor — RAG + Images

An AI-powered science tutor that answers questions from uploaded textbook PDFs using Retrieval-Augmented Generation (RAG) and displays relevant educational diagrams.

## Demo Video

Watch the AI Tutor project demonstration:
[Watch AI Tutor Demo Video] (https://drive.google.com/file/d/1_4Q8-Q5IIc_gKYcn-hFpLAwp_DC-pb9V/view?usp=sharing)

## Features

- Upload textbook PDFs.
- Extract and clean text from PDF documents.
- Split extracted text into sentence-aware chunks.
- Generate vector embeddings using Ollama.
- Retrieve relevant content using cosine similarity.
- Generate context-grounded answers using a local LLM.
- Reject questions outside the uploaded chapter.
- Display relevant educational images.
- Show source page references for answers.
- Evaluate answer quality and image matching using a golden test set.

## Tech Stack

- **Language:** Python
- **Backend:** FastAPI
- **Local LLM Runtime:** Ollama
- **Embedding Model:** nomic-embed-text
- **Chat Model:** llama3.2:3b
- **Vector Operations:** NumPy
- **PDF Extraction:** PyMuPDF
- **Frontend:** HTML, CSS, JavaScript

## Project Structure

```text
ai-tutor/
├── app/
│   ├── main.py
│   ├── config.py
│   ├── extract.py
│   ├── chunker.py
│   ├── llm.py
│   ├── store.py
│   ├── rag.py
│   └── images.py
├── static/
│   ├── index.html
│   └── images/
├── data/
│   └── images.json
├── scripts/
│   ├── calibrate.py
│   └── eval.py
├── tests/
│   └── golden.json
├── Sound.pdf
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Shristibot/ai-tutor.git
cd ai-tutor
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ollama models

Install Ollama from https://ollama.com.

Pull the required models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2:3b
```

Make sure the Ollama service is running.

### 5. Start the application

```bash
uvicorn app.main:app --reload
```

Open the application:

http://127.0.0.1:8000/

API documentation:

http://127.0.0.1:8000/docs

## How to Use

1. Open the application in your browser.
2. Upload a textbook PDF.
3. Wait for the document to be processed.
4. Ask questions related to the uploaded chapter.
5. Read the generated answer and its source references.
6. View relevant educational images when available.

If the answer cannot be found in the uploaded chapter, the tutor responds:

> I couldn't find that in this chapter.

## Evaluation
The project currently uses a golden test set containing **20 test questions** covering in-scope questions, out-of-scope questions, prompt injection, and image retrieval.

Run the golden-set evaluation:

```bash
python -m scripts.eval Sound.pdf
```

The evaluation checks:

- Answer grounding and out-of-scope question rejection.
- Expected keywords in generated answers.
- Correct image selection.

### Current Evaluation Results

| Metric | Result |
|---|---:|
| Answer gating | 20/20 |
| Expected keywords | 13/13 |
| Image matching | 19/20 |

These results represent the current local evaluation run. Results may vary slightly depending on model output.

## Threshold Calibration

Run the calibration script:

```bash
python -m scripts.calibrate Sound.pdf
```

This compares similarity scores for in-scope and out-of-scope questions to help determine a suitable retrieval threshold.

## Configuration

The application supports the following environment variables:

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server URL |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `CHAT_MODEL` | `llama3.2:3b` | Chat model |
| `TOP_K` | `4` | Number of retrieved chunks |
| `MIN_SIM` | `0.66` | Minimum retrieval similarity |
| `IMG_MIN_SIM` | `0.80` | Minimum image similarity |
| `MAX_PDF_MB` | `20` | Maximum PDF upload size |

## Limitations

- OCR is not supported. Scanned PDFs without extractable text are rejected.
- Answer quality depends on PDF extraction and retrieval quality.
- Image selection depends on similarity scores and available image descriptions.
- The application currently uses local Ollama models.

## Future Improvements

- Add OCR support for scanned textbooks.
- Improve image retrieval and matching.
- Support multiple textbooks and subjects.
- Introduce reranking for better retrieval accuracy.
- Expand the automated evaluation dataset.