# SmartDoc AI 📚

A **local Python web app** for scanning documents, asking questions against their content, and experimenting with **LLMs, embeddings, Transformers and retrieval-augmented generation (RAG)**. Created as a self-contained educational project.

## Features

- Upload multiple **PDF, DOCX, TXT, MD, PNG, JPG, JPEG, WEBP** files.
- Read machine-generated PDFs and **OCR scanned PDFs and images** with Tesseract.
- Split text into page-aware, overlapping chunks and generate multilingual semantic embeddings.
- Persist files, embeddings and chat messages in a local SQLite database.
- Search one or multiple documents, ask questions, and show **source excerpt IDs with document + page**.
- Local LLM chat via **Ollama** (`qwen2.5:3b` by default).
- Hierarchical full-document summaries, sampled comparisons across files.
- Delete indexed documents; export chat as Markdown or JSON.
- Sidebar controls for model, endpoint, retrieval count and OCR.

> **Important:** Citations are retrieved source excerpts, not a guarantee that every generated claim is supported. Inspect the original document to verify answers. OCR may be imperfect. For `.docx`, the “page 1” reference is a logical document reference, not a real Word page.

## Quick start (Windows PowerShell)

Install **Python 3.11 or 3.12**, [Ollama](https://ollama.com/), and optionally [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) and its `eng` / `fra` traineddata language packs.

```powershell
cd smartdoc-ai
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
ollama pull qwen2.5:3b
.\run.bat
```

Keep the launcher window open while using the app; closing it stops the Streamlit server and causes the browser's WebSocket connection to fail. The launcher uses the project virtual environment when available and binds to `127.0.0.1:8501`.

If `py -3.11` is unavailable, use `python -m venv .venv` with a supported Python version. On Windows, if PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process Bypass` or use `.venv\Scripts\python.exe` directly:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open the URL printed by Streamlit, typically **http://localhost:8501**. Ollama must be running in the background (the standard Ollama desktop installation usually starts the service automatically). On Linux/macOS, run `ollama serve` if necessary.

## Quick start (Linux / macOS)

```bash
cd smartdoc-ai
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
ollama pull qwen2.5:3b
streamlit run app.py
```

For Tesseract, Ubuntu users can install `sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-fra`. On macOS: `brew install tesseract tesseract-lang` (subject to your package-manager setup).

### Configure OCR

The Python package `pytesseract` **does not install the Tesseract executable**. For Windows, add the executable to PATH or edit `.env`:

```env
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
OCR_LANG=eng+fra
```

If Tesseract is not available, disable **OCR for scanned PDF pages** to process normal, searchable PDFs. Image-only files require OCR to extract text.

### Configure the model

Edit `.env`, or override the Ollama model name and URL from the sidebar. Example:

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:3b
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

The **first** embedding-model use downloads a pretrained model from Hugging Face (internet required). After the model is cached, indexing and answering can work offline with Ollama running locally. Model loading can be CPU-intensive on modest laptops.

The project does not use a paid cloud API. However, if you change the Ollama URL to a remote host, prompts and retrieved excerpts will be sent to that host. Do not expose the Streamlit development server publicly: this project has **no login system or tenant isolation**.

## How the RAG pipeline works

```text
Document upload → extraction / OCR → page-aware chunks → multilingual embeddings
                                    → SQLite (chunks + vector blobs)

Question → multilingual embedding → cosine-similarity ranking → top-k excerpts
         → prompt with [S1], [S2]... evidence → local Ollama LLM → cited answer
```

`numpy` is used for exact cosine search; this keeps setup straightforward for coursework and small collections. It is not intended as a large-scale vector database. For a production system, use a dedicated vector store, background processing, auth, and stronger ingestion controls.

## Directory layout

```text
smartdoc-ai/
  app.py                       # Streamlit UI
  smartdoc/
    config.py                  # Environment configuration
    extraction.py              # PDF/DOCX/text/image extraction and OCR
    chunking.py                # Chunking with overlap
    storage.py                 # SQLite metadata, embeddings and chat
    ai.py                      # SentenceTransformer, cosine search and Ollama
  tests/
    test_core.py
  .streamlit/config.toml
  .env.example
  requirements.txt
  README.md
```

## Academic experiments to try

1. Ask questions **with** retrieved PDF evidence vs. ask the LLM the same question **without** the evidence.
2. Compare chunk lengths of 500, 900 and 1,500 characters.
3. Compare `top-k = 2, 5, 10` retrieved excerpts.
4. Ask questions whose answers **do not exist** in the PDFs, to test hallucination handling.
5. Time the retrieval step and generation step separately.

Assess factual correctness, citation support, refusal of unanswerable questions and response latency. A 20-question reference set is sufficient for a classroom demonstration, though not for a rigorous benchmark.

## Running tests

```bash
pytest -q
```

The tests focus on page-aware chunking, plain PDF/text extraction and SQLite persistence. The full Ollama and embedding models are intentionally **not** included in the unit tests, to avoid downloading large weights during automated checks.

## Limitations / privacy

- This is an educational single-user, local development app; it is **not** a production SaaS platform.
- Complex PDFs, charts, handwriting, tables, and OCR in other languages can require specialist extraction models.
- OCR works page by page when a PDF page has fewer than 40 extracted text characters.
- Responses may be wrong even with source citations; always verify crucial claims.
- Summary uses the **entire indexed text** through hierarchical LLM calls, which may be slow on long documents.
- Comparison uses **sampled passages**, not an exhaustive page-by-page comparison.
- Uploads and embeddings are stored unencrypted in `./data`, so secure your machine and avoid highly sensitive documents.
- The sidebar's configured LLM endpoint controls where excerpts are sent; a **remote** endpoint would send text off-device.
- No authentication, upload malware scanning, access controls, or per-user workspaces are included.

## Troubleshooting

- **Cannot communicate with Ollama:** Open Ollama, run `ollama pull qwen2.5:3b` and check `http://localhost:11434`.
- **TesseractNotFoundError:** Install the Tesseract executable and set `TESSERACT_CMD` or add it to PATH.
- **Missing OCR language:** Install the corresponding `tessdata` package or use `OCR_LANG=eng`.
- **Browser shows a loading skeleton or WebSocket errors:** Start the app with `.\run.bat` and leave its terminal window open. Refresh `http://127.0.0.1:8501` after Streamlit reports that the app is ready. If port 8501 is already in use, stop the other Streamlit process first.
- **First run takes a long time:** The embedding model downloads pretrained parameters on first use.
- **Different embedding model:** Documents indexed with one embedding model cannot be queried with another. Delete and reindex them after changing `EMBEDDING_MODEL`.
- **Memory usage:** Use smaller documents, a smaller Ollama model, or CPU mode; model weights are loaded separately from Python.
