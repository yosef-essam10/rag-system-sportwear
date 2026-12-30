# Stride Sportswear RAG Assistant

A complete, small retrieval-augmented generation (RAG) project: a messy store-guide PDF goes in,
clean grounded answers with sources come out.

```
PDF  ->  clean  ->  chunk  ->  embed  ->  FAISS index  ->  retrieve top-k  ->  Groq  ->  answer + sources
                                                                                        |
                                                                          FastAPI  and  Streamlit
```

The store in the document is fictional. Everything here runs on CPU, offline apart from two
downloads (the embedding model once, and the Groq API call).

## What it does

- Reads a 3-page store guide (opening hours, location, products, returns, delivery, payment).
- Cleans the text first: headers, footers, page numbers, a blank page, broken lines and stray
  spaces are all removed, and the before/after difference is printed and saved.
- Splits the text into section-aware chunks that keep their section title and page number.
- Embeds the chunks with `all-MiniLM-L6-v2` and stores them in a local FAISS index.
- Retrieves the best chunks for a question and asks Groq (`openai/gpt-oss-120b`) to answer using
  only those chunks.
- Refuses instead of guessing when the guide does not contain the answer.
- Serves the same pipeline through a FastAPI endpoint and a Streamlit chat UI.

## Project structure

```
sportswear-rag/
├── data/
│   ├── stride_sportswear_store_guide.pdf   # the messy source document
│   ├── cleaned_text.txt                    # output of the cleaning step
│   └── cleaning_report.md                  # before/after numbers, what was removed
├── images/                                 # brand images (optional, see below)
├── storage/
│   ├── index.faiss                         # built vector index (15 KB)
│   └── chunks.json                         # chunk text + metadata for the index
├── tools/
│   └── make_corpus_pdf.py                  # regenerates the PDF with its deliberate noise
├── tests/
│   └── test_pipeline.py                    # 19 offline tests, no API key needed
├── config.py                               # all settings and paths, read from .env
├── ingestion.py                            # PDF extraction + cleaning
├── chunking.py                             # section-aware chunking (+ naive baseline)
├── vectorstore.py                          # embeddings + FAISS build/save/load/query
├── rag.py                                  # retrieval, grounded prompt, Groq call
├── api.py                                  # FastAPI: /ask and /health
├── app.py                                  # Streamlit chat UI
├── build_index.py                          # clean -> chunk -> embed -> save, in one command
├── evaluate.py                             # runs the labelled question set
├── eval_set.py                             # the 11 answerable + 5 unanswerable questions
├── requirements.txt
├── .env                                    # put your Groq key here
└── .gitignore
```

## Quickstart

```bash
# 1. install (Python 3.10+)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. add your key: open .env and paste it after GROQ_API_KEY=
#    free key: https://console.groq.com/keys

# 3. build the index (only needed if storage/ is empty or the PDF changed)
python build_index.py

# 4. run the UI
streamlit run app.py               # http://localhost:8501

# 5. or run the API
uvicorn api:app --reload --port 8000
curl -s -X POST http://localhost:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "What time do you close on Friday?"}'
```

The index in `storage/` ships with the project, so step 3 is optional: it is there so the project
runs immediately after `pip install` and a key.

## Commands

| Command | What it does |
| --- | --- |
| `python build_index.py` | Clean the PDF, chunk, embed, write `storage/` |
| `python ingestion.py --show` | Print the cleaning summary and the cleaned text |
| `python chunking.py` | List the chunks with their section and page |
| `python chunking.py --compare` | Show why the naive fixed-size splitter retrieves worse |
| `python evaluate.py` | Retrieval check on the labelled questions (no key needed) |
| `python evaluate.py --with-llm` | Full end-to-end check including the model's refusals |
| `python -m unittest discover -s tests -v` | 19 offline tests |
| `python rag.py "your question" --show-context` | Ask from the terminal, see what was retrieved |
| `uvicorn api:app --reload` | FastAPI on port 8000, docs at `/docs` |
| `streamlit run app.py` | Chat UI on port 8501 |

## The corpus and the cleaning step

`data/stride_sportswear_store_guide.pdf` is written to be realistically messy, the way a document
exported from Word usually is:

- a running header and footer on every page, plus "Page X of 4" and a bare page number
- a fourth page that contains nothing but that header and footer
- a sentence cut in half by a hard line break
- `water-` / `proof` hyphenated across two lines
- runs of extra spaces and non-breaking spaces

`ingestion.py` handles each one: it detects lines that repeat across pages (comparing them with
the digits stripped, so "Page 1 of 4" and "Page 2 of 4" count as the same furniture), drops
standalone page numbers, rejoins hyphenated words, joins hard-wrapped lines back into sentences
while keeping headings on their own line, normalises whitespace, and drops pages that are empty
once the furniture is gone.

Result of `python ingestion.py`:

| Metric | Before | After |
| --- | --- | --- |
| Pages | 4 | 3 |
| Characters | 5,828 | 5,280 |
| Words | 1,018 | 941 |
| Repeated header/footer lines removed | - | 5 |
| Standalone page-number lines removed | - | 4 |
| Hyphenated words rejoined | - | 1 |
| Hard-wrapped lines joined | - | 37 |

`data/cleaned_text.txt` and `data/cleaning_report.md` are written by that step, so the effect is
visible rather than claimed.

## Chunking: the decision

**Section-aware chunking, with a sentence-aware sliding window for long sections** (900 characters
per chunk, 150 characters of overlap).

Why not a plain fixed-size splitter: this document is a set of short, self-contained sections, and
a customer question almost always belongs to exactly one of them. A blind 900-character cut lands
in the middle of a section and separates the facts from their heading, so the chunk that holds the
answer no longer says "Opening Hours" anywhere in it. Keeping the heading inside the chunk text is
what lets the words in the question ("opening hours", "returns", "delivery") match the right chunk.

The settings are in `config.py` (`CHUNK_MAX_CHARS`, `CHUNK_OVERLAP_CHARS`) and can be changed in
`.env`. Every chunk carries `section`, `page`, `pages` and a `chunk_id`, which is what the API and
the UI show as the source under an answer.

`python chunking.py --compare` builds a second index from a naive fixed-size splitter and prints
both results. With this document the section-aware version finds the fact in the top chunk for
10 of 11 questions, the naive one for 8 of 11, and the miss is instructive: asked
"What time does the store close on Friday?", the naive splitter returns a chunk that starts in the
middle of the parking paragraph, because the opening-hours block was cut in half.

## Embeddings and the vector store

- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions, about 80 MB, CPU-only.
  It is fast and strong on short factual passages, which is exactly what a store guide is.
  Vectors are L2-normalised, so the inner product FAISS computes is cosine similarity.
- **Vector store:** FAISS (`faiss-cpu`) with a flat exact index plus a JSON sidecar of chunk text
  and metadata. No server, no Docker, no key, one file on disk, and for a few dozen chunks an exact
  search is both simpler and faster than an approximate one. If this corpus grew to hundreds of
  thousands of chunks, `vectorstore.py` is the only file that would change (swap in Chroma or a
  hosted vector database; the rest of the pipeline only needs `build`, `save`, `load`, `query`).

## Generation and grounding

Model: **`openai/gpt-oss-120b`** on Groq (current production model; change it with `GROQ_MODEL`).

The answer must come from the retrieved chunks only. Three guards, because a prompt is a request,
not a guarantee:

1. **Relevance floor.** If the best chunk scores below `MIN_RELEVANCE_SCORE` (0.30) the pipeline
   refuses before calling the model. This is a cheap filter for clearly unrelated questions
   ("what is the capital of France?" scores 0.07), not a correctness check.
2. **Strict prompt.** The system prompt forbids outside knowledge, requires the exact sentence
   "I don't have that information in the store guide." when the answer is absent, caps the answer
   at one to three sentences and tells the model to copy numbers, prices and times exactly.
3. **Numeric support check.** After generation, every number in the answer must also appear in the
   retrieved context. A model that invents "EGP 1,750" gets its answer replaced with the refusal.

A note on what a score threshold can and cannot do here: "How much does a Decathlon running shoe
cost?" scores 0.61 against the product-range chunk, because the guide really does discuss running
shoe prices. It simply never mentions Decathlon. No similarity threshold can tell those apart, so
the refusal for that class of question has to come from the model, which is why guard 2 exists and
why `evaluate.py --with-llm` checks it.

## Evaluation

`eval_set.py` holds 11 questions the guide answers and 5 it does not. `python evaluate.py` checks
retrieval only and needs no key:

```
Retrieval: 11/11 answerable questions had the expected fact in the top-4
Relevance floor: refused 0/5 unanswerable questions before calling the model
```

The second line is the honest one: four of the five unanswerable questions score between 0.30 and
0.62, above the floor, because the guide is about that subject but not that question. Those are
refused by the model, which `python evaluate.py --with-llm` verifies when a key is present.

`python -m unittest discover -s tests` runs 19 offline tests covering the cleaning, chunk metadata,
the sliding window, retrieval for known questions, the prompt contents, the numeric guard, and the
refusal paths (the model is stubbed, so no key is needed).

## Configuration

Everything lives in `.env`; the defaults are what the project was tested with.

| Variable | Default | Meaning |
| --- | --- | --- |
| `GROQ_API_KEY` | *(empty)* | Your Groq key. The only required setting. |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Chat model on Groq. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model. |
| `TOP_K` | `4` | Chunks retrieved per question. |
| `MIN_RELEVANCE_SCORE` | `0.30` | Below this, refuse without calling the model. |
| `CHUNK_MAX_CHARS` | `900` | Chunk size. |
| `CHUNK_OVERLAP_CHARS` | `150` | Overlap between windows inside a long section. |
| `MAX_ANSWER_TOKENS` | `512` | Answer budget. |
| `TEMPERATURE` | `0.1` | Low, for factual answers. |

## Troubleshooting

**"GROQ_API_KEY is not set"** - open `.env` in the project folder, paste the key after
`GROQ_API_KEY=`, save, restart the app. Retrieval works without a key; only the generated answer
needs one.

**"Groq rejected the API key"** - the key is wrong, revoked, or has a stray space. Create a new one
at https://console.groq.com/keys.

**"The vector index has not been built yet"** - run `python build_index.py`.

**First run is slow** - the embedding model (about 80 MB) downloads once and is then cached in
`~/.cache/huggingface`.

**Linux install is heavy** - plain `pip install torch` pulls the CUDA build. For CPU only:
`pip install torch --index-url https://download.pytorch.org/whl/cpu` before
`pip install -r requirements.txt`.

**Port already in use** - `uvicorn api:app --port 8001` or `streamlit run app.py --server.port 8502`.

**Streamlit reruns on every file save** - add `--server.fileWatcherType none`.

## Brand images

Three optional files in `images/`, all picked up by name:

| File | Where it is used | If it is missing |
| --- | --- | --- |
| `logo.png` (or `.svg`, `.jpg`, `.jpeg`, `.webp`) | Header lockup at the top of the page, above the chat and the input box | A styled "S" letter mark is drawn instead |
| `logo-square.png` | Avatar next to every assistant reply (32 px), and the browser-tab icon | Streamlit's default assistant icon; default tab icon |
| `logo-white.png` | Wordmark at the top of the sidebar | No sidebar brand, everything else unchanged |

The white lockup is drawn on a small dark chip inside the sidebar, because white artwork on the
light grey sidebar is unreadable otherwise. The square tile is the browser-tab icon because a
horizontal lockup turns into a smudge at 16 px; the white lockup is the alternate if you prefer it.

The header image is sized to its column, so it stays modest on a desktop and shrinks on a narrow
phone screen. Streamlit draws chat avatars at 32 px, so the square mark reads well without
dominating the conversation. Replace any of the three by dropping your own file with the same name;
delete one and the app keeps working on the fallback.

## Notes

- The store, its staff, phone numbers and policies are invented for this project. The domain
  `stride-sportswear.example` is reserved for documentation.
- The project collects nothing and sends nothing anywhere except the retrieved context and the
  question to Groq.
