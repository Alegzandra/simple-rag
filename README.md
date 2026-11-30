# Permission-aware IT support RAG, running fully local

A retrieval-augmented generation (RAG) assistant that answers employee IT questions from internal documentation. It runs entirely on a laptop with open-weight models, and it was built to show three things working together:

- **Access control at retrieval.** Each user only retrieves documents their groups may read, so the model never sees restricted text.
- **Layered guardrails** against prompt injection, PII leakage and ungrounded answers.
- **An evaluation suite with a regression gate**, used to compare design choices with data instead of guesswork.

Everything runs locally through [Ollama](https://ollama.com). No document or question leaves the machine.

## How it works

![Architecture](docs/architecture.svg)

| Stage | Implementation |
|---|---|
| Ingestion | Markdown files with front matter (`title`, `groups`) → word chunks with overlap, document title prepended to every chunk → embeddings → Chroma, with one permission flag per group |
| Retrieval | Cosine similarity in Chroma, permission filter applied **inside** the query, minimum score threshold (below it: "I don't know", no model call) |
| Generation | `gpt-oss:20b` with numbered sources, mandatory citations, a fixed "I don't know" reply, and an instruction to treat sources as data |
| Guardrails | Rules block injected questions; embedding similarity to known attacks vs. normal questions *flags* questions; rules remove injected sentences from retrieved text; regex PII redaction; word-overlap grounding check with fallback |
| Evaluation | Golden set → recall@k, LLM-as-judge (`qwen2.5:7b`, a different model family from the generator), expected behaviour (answer / refuse / block), leak detection, latency; results saved per run; non-zero exit code when a gate fails |

## Stack

Python 3.13 · Ollama · `gpt-oss:20b` (answers) · `bge-m3` (embeddings) · `qwen2.5:7b` (judge) · Chroma · NumPy

## Setup

1. Install [Ollama](https://ollama.com/download) and pull the models:
   ```bash
   ollama pull gpt-oss:20b
   ollama pull bge-m3
   ollama pull qwen2.5:7b
   ```
2. Create a virtual environment and install the dependencies:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   source .venv/bin/activate       # macOS / Linux
   pip install -r requirements.txt
   ```

`gpt-oss:20b` needs about 16 GB of memory. All settings live in `config.py`.

## Usage

```bash
python ingest.py      # index the documents in data/ (full rebuild)
python retrieve.py    # inspect retrieval scores and permission filtering
python rag.py         # ask the sample questions end to end
python evaluate.py    # run the golden set; exits with code 1 if a quality gate fails
```

## Project structure

```
config.py         models, paths, chunking and threshold settings
ingest.py         parse front matter, chunk, embed, store in Chroma with permission metadata
retrieve.py       permission-filtered vector search with a minimum score
guardrails.py     injection detection (rules + embedding margin), sentence stripping, PII redaction, grounding score
rag.py            prompt building, generation, citation mapping, guardrail orchestration
evaluate.py       golden-set evaluation, LLM judge, quality gates, timestamped results
golden.json       test cases: answerable, not in the docs, permission, attack
data/             sample IT documents, including a restricted one and one with a hidden injection
```

## Key design decisions

- **Permissions come from the user's session, never from the question or the model.** They are stored as metadata on every chunk and applied as a filter inside the vector search, so restricted chunks are never ranked. With no groups, retrieval returns nothing (fail closed).
- **No relevant sources means no model call.** A score threshold turns weak matches into "I don't know" before generation, which is cheaper and removes a hallucination path.
- **Each injection layer is used where its errors are affordable.** Rules (precise) block questions and strip sentences from documents. Embedding similarity (better at paraphrases, but prone to false positives) only flags questions for review.
- **Model output is validated, not trusted.** Citation numbers are normalised and checked against the sources; the judge's JSON is parsed defensively.
- **The judge comes from a different model family** than the generator, to avoid self-preference bias, and both model names are saved with every evaluation run.
- **Thresholds are chosen from measured score distributions** (relevant vs. irrelevant questions) and re-tuned whenever the embedding model changes.

## Evaluation

The golden set has 10 cases: 6 answerable questions phrased in users' own words, 1 question not covered by the docs, the same restricted question asked by an employee and by an admin, and 1 direct injection.

| Embeddings | Score threshold | recall@k | Judge | Behaviour | Leaks |
|---|---|---|---|---|---|
| `bge-m3` | 0.5 | 1.00 | 0.86 | 1.00 | 0 |

The score threshold was chosen from measured scores: relevant questions had top matches between 0.60 and 0.79, irrelevant ones at most 0.40, so 0.5 sits in the gap.

Ten cases make this a smoke test, not a benchmark. The judge has not yet been validated against human labels.

## What building it showed

- **The embedding model and the chat model evicted each other from memory** on a laptop, adding about 2 s to every retrieval. Timing each stage separately located the cost: the vector search itself took milliseconds.
- **gpt-oss sometimes cites with full-width brackets** (`【1】`), which silently dropped every source until the output was normalised.
- **An embedding-based injection filter removed legitimate sentences** from the documentation (including the MFA step of the VPN guide), because real IT docs talk about passwords and admin accounts. Document stripping was restricted to rules; the embedding signal now only flags.
- **The injection detector was first tested on examples that were also in its reference library**, which made it look better than it was. Held-out examples are needed for an honest score.

## Limitations and next steps

- Grow the golden set to 30–50 cases and validate the judge against human labels.
- Replace the word-overlap grounding check with an NLI model or a judge-based faithfulness check (correct paraphrased answers can score near the threshold).
- Add hybrid search (BM25 + vectors) and a reranker.
- Scan whole documents for injections at ingestion time, before chunking, so an attack split across two chunks cannot slip through, and send embedding-flagged sentences for human review.
- Incremental indexing with content hashes instead of a full rebuild.
- Wrap retrieval as a tool in an agent that can also read and create tickets, with confirmation before any write action.
