# RAG assistant: does better search give better answers?

A local assistant that answers questions about documents in French, cites its sources, and says so when it can't find the answer. I used it to compare four search methods on 50 real annual and quarterly reports (12 companies, 3,966 pages).

Everything runs on a laptop with open-source models: no API key, no cost, and no document leaves the computer.

## Results

50 questions, asked in French: 40 with an answer in the reports, 10 without. See the [list with English translations](eval/questions.md).

| | A. Vectors | B. Vectors + keywords | C. Vectors + reranker | D. All three |
|---|---|---|---|---|
| Good passage ranked 1st | 8/40 | 11/40 | 14/40 | **17/40** |
| Good passage in the 4 sent to the LLM | 18/40 | 19/40 | 24/40 | **28/40** |
| MRR@10 | 0.327 | 0.386 | 0.462 | **0.561** |
| Correct answers (LLM judge) | 11/40 | 11/40 | 13/40 | **16/40** |
| Correct refusals | 10/10 | 10/10 | 10/10 | 10/10 |

Full table with confidence intervals: [results/comparison.md](results/comparison.md).

**What I learned**

1. **Keywords and reranking work best together.** Keywords find passages that vectors miss; the reranker puts them in the right order. Alone, each one helps less.
2. **Better search isn't enough.** In D, the model has a good passage in front of it 28 times but answers correctly only 16 times. A 3B model misreads tables and mixes up periods.
3. **Comparing companies stays hard.** At most 1 of the 10 multi-document questions is answered correctly, because one search rarely finds every document needed.

What failed and why: [failure_analysis.md](failure_analysis.md).

## How it works

1. **Prepare:** PDFs are split into 800-character chunks, labelled with company, report and page, then stored in ChromaDB with their embeddings (`nomic-embed-text`).
2. **Search:** vector search, plus BM25 keywords and a multilingual cross-encoder depending on `SEARCH_MODE`.
3. **Answer:** the 4 best chunks go to `llama3.2` (3B, temperature 0). It must use only those chunks, cite them, and refuse if the answer isn't there.

The code is in `rag_assistant/`; start with `core.py`.

## How it was measured

- Only the search method changes: same chunks, embeddings, LLM, prompt and questions.
- A passage is good if it contains the answer, for the right company. **I changed this rule after seeing A's first results:** I first required a specific page, but reports repeat the same facts on several pages. The first result file is kept.
- Raw results are in `results/`. Report excerpts were removed before publishing, since they belong to the companies; each passage is still identified by document and page.
- Answers are graded by a local judge, `gemma3:4b`. I also graded 20 answers by hand (5 per configuration, picked at random), without seeing the configuration or the judge's verdict: we agreed on **18 out of 20**. The judge was once too strict and once too lenient. Details: [results/correction_humaine.json](results/correction_humaine.json).

## Try it

You need [Ollama](https://ollama.com/download) and Python 3.12.

```bash
ollama pull llama3.2 && ollama pull nomic-embed-text
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Demo on six fictional personal documents (lease, insurance, phone plan...)
python -m rag_assistant ingest
python -m rag_assistant ask "Quel préavis dois-je donner pour annuler mon abonnement au gym ?"
```

A REST API is also available: `uvicorn rag_assistant.api:app`, or `docker compose up --build`.

To reproduce the benchmark (the reports are downloaded from the companies' websites, not redistributed here):

```bash
ollama pull gemma3:4b
export ENV_FILE=finance.env
python scripts/fetch_corpus.py
python -m rag_assistant.reranker        # downloads the reranker, about 490 MB
python -m rag_assistant ingest          # 22,360 chunks: slow on a laptop
python -m rag_assistant.benchmark run
```

## Limitations

- 50 questions show a trend, not a certainty: the gaps between neighbouring configurations are within the margin of error.
- Response times aren't compared, because the configurations weren't measured under the same conditions.
- Scanned documents aren't read, and each question is handled on its own.
- This is not financial advice: the assistant is instructed to refuse questions like "should I buy this stock?".

## Who did what

The code was written with Claude. I chose the use case and the corpus, validated the 50 questions and their reference answers, and graded 20 answers by hand to check the judge.
