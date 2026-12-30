# RAG assistant: does better search give better answers?

I built this assistant to answer questions about my personal documents: lease, home insurance, phone plan, warranties. It runs entirely on my laptop, cites its sources, and says so when it can't find the answer.

Six short documents were too few to tell a good search from a bad one. So I tested the same assistant on 50 real company reports (12 companies, 3,966 pages) and compared four search methods.

It uses only open-source models: no API key, no cost, and no document leaves the computer.

![Terminal session: questions asked in French, answers with their sources, and a refusal](docs/demo.svg)

*A real session ([text version](docs/demo.txt)), in French like the documents:*

- *On the personal documents (fictional ones here), "How much notice do I need to give to cancel my gym membership?" Answer: 30 days. The model didn't cite a passage, so all four it received are listed.*
- *On the 50 reports, "About how many employees did WSP have at the end of 2024?" Answer: about 72,800, with the source page.*
- *"Should I buy BCE shares?" The assistant refuses: "I can't find this information in your documents."*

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

![Chart: good passages and correct answers for each configuration](docs/scores.svg)

![Chart: for each configuration, how many questions end with a correct answer, a wasted passage or a missing passage](docs/outcomes.svg)

**What I learned**

1. **Keywords and reranking work best together.** Keywords find passages that vectors miss; the reranker puts them in the right order. Alone, each one helps less.
2. **Better search isn't enough.** In D, the model has a good passage in front of it 28 times but answers correctly only 16 times. A 3B model misreads tables and mixes up periods.
3. **Comparing companies stays hard.** At most 1 of the 10 multi-document questions is answered correctly, because one search rarely finds every document needed.

What failed and why: [failure_analysis.md](failure_analysis.md).

## How it works

```mermaid
flowchart TB
    subgraph prep ["1. Prepare (once)"]
        direction LR
        docs["Documents<br/>PDF, Markdown, text"] --> chunks["800-character chunks<br/>+ company, report, page"]
        chunks --> embed["nomic-embed-text<br/>embeddings"] --> chroma[("ChromaDB")]
    end
    subgraph search ["2. Search (SEARCH_MODE)"]
        direction LR
        q["Question<br/>CLI or REST API"] --> vec["Vector search<br/>top 20"]
        q --> bm25["BM25 keywords<br/>top 20"]
        vec --> rrf["Rank fusion<br/>(RRF)"]
        bm25 --> rrf
        rrf --> rerank["Cross-encoder reranker<br/>ONNX, reads up to 40"]
    end
    subgraph answer ["3. Answer"]
        direction LR
        top4["4 best chunks"] --> llm["llama3.2 3B<br/>temperature 0"]
        llm --> ok["Answer<br/>with cited sources"]
        llm --> no["Refusal<br/>if the answer isn't there"]
    end
    prep --> search --> answer
```

The diagram shows configuration D, the default. `SEARCH_MODE` switches parts of step 2 off: `vector` (A), `hybrid` (B), `vector+rerank` (C) or `hybrid+rerank` (D).

The LLM must use only the 4 chunks it receives, cite them, and refuse if the answer isn't there.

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
python -m rag_assistant.reranker        # downloads the reranker, about 490 MB

# Demo on six fictional personal documents (lease, insurance, phone plan...)
python -m rag_assistant ingest
python -m rag_assistant ask "Quel préavis dois-je donner pour annuler mon abonnement au gym ?"
```

This runs the best configuration measured, hybrid search with reranking. To skip the 490 MB download, set `SEARCH_MODE=vector`.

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

## My role

The code was written with Claude. The decisions below are mine, some of them chosen among options Claude proposed.

**Architecture**

- Everything runs locally with open-source models, so private documents never leave the computer.
- One pipeline with four search modes, chosen by a single setting, instead of four copies of the code.
- ONNX rather than PyTorch to run the reranker, which keeps the installation light.
- Stop at four configurations and publish, rather than keep adding features.

**Experiment design**

- The use case and the corpus: helping investors find facts in real company reports, with no generated documents. I asked for about 50 reports so that the search would really be put to the test.
- Two improvements, tested separately (B and C), then together (D), against a simple baseline (A). Chunks, embeddings, LLM and temperature stay the same, so a difference comes from the search method.
- Four kinds of questions: simple facts, figures in tables, several documents, and no answer at all, because an assistant must also know when to say no.
- One rule: every published number comes from a real run, with its result file.

**Validation**

- I approved the 50 questions and their reference answers before any measurement.
- After A's first results, I approved scoring passages by content rather than by page, and kept the first result file so the change is visible.
- I graded 20 answers by hand, without seeing the judge's verdicts: we agreed on 18.
