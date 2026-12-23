# Failure analysis

What went wrong in each configuration, and why. 40 of the 50 questions have an answer in the reports. The other 10 don't, and all four configurations refused all 10.

A question can fail in two places. Either **search** doesn't put a good passage in the 4 sent to the LLM, or the passage is there and the **LLM** misuses it.

| 40 covered questions | A. Vectors | B. Hybrid | C. Vectors + reranker | D. Hybrid + reranker |
|---|---|---|---|---|
| Good passage missing from the top 4 | 22 | 21 | 16 | 12 |
| Passage present, but the LLM refuses | 2 | 4 | 3 | 5 |
| Passage present, answer judged wrong | 7 | 5 | 8 | 7 |
| Passage present, answer judged correct | 9 | 10 | 13 | 16 |

Correct answers total 11, 11, 13 and 16: in A (2) and B (1), some answers were judged correct although no good passage was in the top 4. Correctness comes from a local LLM judge, which agreed with my own blind grading on 18 answers out of 20.

## A. Vectors only

- **Failure:** the right passage exists but ranks too low. For the closing of Cascades' Niagara Falls plant (q05), it ranks 9th, so the LLM describes another closing, in 2023.
- **Probable cause:** reports from the same company look almost identical from one year to the next, and embeddings blur names, years and periods.
- **Lesson:** semantic similarity alone doesn't separate near-duplicate documents.

## B. Hybrid (vectors + BM25)

- **Failure:** it fixes some questions and breaks others. Compared with A, 4 questions gain a good passage in the top 4 (q05, q12, q20, q34) and 3 lose it (q23, q27, q30).
- **Probable cause:** common financial terms match every company. For Quebecor's adjusted EBITDA (q27), passages from WSP, BCE and Gildan move up, and the right one drops from 2nd to 6th.
- **Lesson:** keyword search brings in new good candidates (28 in the top 10, against 24), but rank fusion doesn't order them well enough.

## C. Vectors + reranker

- **Failure:** 7 questions gain a good passage in the top 4 and 1 loses it, but the top 10 barely moves (25 against 24).
- **Probable cause:** the reranker only reorders the 20 passages found by vector search. It can't recover one that isn't there (q01, q13, q20, q34).
- **Lesson:** reranking fixes the order, not the coverage.

## D. Hybrid + reranker

The best configuration: compared with A, 12 questions gain a good passage in the top 4 and 2 lose it. It still fails on 24 of the 40 questions.

**The passage is missing (12).**

- *Several documents* (q35, q36, q38, q40): the 4 passages often cover a single company. For "Quebecor or BCE?" (q40), all 4 come from Quebecor. One search isn't enough; the question should be split into one search per company or period.
- *A segment instead of the whole company* (q27, q30): for Quebecor's adjusted EBITDA, the top passages give figures for single business segments, and the LLM reports 68.1 M$ instead of 2,393.2 M$.
- *The wrong period* (q17): the LLM gives the sales of nine months instead of the full year.
- *Never in the top 10, in any configuration* (q02, q16, q19, q22), or ranked 6th (q11).

**The passage is there, but the LLM refuses (5).**

- q31, q32 and q34 need two pieces of information, and only one was found. Refusing is the right behaviour here; the search is incomplete.
- q01 and q21 are real LLM errors: the figure is in the 1st and 3rd passages.

**The passage is there, but the answer is judged wrong (7).**

- *Wrong event, line or period* (q05, q23, q26): for Air Canada's 2024 net income, the LLM picks 644 M$, which is another period, when 1,720 M$ is in the same passage.
- *Wrong calculation* (q33): both sales figures are right, but the growth rate is the one for a single year.
- *Incomplete or muddled* (q08, q37): for Cascades' sales (q37), both figures are right but the change between them is missing.
- *Judge error* (q20): 17.6 billion is a correct rounding of 17,572 million. The verdict was left as is, so the score wasn't edited by hand.

**Lesson:** once search improves, the 3B model becomes the limit. Next, I would try a larger model, then one search per company for comparisons.
