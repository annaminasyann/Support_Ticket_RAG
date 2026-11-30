# Support Ticket RAG

Most support tickets at a SaaS company ask something the help center already answers. If the right article can be found and quoted automatically, an agent (or the customer) gets the answer in seconds and the team can spend its time on the hard tickets. This project is a retrieval augmented question answering system over a help center: it finds the relevant articles, answers in a few sentences, and cites the article ids so every claim can be checked.

It connects to my bachelor capstone, where I clustered about 46,000 real support conversations in 93 languages to find what customers ask about. Clustering tells you what the common questions are; this project is the next step, answering them from the documentation. Because the capstone data showed how multilingual support is, the knowledge base here includes Armenian and Russian articles too.

The help center is synthetic. I wrote 100 articles for a made-up website builder called "Acme Sites" (billing, domains, SSL, email, editor, AI features, SEO, backups, account security, e-commerce, integrations, privacy). The articles, the evaluation questions and all numbers below are from this project only. This is a personal portfolio project.

## Architecture

```mermaid
flowchart LR
    KB[(data/kb/*.md<br/>100 articles<br/>en, hy, ru)] --> CH[kb.py<br/>sentence chunks, about 60 words,<br/>1 sentence overlap]
    CH --> BM[BM25<br/>stemmed words]
    CH --> DE[Dense index<br/>sentence-transformers if available,<br/>else char n-gram TF-IDF]
    Q[question] --> BM
    Q --> DE
    BM --> F[Reciprocal rank fusion]
    DE --> F
    F --> RR[Reranker<br/>top 20 candidates]
    RR --> CONF{enough of the<br/>question covered?}
    CONF -- no --> NF[abstain in the<br/>question's language]
    CONF -- yes --> ANS{LLM_BASE_URL set?}
    ANS -- no --> EX[extractive answerer<br/>offline, no API key]
    ANS -- yes --> LLM[OpenAI-compatible<br/>chat model]
    EX --> OUT[answer with KB-xxx citations]
    LLM --> OUT
    OUT --> API[FastAPI /ask]
    OUT --> UI[Streamlit demo]
    EV[data/eval/questions.jsonl<br/>93 labeled questions] --> E[evaluate.py<br/>recall@k, MRR, groundedness]
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make eval      # runs the evaluation, writes reports/ (a few seconds)
make serve     # API on http://localhost:8000, try POST /ask
make demo      # Streamlit app on http://localhost:8501
```

`make test` runs the 34 tests and `make lint` runs ruff. Example request:

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How long does a domain transfer take?"}'
```

To use a language model for the answer step, set the variables from `.env.example`. Any OpenAI-compatible `/chat/completions` endpoint works, for example a local Ollama server (`LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=llama3.1`). If the call fails, the pipeline logs it and falls back to the extractive answer. To use real embeddings, `pip install -e ".[embeddings]"` and the multilingual MiniLM model is tried first.

## Which embedder the numbers use

All results below use the TF-IDF fallback. The machine I ran this on could not reach the Hugging Face hub (the network policy blocked `huggingface.co`), so I could not download a sentence-transformers model, and I did not install the package either. `load_embedder()` tries sentence-transformers first and falls back automatically; the reason is written into `reports/eval_results.md` and shown by `GET /health`. The sentence-transformers code path is covered by a test with a fake model, but I have not run it with a real model, so I do not have numbers for it.

The fallback is a character n-gram (3 to 5) TF-IDF model. It is not semantic, so in the tables "dense" means "a second vector-space retriever that behaves differently from BM25", not "semantic search".

## Results

The evaluation set has 93 questions that I wrote and labeled with the article ids that answer them: 71 English, 8 Armenian and 8 Russian answerable questions, plus 6 questions the help center does not answer. The questions are paraphrased, not copied from the articles ("Do you take bitcoin?" for an article that says "we do not accept cryptocurrency").

Article-level retrieval on the 87 answerable questions:

| Mode | recall@1 | recall@3 | recall@5 | MRR@10 | ms per query |
| --- | --- | --- | --- | --- | --- |
| BM25 | 0.851 | 0.943 | 0.966 | 0.897 | 1.5 |
| Dense (TF-IDF fallback) | 0.862 | 0.943 | 0.943 | 0.904 | 1.2 |
| Hybrid (RRF) | 0.862 | 0.943 | 0.966 | 0.908 | 1.3 |
| Hybrid + rerank | 0.874 | 0.954 | 0.954 | 0.911 | 4.5 |

![Retrieval comparison](reports/figures/retrieval_comparison.png)

The honest reading of this table is that the four configurations are close. With 87 questions, one question is 1.1 percentage points. Counting per question, hybrid with reranking gets the top-1 article right on 3 questions where BM25 is wrong and is wrong on 1 where BM25 is right. That is a small, consistent gain, not a proven one. I use hybrid + rerank as the default because it has the best recall@1 and MRR, and it costs about 3 ms more per question. It is slightly worse than BM25 at recall@5 (one question drops out of the top 5).

By language (hybrid + rerank): English recall@1 0.859, Armenian 0.875, Russian 1.000. The Armenian and Russian sets are small (8 questions each) and the articles in those languages are fewer, so they are easier; do not read these as "it works better in Russian".

The misses are mostly vocabulary mismatch, which is what a semantic embedder should fix: "Do you take bitcoin?" (the article says cryptocurrency), "Do you take a commission on each sale?" (the article says transaction fee), "My card was declined" (the article says the payment fails).

Answers on all 93 questions (hybrid + rerank, extractive answerer):

| Metric | Value |
| --- | --- |
| Answer contains the expected key fact | 74.7% of answerable |
| Answer cites a gold article | 81.6% of answerable |
| Groundedness (share of sentences supported by the cited article) | 1.000 |
| False abstention (answerable, but the system said "not found") | 4.6% (4 of 87) |
| Correct abstention on unanswerable questions | 4 of 6 |

Groundedness is 1.0 by construction here, because the extractive answerer only copies sentences from the cited chunks. The check is meant for the LLM path, where a model can add facts that are not in the context; there is a test where an invented sentence lowers the score to 0.5. The key fact rate is the weakest number: the extractive answerer often picks the sentence that introduces the topic instead of the one with the detail. A language model would do better at that step, which is why the interface for one is there.

Full tables, per-question results and example answers in all three languages are in [`reports/eval_results.md`](reports/eval_results.md).

## Design decisions

**Hybrid retrieval with rank fusion.** BM25 is good at exact terms like "CAA", "EPP" or "WOFF2", vector retrieval is better at word forms and (with a real embedding model) paraphrases. Reciprocal rank fusion combines the two rankings without having to calibrate their scores against each other.

**Multilingual handling without a translation step.** Tokenizing is Unicode-aware and script-aware. Russian and Armenian are heavily inflected, so the BM25 tokenizer keeps the first five letters of Cyrillic and Armenian words, which merges most case forms ("пароль", "пароля"). Armenian puts its question mark inside the word ("Ինչպե՞ս"), so those marks are removed before tokenizing. The character n-gram vectors handle word forms naturally. "Not found" messages are returned in the language of the question.

**Reranker fallback.** A cross-encoder would be the normal choice, but it needs a model download too. The fallback reranker scores each of the top 20 candidates by the IDF-weighted share of question words it contains, with extra weight on the title. It is simple, and the gain it gives is small, which the table shows.

**Abstention.** Before answering, the pipeline checks what share of the question's words (IDF-weighted) appear in the best of the top three chunks. Questions about things the help center never mentions contain rare words that appear nowhere ("weekends", "FTP"), so the share is low. I picked the threshold (0.25) by looking at this same evaluation set, so the abstention numbers are optimistic.

**Citations are checked.** The LLM answerer drops any cited id that was not in the context it was given, and the evaluation measures groundedness against the cited articles only.

**Provider-agnostic LLM client.** It is a plain `httpx` call to `/chat/completions`, configured by `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`. No vendor SDK, so it works with hosted and local models. The tests use `httpx.MockTransport`, so CI never calls a real model.

## Project layout

```
data/kb/                 100 articles in markdown with front matter
data/eval/               93 labeled questions (JSONL)
src/support_rag/
    text.py              language detection, tokenizing, sentence splitting
    kb.py                loading and chunking
    embeddings.py        sentence-transformers or TF-IDF fallback
    retrieval.py         BM25, dense, RRF, reranker
    answer.py            extractive answerer and OpenAI-compatible LLM client
    pipeline.py          retrieval + abstention + answering
    evaluate.py          metrics and report
    api.py               FastAPI app
app/streamlit_app.py     demo UI
tests/                   pytest, including the API and the Streamlit app
```

## Limitations

- The knowledge base and the questions are written by me, for this project. Real help centers are bigger, messier and contradict themselves, and real customer questions are longer and less clear.
- The evaluation set is small (93 questions), so differences of one or two points between configurations are noise.
- All numbers use the TF-IDF fallback. I expect a multilingual embedding model to fix most of the vocabulary-mismatch misses and to make cross-language questions possible (an English question about an Armenian-only article), but I have not measured it.
- The abstention threshold was tuned on the evaluation set.
- The groundedness check is lexical. It catches invented facts but not a sentence that reuses the right words with the wrong meaning.
- I have not evaluated the LLM answer path against a real model; it is tested only with a mocked endpoint.

## License

MIT, see [LICENSE](LICENSE).
