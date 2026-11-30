# Evaluation report

Embedder: `tfidf-char-3-5` (fallback to TF-IDF because ModuleNotFoundError: No module named 'sentence_transformers').
Answerer: `extractive`. Knowledge base: 100 articles,
140 chunks. Abstention threshold: 0.25.

## Retrieval (article level, answerable questions only)

| mode | language | recall@1 | recall@3 | recall@5 | MRR@10 | ms_per_q |
|---|---|---|---|---|---|---|
| bm25 | all | 0.851 | 0.943 | 0.966 | 0.897 | 1.509 |
| bm25 | en | 0.831 | 0.930 | 0.958 | 0.881 |  |
| bm25 | hy | 0.875 | 1.000 | 1.000 | 0.938 |  |
| bm25 | ru | 1.000 | 1.000 | 1.000 | 1.000 |  |
| dense | all | 0.862 | 0.943 | 0.943 | 0.904 | 1.214 |
| dense | en | 0.831 | 0.930 | 0.930 | 0.883 |  |
| dense | hy | 1.000 | 1.000 | 1.000 | 1.000 |  |
| dense | ru | 1.000 | 1.000 | 1.000 | 1.000 |  |
| hybrid | all | 0.862 | 0.943 | 0.966 | 0.908 | 1.336 |
| hybrid | en | 0.831 | 0.930 | 0.958 | 0.887 |  |
| hybrid | hy | 1.000 | 1.000 | 1.000 | 1.000 |  |
| hybrid | ru | 1.000 | 1.000 | 1.000 | 1.000 |  |
| hybrid_rerank | all | 0.874 | 0.954 | 0.954 | 0.911 | 4.522 |
| hybrid_rerank | en | 0.859 | 0.944 | 0.944 | 0.898 |  |
| hybrid_rerank | hy | 0.875 | 1.000 | 1.000 | 0.938 |  |
| hybrid_rerank | ru | 1.000 | 1.000 | 1.000 | 1.000 |  |

Top-1 wins and losses against BM25, counted per question:

| mode | wins_vs_bm25 | losses_vs_bm25 |
|---|---|---|
| dense | 6 | 5 |
| hybrid | 3 | 2 |
| hybrid_rerank | 3 | 1 |

## Answers (mode `hybrid_rerank`)

| metric | value |
|---|---|
| answer_mode | hybrid_rerank |
| n_answerable | 87 |
| n_unanswerable | 6 |
| answer_contains_key_fact | 0.747 |
| cites_a_gold_article | 0.816 |
| mean_groundedness | 1.000 |
| false_abstention_rate | 0.046 |
| correct_abstention_rate | 0.667 |

## Example answers

- **Q013** (en): Students and registered nonprofit organisations get 30% off the Pro and Business plans. [KB-009] Students need a valid university email address or a student ID. [KB-009] The discount cannot be combined with other promotions. [KB-009]
- **Q019** (en): You can connect a subdomain such as shop.example.com instead of the root domain. [KB-014] Add only one DNS record: a CNAME for the subdomain (for example shop) pointing to sites.acmesites.app. [KB-014]
- **Q072** (hy): Մենք կուղարկենք վերականգնման հղում, որը գործում է 60 րոպե և կարող է օգտագործվել միայն մեկ անգամ։ [KB-086] Եթե գրանցվել եք Google-ով, օգտագործեք Continue with Google կոճակը, քանի որ այդ հաշիվներն առանձին գաղտնաբառ չունեն։ [KB-086]
- **Q081** (ru): Мы отправим ссылку для сброса пароля, которая действует 60 минут и может быть использована только один раз. [KB-094] Если письмо не пришло в течение нескольких минут, проверьте папку «Спам». [KB-094]
- **Q088** (en): If you lost your phone, log in with one of your backup codes and then set up 2FA again on the new phone. [KB-054] If you have no backup codes, contact support from the email address of the account. [KB-054]
- **Q093** (ru): Я не нашёл ответа в справочном центре. Пожалуйста, напишите в поддержку.

![retrieval](figures/retrieval_comparison.png)
