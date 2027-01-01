# How the project works

Legend: 🎓 = from the course, ➕ = added (not in the course).

## 1. The idea in one sentence
We take an answer written by an LLM, find the document sentences that talk about the same thing (**evidence retrieval**), check with 4 independent signals whether that evidence really **supports** the answer, and combine the signals into a probability **P(hallucinated)**.

## 2. Steps to reach the solution

![steps](../figures/project_steps.png)

| # | Step | What we did | Why |
|---|---|---|---|
| 1 | Get the data | HaluEval QA: each question has a document, a right answer and a hallucinated answer. We make 2 labelled rows per question | We need labelled supported / hallucinated examples |
| 2 | Clean and explore | Remove duplicates, take 2,000 questions, look at answer length and question types | To know the data and find its shortcuts |
| 3 | Split 70 / 15 / 15 | Train / validation / test, grouped by document | To tune without touching the test set and without leakage |
| 4 | Retrieve evidence | Cut the document into sentences, keep the 2 closest to the claim | A verifier needs the right sentence, not the whole text |
| 5 | Compute 4 signals | Lexical, entity, semantic, NLI | Each signal catches a different kind of hallucination |
| 6 | Build 8 models | From a simple baseline to the hybrid | To compare an advanced model with a simple baseline |
| 7 | Tune on validation | Thresholds, `C`, KerasTuner, BERT learning rate, ablation | Fair choice of every setting |
| 8 | Test once | Accuracy, Precision, Recall, F1, AUROC, confusion matrices, bootstrap intervals | Final, unbiased numbers |
| 9 | Stress tests | Calibration, risk–coverage, robustness on harder hallucinations | To know if the detector can be trusted |
| 10 | Explain and demo | Error analysis and a statement-level verifier | To understand failures and show the system working |

## 3. What we used

| Tool / model | Used for | Source |
|---|---|---|
| pandas, NumPy, matplotlib | data handling, statistics, figures | 🎓 |
| Regular expressions | normalization, sentence segmentation | 🎓 Week 2 |
| spaCy `en_core_web_sm` | Named Entity Recognition | 🎓 Week 3 |
| scikit-learn `TfidfVectorizer`, `LogisticRegression` | lexical similarity, baseline, hybrid classifier | 🎓 Weeks 4–5 |
| Keras `Embedding`, `Bidirectional(LSTM)`, `Dropout`, `EarlyStopping` | BiLSTM pair classifier | 🎓 Week 6 |
| KerasHub `bert_tiny_en_uncased` | fine-tuned BERT pair classifier | 🎓 Weeks 7–9 |
| KerasTuner `RandomSearch` | hyperparameter search | 🎓 Week 10 |
| Precision, Recall, F1, confusion matrix | evaluation | 🎓 Week 10 |
| scikit-learn `GroupShuffleSplit` | leakage-free split | ➕ |
| Sentence-BERT `all-MiniLM-L6-v2` | sentence embeddings, evidence retrieval, semantic similarity | ➕ |
| NLI cross-encoder `nli-deberta-v3-xsmall` | evidence verification (entailment / contradiction / neutral) | ➕ |
| AUROC, Brier score, ECE, reliability diagram, risk–coverage | confidence analysis | ➕ |
| Bootstrap resampling | confidence intervals, model comparison | ➕ |
| Rule-built adversarial hallucinations | robustness test | ➕ |

## 4. How the system works

![pipeline](../figures/pipeline.png)

### 4.1 Data: HaluEval QA
- **Origin:** HotpotQA questions with their Wikipedia supporting sentences (the *document*). The HaluEval authors asked ChatGPT to write a **plausible but wrong** answer for each question.
- **One row:** `knowledge`, `question`, `answer`, `label` (0 = supported, 1 = hallucinated).
- **Example (illustrative, simplified):**
  - Document: "…Arthur's Magazine (1844–1846) was an American literary periodical…"
  - Question: "Which magazine was started first, Arthur's Magazine or First for Women?"
  - Right answer: "Arthur's Magazine" (label 0)
  - Hallucinated answer: "First for Women was started first" (label 1)
- **Question types** (used in the error analysis): yes/no, numeric/date, entity/other.

### 4.2 Preprocessing 🎓 (Week 2)
- **Normalization:** lowercase, unify quotes, keep letters and digits, collapse spaces.
- **Tokenization and stop-word removal:** to compare the answer's *content words* with the document's.
- **Sentence segmentation:** the document is cut into sentences with a regular expression.
- **Claim building:** an answer like "1889" means nothing alone, so it becomes `The answer to the question "…?" is 1889.`

### 4.3 The split: 70% train / 15% validation / 15% test, grouped by document

1. **We need a validation set.** We choose thresholds, `C`, KerasTuner hyperparameters, the BERT learning rate and the feature sets. Choosing them on the test set would make the test score too optimistic (*test-set leakage*). The test set is used **once**, at the end.
2. **Group split, not a random split.** The right and hallucinated answers of one question share the **same document**. A random split could put one in train and the other in test. `GroupShuffleSplit` keeps every document in exactly one partition, and an `assert` checks that there are 0 shared documents.

### 4.4 Evidence retrieval ➕ (Sentence-BERT)
- **Name:** Sentence-BERT, a *bi-encoder*. Model `all-MiniLM-L6-v2`: 22M parameters, 384-dimensional vectors.
- **How:** a small Transformer encodes each sentence **separately** into one vector. Sentences with similar meaning get close vectors.
- **Here:** we encode every document sentence and the claim, compute the **cosine similarity**, and keep the **top-2** sentences as evidence.

### 4.5 The four verification signals

**A. Lexical check 🎓 (TF-IDF, Weeks 4–5)**

| Feature | Meaning |
|---|---|
| `lex_tfidf_best` | TF-IDF cosine between the claim and the most similar sentence |
| `lex_tfidf_full` | TF-IDF cosine between the claim and the whole document |
| `lex_ans_in_doc` | 1 if the answer appears word-for-word in the document |
| `lex_ans_overlap` | fraction of the answer's content words found in the document |
| `lex_novel_words` | answer words that are **not** in the document |
| `lex_novel_numbers` | numbers or dates in the answer that are **not** in the document |

The TF-IDF vocabulary is fitted on the **training set only**.

**B. Entity check 🎓 (spaCy NER, Week 3)**
spaCy finds the named entities of the answer (PERSON, ORG, GPE, DATE…). An entity that is absent from the document is a typical hallucination. Features: `ner_n_ents`, `ner_unsupported`, `ner_unsupported_ratio`.

**C. Semantic check ➕ (Sentence-BERT)**
`sem_max_sim`, `sem_mean_sim`, `sem_ans_max_sim`: cosine similarity between the claim (or the answer alone) and the document sentences.
**Limit:** "founded in 1875" and "founded in 1975" have almost the same embedding. Similarity says the *topic* matches, not that the *fact* is right. The sanity-check cell in Part 4 of the notebook shows this on a small example.

**D. Evidence verification ➕ (NLI cross-encoder)**
- **Name:** Natural Language Inference. Model `cross-encoder/nli-deberta-v3-xsmall`, a DeBERTa-v3 Transformer trained on SNLI and MultiNLI.
- **Input:** a *premise* (the evidence) and a *hypothesis* (the answer), read **together**: `[CLS] premise [SEP] hypothesis [SEP]`, like BERT with two segments.
- **Output:** 3 probabilities: **entailment** (the evidence proves it), **contradiction** (the evidence says the opposite), **neutral** (the evidence does not say).
- **Variants computed:** premise = best sentence, top-2 sentences or whole document; hypothesis = claim sentence, answer alone or question + answer. The validation set decides which variant is used.

**Bi-encoder vs cross-encoder:** the bi-encoder is fast and its vectors are cached, so it **retrieves**. The cross-encoder connects every word of the claim with every word of the evidence through self-attention, so it is slower but more precise, and it **verifies**.

### 4.6 The 8 models
Every model gives a score where **higher means more likely hallucinated**. The threshold is chosen on **validation** (maximum F1 of the hallucinated class) and applied unchanged to the test set.

| # | Model | Source | Details |
|---|---|---|---|
| M0 | Answer-only control | 🎓 TF-IDF + LR | Never sees the document. Measures the dataset shortcuts |
| M1 | **Baseline**: lexical + NER + Logistic Regression | 🎓 | `C` ∈ {0.1, 1, 10} chosen on validation |
| M2 | BiLSTM pair classifier + KerasTuner | 🎓 | Input `claim [SEP] evidence`; RandomSearch on embed_dim, units, dropout, learning rate |
| M3 | Sentence-BERT similarity | ➕ | zero-shot: score = 1 − cosine |
| M4 | NLI verification | ➕ | zero-shot: score = 1 − P(entailment); 6 variants compared |
| M5 | BERT-tiny fine-tuned (KerasHub) | 🎓 | two-segment input, sigmoid head on `[CLS]`; 2 learning rates |
| M6 | **Hybrid verifier** (advanced model) | ➕ | Logistic Regression on all signals A + B + C + D, with an ablation study |
| M7 | Statement-mode verifier | ➕ | NLI + "new entity / new number" rules; used by the demo |

**Why Logistic Regression for the hybrid?** It is small, it trains in seconds on CPU, and its **coefficients are readable** (`figures/hybrid_coefficients.png` shows which signal pushes toward "hallucinated").

### 4.7 Evaluation
- 🎓 Accuracy, **Precision, Recall, F1** (positive class = hallucinated), Macro-F1, confusion matrices.
- ➕ **AUROC:** quality of the score whatever the threshold (0.5 = random, 1 = perfect).
- ➕ **Bootstrap 95% intervals:** the test questions are resampled 1,000 times and F1 is recomputed. If the interval of the difference between two models does not contain 0, the difference is reliable.
- **Recall matters most:** a missed hallucination reaches the user; a false alarm only costs a human check.

### 4.8 Advanced component 1: confidence analysis ➕
- **Brier score** ↓ and **ECE** ↓ measure whether the probabilities can be trusted.
- **Reliability diagram:** a calibrated model follows the diagonal.
- **Risk–coverage curve:** the model decides alone for its most confident cases and sends the rest to a human; the curve shows how much the error drops.

### 4.9 Advanced component 2: robustness test ➕
HaluEval hallucinations are easier than real ones: they are often longer than right answers and use words that are not in the document. A model can score high without verifying anything. So we build **three kinds of harder hallucinations from the test questions**, where the wrong answer looks like a right answer:

| Kind | How it is built | What it defeats |
|---|---|---|
| swap | the right answer of another question of the same type | the answer-only shortcut |
| in-document distractor | another entity of the same type from the *same document* | lexical overlap |
| yes/no flip | "yes" ↔ "no" | lexical overlap and similarity |

The models and thresholds are not changed. We report AUROC and the recall at the validation threshold for every model (`results/robustness.csv`, `figures/robustness.png`).

### 4.10 Error analysis
- Accuracy per question type.
- Real examples of successes, missed hallucinations (FN) and false alarms (FP), with their evidence and scores.
- Automatic tagging of the mistakes into patterns.

### 4.11 Demo
`verify_answer(document, answer, question)` splits the answer into statements, retrieves the evidence for each one and prints a verdict (SUPPORTED / NOT SUPPORTED / CONTRADICTED) with the evidence sentence and the scores. The demo examples are hand-written and are not used in any metric. Set `ASK_USER = True` to type an example live.
