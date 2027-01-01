# LLM Hallucination Detection

Given a document, a question and an LLM's answer, this project predicts whether the document supports the answer, and shows the evidence sentence behind the decision.

The best model reaches **98.5% F1** on 600 held-out HaluEval answers. A stress test shows why that number needs care: when a wrong answer is copied from the same document, the same model drops below chance.

![How the detector works](figures/pipeline.png)

## How it works

1. Split the document into sentences, and turn the question and answer into one claim.
2. Use Sentence-BERT to retrieve the two sentences closest to the claim.
3. Compute four groups of signals: word overlap (TF-IDF), named entities (spaCy), semantic similarity (Sentence-BERT) and entailment or contradiction (a DeBERTa-v3 NLI model).
4. Combine them with Logistic Regression into a probability that the answer is hallucinated.

[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) explains every step and feature.

## Results

Test set: 300 questions, 600 answers, half of them hallucinated. Thresholds and settings were chosen on a separate validation set. Data is split by document, so no document appears in two sets.

| Model | F1 | AUROC | AUROC on same-document wrong answers |
|---|---|---|---|
| **Hybrid verifier (all signals)** | **0.985** | **0.994** | 0.41 |
| Baseline (word overlap + entities) | 0.977 | 0.991 | 0.46 |
| BERT-tiny, fine-tuned | 0.932 | 0.967 | 0.49 |
| Answer-only control (never sees the document) | 0.913 | 0.947 | 0.55 |
| BiLSTM, tuned | 0.903 | 0.941 | 0.51 |
| Statement-level verifier (used in the demo) | 0.712 | 0.754 | 0.59 |
| Sentence-BERT similarity only | 0.667 | 0.557 | 0.56 |
| NLI only | 0.655 | 0.598 | **0.63** |

An AUROC of 0.5 is random guessing.

## What we learned

- **The hybrid is not reliably better than the baseline.** The F1 gain is 0.008, with a 95% bootstrap interval of -0.002 to +0.020.
- **The dataset has a shortcut.** Correct answers average 2 words and 94% appear word for word in the document. Hallucinated answers average 11 words and almost never do. A model that never sees the document still reaches 0.913 F1.
- **Harder hallucinations break most models.** We replaced answers with another entity from the same document. NLI alone did best, at 0.63.

![Robustness test](figures/robustness.png)

## Run it

**Google Colab (recommended):** open `Hallucination_Detection.ipynb`, keep the CPU runtime and choose **Run all**. The notebook installs what it needs and downloads the dataset. Our full run took about 1 h 40 min.

On a T4 GPU, the BERT step crashed the kernel. To use a GPU, set `"run_bert": False` in the `CONFIG` cell.

**Locally:**

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
jupyter notebook Hallucination_Detection.ipynb
```

The notebook is saved without outputs. The tables and figures from our final run are in `results/` and `figures/`. Library versions are not pinned, so a new run may give slightly different numbers.

## Limits

- The hallucinations in HaluEval were written on purpose by ChatGPT, so real ones may look different.
- The stress test is built with rules, and its yes/no part has only 13 examples.
- "Supported" means supported by the given document, not true in the real world.
- The data is in English only, and the models are small enough to run on a CPU.

## Data

[HaluEval](https://github.com/RUCAIBox/HaluEval), QA subset (Li et al., 2023), MIT License. We used 2,000 of its 10,000 questions. The data is downloaded by the notebook and is not stored here.

## Credits

A project by a team of four for the Practical NLP course at USJ-ESIB, Beirut. Parts of the code were written with help from an AI assistant (Claude). The team reviewed and ran the code.
