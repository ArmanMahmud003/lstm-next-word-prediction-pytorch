# LSTM Next-Word Prediction (PyTorch, From Scratch)

A from-scratch implementation of an LSTM-based language model for next-word prediction, built in PyTorch without using pre-trained embeddings or high-level text-generation libraries. The full pipeline — tokenization, vocabulary building, sequence generation, padding, model architecture, training, and autoregressive text generation — is implemented manually to understand each stage of an NLP pipeline at the code level.

## Why This Project

Most tutorials wrap LSTM-based text generation behind a single `model.fit()` call. This project intentionally avoids that. Every component — vocab indexing, variable-length sequence padding, the custom `Dataset`/`DataLoader`, and the next-token prediction loop — is built manually to internalize how sequence models actually consume and predict over text.

## Pipeline Overview

1. **Preprocessing** — lowercasing, regex cleaning (strip non-alphabetic characters), sentence tokenization (NLTK `punkt`)
2. **Tokenization** — word-level tokenization per sentence
3. **Vocabulary Construction** — frequency-based vocab with an `<unk>` token for out-of-vocabulary words
4. **Training Sequence Generation** — each sentence expanded into all prefix subsequences (e.g. `[1,2,3,4]` → `[1,2]`, `[1,2,3]`, `[1,2,3,4]`) to train the model on next-token prediction at every position
5. **Padding** — left-zero-padding to the max sequence length so sequences can be batched as tensors
6. **Train/Test Split** — 80/20 split via `scikit-learn`
7. **Custom Dataset & DataLoader** — PyTorch `Dataset` subclass feeding batched `(X, y)` pairs
8. **Model** — `Embedding → LSTM → Linear` predicting the next token from the final hidden state
9. **Training Loop** — Adam optimizer, cross-entropy loss, 50 epochs
10. **Inference** — autoregressive generation, feeding each predicted word back in as input for the next step

## Model Architecture

```
Embedding(vocab_size, 100)
    → LSTM(input_size=100, hidden_size=150, batch_first=True)
    → Linear(150, vocab_size)
```

The model uses only the final hidden state of the LSTM (`final_hidden_state`) to predict the next token — a many-to-one sequence formulation, not a full sequence-to-sequence setup.

## Results

Trained for 50 epochs on a small custom corpus (~280-word vocabulary, ~500 training sequences).

| Metric | Score |
|---|---|
| Training Accuracy | 96.98% |
| Test Accuracy | 94.00% |
| Final Training Loss | ~1.0 (from initial ~1.9) |

**Context on these numbers:** this is a small, single-document corpus. High accuracy here reflects the model fitting tightly to a narrow vocabulary and sentence structure, not generalization to open-domain language. This is expected and typical at this data scale — it's a controlled environment for understanding the mechanics of LSTM-based sequence modeling, not a production language model.

## Example Output

```
Input:  "The station was small"
Output: "The station was small but"

Input:  "Years later, "
Output: "Years later, the station was nearly empty except for a few passengers waiting quietly on wooden..."
```

## Tech Stack

- Python, PyTorch
- NLTK (tokenization)
- scikit-learn (train/test split)
- NumPy

## Project Structure

```
.
├── LSTM_Project.ipynb     # Full implementation: preprocessing → training → inference
└── README.md
```

## Running It

```bash
pip install torch nltk scikit-learn numpy
jupyter notebook LSTM_Project.ipynb
```

Run all cells top to bottom. NLTK will download the `punkt` tokenizer models on first run.

## Key Learnings

- How raw text becomes trainable tensor sequences: tokenize → index → pad → batch
- Why prefix-expansion (every subsequence of a sentence becomes a training example) is used for next-word prediction tasks
- How an LSTM's final hidden state can be used directly as a feature for classification over the vocabulary
- The relationship between corpus size/vocabulary size and apparent accuracy — and why small-corpus accuracy isn't directly comparable to large-corpus language model benchmarks

## Possible Extensions

- Train on a larger, multi-document corpus to test generalization beyond the source text
- Replace final-hidden-state prediction with full sequence output + teacher forcing
- Add temperature/top-k sampling instead of greedy argmax decoding for more varied generation
- Swap the trained embedding layer for pre-trained vectors (GloVe/Word2Vec)

---

**Author:** Arman
*Built as part of independent deep learning practice — implementing core NLP/sequence modeling concepts from scratch in PyTorch.*
