# BERT From Scratch (PyTorch)

> An educational implementation of **BERT pretraining from scratch** in **PyTorch**, inspired by the paper **"BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"** by Devlin et al.

The goal of this project is to understand the architecture and pretraining procedure of BERT by implementing its core components from scratch while experimenting with architectural modifications.

---

# Overview

This implementation follows the original BERT pretraining objectives:

- Masked Language Modeling (MLM)
- Next Sentence Prediction (NSP)

The model is trained on the **WikiText** dataset available through the Hugging Face `datasets` library.

---

# Architecture

```
                Input Tokens
                      │
                      ▼
             Token Embedding
                      │
                      ▼
          CNN Feature Extractor
                      │
      ┌───────────────┴───────────────┐
      │                               │
      ▼                               ▼
Position Embedding          Segment Embedding
      │                               │
      └───────────────┬───────────────┘
                      ▼
            Transformer Encoder
              (Multi-Head Attention
             + Feed Forward Network)
                      │
          ┌───────────┴────────────┐
          ▼                        ▼
     MLM Prediction            NSP Prediction
```

---

# Deviations from the Original BERT

This project is **inspired by the original BERT paper** but is **not intended to be an exact reproduction**.

The following architectural modification was introduced for experimentation.

## CNN-based Feature Extraction

Unlike the original BERT architecture, this implementation introduces a stack of **1D Convolutional layers** immediately after the token embeddings.

The motivation behind this modification is to:

- capture local contextual information before self-attention,
- investigate whether convolutional feature extraction can complement Transformer encoders,
- explore the effect of combining CNNs with Transformer-based language models.

This CNN module is an **experimental addition** and is **not part of the original BERT architecture**.

---

# Model Components

- Token Embeddings
- Positional Embeddings
- Segment Embeddings
- CNN Feature Extractor
- Multi-Head Self-Attention
- Feed Forward Network (GELU)
- Layer Normalization
- Masked Language Modeling Head
- Next Sentence Prediction Head

---

# Dataset

Dataset used:

- **WikiText** (Hugging Face)

For faster experimentation and debugging, the model was trained on a **small subset** of WikiText instead of the complete corpus.

Therefore, the reported losses **should not be directly compared** with the original BERT model, which was trained on **BookCorpus + English Wikipedia (3.3B words)**.

---

# Training

### Pretraining Objectives

```
Total Loss = MLM Loss + NSP Loss
```

Optimizer:

- AdamW

The best model is automatically saved whenever the validation loss improves.

---

# Training Results

| Epoch | Train Loss | Validation Loss |
|------:|-----------:|----------------:|
| 0 | 7.746 | 7.269 |
| 1 | 7.029 | 6.995 |
| 2 | 6.734 | 6.823 |
| 3 | 6.494 | 6.726 |
| 4 | 6.289 | 6.640 |
| 5 | 6.104 | 6.579 |
| 6 | 5.936 | 6.549 |
| 7 | 5.775 | 6.527 |
| 8 | 5.620 | 6.525 |
| 9 | **5.468** | **6.523** |

---

# Training Curve

Below is the loss curve obtained during pretraining.

> *(Add your training loss plot here.)*

```markdown
![Training Loss](images/loss_curve.png)
```

---

# Future Work

- Fine-tune the pretrained encoder for sentiment analysis.
- Evaluate on downstream NLP tasks.
- Add learning-rate warmup and scheduler.
- Train on the complete WikiText corpus.
- Compare CNN-enhanced BERT with the original Transformer encoder.
- Support mixed precision (AMP) training.
- Add attention visualization.

---

# Repository Structure

```
.
├── model.py
├── train.py
├── dataset.py
├── requirements.txt
├── README.md
├── LICENSE
├── checkpoints/
└── images/
    └── loss_curve.png
```

---

# Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/bert-from-scratch.git
```

Move into the project directory:

```bash
cd bert-from-scratch
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

# Limitations

- Trained on a small subset of WikiText.
- CNN feature extractor is an experimental modification.
- Results are intended for educational purposes and should not be directly compared with the original BERT model trained at large scale.

---

# References

Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019).

**BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.**

https://arxiv.org/abs/1810.04805

---

## License

This project is released under the **MIT License**.