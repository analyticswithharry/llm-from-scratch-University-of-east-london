<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=220&section=header&text=TinyGPT&fontSize=70&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Mathematical%20and%20Computational%20Study%20of%20Large%20Language%20Models&descSize=18&descAlignY=58" alt="TinyGPT banner"/>

### A Transformer language model built from scratch: math, NumPy and PyTorch, then fine-tuned, agentic and retrieval-augmented

<p>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face"/>
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas"/>
  <img src="https://img.shields.io/badge/Matplotlib-11557c?style=for-the-badge" alt="Matplotlib"/>
</p>

<p>
  <img src="https://img.shields.io/badge/Architecture-Decoder--only%20Transformer-8A2BE2?style=flat-square" alt="Architecture"/>
  <img src="https://img.shields.io/badge/Chapters-1%20to%207-success?style=flat-square" alt="Chapters"/>
  <img src="https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square" alt="Status"/>
  <img src="https://img.shields.io/badge/GPU-Not%20required-blue?style=flat-square" alt="GPU"/>
  <img src="https://img.shields.io/badge/Apple%20Silicon-MPS%20supported-lightgrey?style=flat-square" alt="MPS"/>
  <img src="https://img.shields.io/badge/License-Educational-orange?style=flat-square" alt="License"/>
</p>

**Hemant Thapa** | University of East London

[u4084551@uel.ac.uk](mailto:u4084551@uel.ac.uk)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Project Objectives](#project-objectives)
- [Architecture](#architecture)
- [Key Equations](#key-equations)
- [Repository Structure](#repository-structure)
- [Notebook Roadmap](#notebook-roadmap)
- [Model Configuration](#model-configuration)
- [Chapter 4: Training on Qwen-Generated Stories](#chapter-4-training-on-qwen-generated-stories)
- [Chapter 5: Fine-Tuning, Evaluating and Benchmarking Qwen3-0.6B](#chapter-5-fine-tuning-evaluating-and-benchmarking-qwen3-06b)
- [Chapter 6: Story Agent](#chapter-6-story-agent)
- [Chapter 7: Retrieval-Augmented Generation (RAG)](#chapter-7-retrieval-augmented-generation-rag)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Results](#results)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [References](#references)
- [Author](#author)

---

## Overview

Large Language Models are often treated as black boxes. This project opens the box. It studies the **Transformer** architecture behind GPT-style models from both a **mathematical** and a **computational** point of view. Every component is derived, explained with tensor shapes, and then implemented step by step.

The first four chapters build a small **decoder-only language model** from scratch, train it, evaluate it with validation loss and perplexity, and use it to generate text with several decoding strategies. The last three chapters move from the model itself to the systems built around it:

| Chapters | Focus |
|---|---|
| 1 to 4 | Build, train and evaluate TinyGPT from scratch |
| 5 | Fine-tune a pretrained model (Qwen3-0.6B) with LoRA, then evaluate and benchmark it |
| 6 | Wrap models and tools into a small decision-making agent |
| 7 | Ground answers in documents and live websites with retrieval-augmented generation |

> **Core idea:** understand each operation well enough to rebuild it, not just call a library.

https://huggingface.co/Qwen

---

## Project Objectives

| Area | Objective |
|---|---|
| Mathematics | Understand the foundations behind neural networks and language models |
| Representation | Learn how text becomes numbers through tokenization and embeddings |
| Attention | Derive self-attention, including Query, Key and Value matrices |
| Architecture | Build the full Transformer block from scratch |
| Training | Understand cross-entropy, backpropagation, gradient descent and AdamW |
| Generation | Train a small GPT-style model and generate text |
| Evaluation | Measure validation loss, perplexity and hyperparameter effects |
| Scaling | Train a larger model on a larger dataset with a held-out test set and compare it with a pretrained model |
| Fine-tuning | Adapt a pretrained model with LoRA and measure what changes against the base model |
| Benchmarking | Compare decoding strategies and reasoning strategies with confidence intervals and significance tests |
| Agents | Let a small model choose between tools (search, write, score, chat) and measure how well it chooses |
| Retrieval | Build a hybrid retrieval and reranking pipeline and apply it to stories and live web pages |

---

## Architecture

### Chapters 1 to 4: TinyGPT

```mermaid
flowchart TD
    A[Raw Text] --> B[Tokenization<br/>text to token IDs]
    B --> C[Token Embedding + Positional Embedding]
    C --> D

    subgraph D [Transformer Block x L]
        direction TB
        E[LayerNorm] --> F[Masked Multi-Head Self-Attention]
        F --> G((+ Residual))
        G --> H[LayerNorm]
        H --> I[Feed-Forward Network, GELU]
        I --> J((+ Residual))
    end

    D --> K[Final LayerNorm]
    K --> L[Linear Output Layer<br/>logits]
    L --> M[Softmax<br/>next-token probabilities]
    M --> N[Decoding<br/>greedy, temperature, top-k, top-p]
    N -.->|append token and repeat| B

    style A fill:#1f6feb,stroke:#0d419d,color:#fff
    style B fill:#8957e5,stroke:#553098,color:#fff
    style C fill:#bf4b8a,stroke:#7d2457,color:#fff
    style F fill:#238636,stroke:#196c2e,color:#fff
    style I fill:#d29922,stroke:#9e6a03,color:#fff
    style L fill:#da3633,stroke:#a40e26,color:#fff
    style M fill:#1f6feb,stroke:#0d419d,color:#fff
    style N fill:#8957e5,stroke:#553098,color:#fff
```

| Component | Class | Purpose |
|---|---|---|
| Multi-head causal self-attention | `MultiHeadAttention` | Tokens gather information from earlier tokens |
| Feed-forward network (GELU) | `FeedForward` | Per-token nonlinear transformation |
| Pre-LayerNorm block | `TransformerBlock` | Attention + FFN with residual connections |
| Full language model | `TinyGPT` | Embeddings, blocks, output layer, `generate()` |
| Training loop | `TransformerTrainer` | Cross-entropy, AdamW, gradient clipping |
| Validation trainer | `ValidationTrainer` | Validation loss, perplexity, best checkpoint |

Built with `nn.Linear` layers only. No prebuilt `nn.TransformerEncoder` is used.

### Chapters 5 to 7: systems built on top

```mermaid
flowchart LR
    S[Qwen stories<br/>Chapter 4 data] --> FT[Chapter 5<br/>LoRA fine-tuning<br/>and benchmarking]
    S --> AG[Chapter 6<br/>Story agent<br/>search, write, score, chat]
    S --> RG[Chapter 7<br/>RAG chatbot<br/>stories and websites]
    Q[Qwen3-0.6B<br/>local model] --> FT
    Q --> AG
    Q --> RG
    T[TinyGPT<br/>Chapters 1 to 4] --> AG

    classDef data fill:#e1f5ee,stroke:#1d9e75,stroke-width:2px,color:#04342c
    classDef chap fill:#eeedfe,stroke:#7f77dd,stroke-width:2px,color:#26215c
    class S,Q,T data
    class FT,AG,RG chap
```

---

## Key Equations

**Scaled dot-product attention with causal mask**

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d_k}} + M\right) V
$$

where $M_{ij} = -\infty$ for $j > i$ and $0$ otherwise, so a token cannot see later tokens.

**Multi-head attention**

$$
\mathrm{MHA}(X) = \mathrm{Concat}(\mathrm{head}_1, \ldots, \mathrm{head}_h)\, W_O
$$

$$
\mathrm{head}_r = \mathrm{Attention}\!\left(X W_Q^{r},\; X W_K^{r},\; X W_V^{r}\right)
$$

**Pre-LayerNorm Transformer block**

$$
H = X + \mathrm{MHA}\big(\mathrm{LN}_1(X)\big)
$$

$$
X_{\text{out}} = H + \mathrm{FFN}\big(\mathrm{LN}_2(H)\big)
$$

$$
\mathrm{FFN}(x) = \mathrm{GELU}(x W_1 + b_1)\, W_2 + b_2
$$

**Training objective**

$$
\mathcal{L} = -\frac{1}{N} \sum_{t=1}^{N} \log p\left(x_t \mid x_1, \ldots, x_{t-1}\right)
$$

$$
\mathrm{PPL} = \exp(\mathcal{L})
$$

**Low-rank adaptation (Chapter 5)**

$$
W' = W + \frac{\alpha}{r}\, B A, \qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll \min(d, k)
$$

**TF-IDF and cosine similarity (Chapters 6 and 7)**

$$
\mathrm{idf}(w) = \log \frac{N}{\mathrm{df}(w)}, \qquad v_w = \mathrm{tf}(w)\cdot \mathrm{idf}(w), \qquad \hat{v} = \frac{v}{\lVert v \rVert}
$$

$$
\mathrm{score}(q, d) = \hat{v}_q \cdot \hat{v}_d
$$

**Hybrid retrieval and reranking (Chapter 7)**

$$
s_{\text{hybrid}}(q, c) = \hat{e}_q \cdot \hat{e}_c + \frac{\lvert T_q \cap T_c \rvert}{\lvert T_q \rvert}
$$

$$
\mathrm{relevance}(q, p) = \frac{e^{z_{\text{yes}}}}{e^{z_{\text{yes}}} + e^{z_{\text{no}}}}
$$

Here $\hat{e}$ is a centred, unit-length embedding, $T$ is the set of keywords (stop words removed), and $z_{\text{yes}}, z_{\text{no}}$ are the model's logits for the tokens "yes" and "no". The top candidates by $s_{\text{hybrid}}$ are reranked by relevance, and passages below the threshold (0.5) are dropped.

Full derivations, tensor shapes and worked examples are in the notebooks.

---

## Repository Structure

**Files in the GitHub repository**

```
.
├── LICENSE
├── README.md
├── requirements.txt                                        (add this file)
├── ch1_vectors_&_matrices.ipynb
├── ch2_calculas_and_backward_propogation.ipynb
├── ch3_model_training_evaluation_and_exp.ipynb
├── ch4_tinygpt_training.ipynb
├── ch5_fine_tune_evaluting_and_benchmarking_qwen3.ipynb
├── ch6_story_agent.ipynb
└── ch7_rag.ipynb
```

| Notebook | Chapter | Description |
|---|---|---|
| `ch1_vectors_&_matrices.ipynb` | 1 | Vectors, matrices and the linear algebra behind attention |
| `ch2_calculas_and_backward_propogation.ipynb` | 2 | Calculus, gradients and backpropagation |
| `ch3_model_training_evaluation_and_exp.ipynb` | 3 | Training, validation, perplexity, decoding and hyperparameter experiments |
| `ch4_tinygpt_training.ipynb` | 4 | Larger TinyGPT trained on Qwen-generated stories, comparison, attention plots |
| `ch5_fine_tune_evaluting_and_benchmarking_qwen3.ipynb` | 5 | LoRA fine-tuning, language-model and classification evaluation, decoding and reasoning benchmarks, voice assistant |
| `ch6_story_agent.ipynb` | 6 | Story agent with search, write, score and chat tools |
| `ch7_rag.ipynb` | 7 | Story RAG chatbot and website RAG chatbot |

**Folders and data you need to add**

The notebooks read from folders that are not stored in the repository (the model is about 1.5 GB, and the data and weights are produced by earlier chapters). Create them next to the notebooks:

```
.
├── models/
│   └── Qwen3-0.6B/                    (downloaded once, see Installation)
├── data/
│   ├── qwen_stories.json              (story collection used by Chapters 5 to 7)
│   └── vector_store_qwen.pt           (created automatically by Chapter 7)
├── outputs/                           (created automatically by Chapter 5)
│   ├── adapter/
│   ├── merged_model/
│   ├── best_trainable.pt
│   ├── lm_scores.csv, place_scores.csv, coherence_scores.csv
│   ├── decoding.csv, reasoning_summary.csv
│   ├── report.md
│   └── *.png
└── tinygpt_qwen_best.pt               (TinyGPT weights saved by Chapter 4, used by Chapter 6)
```

| Folder or file | Needed by | How to get it |
|---|---|---|
| `models/Qwen3-0.6B/` | Chapters 4 to 7 | Download with `snapshot_download` (see Installation). Do not commit it |
| `data/qwen_stories.json` | Chapters 5 to 7 | Generated by the story-generation step in Chapter 4; save or copy it to this path |
| `tinygpt_qwen_best.pt` | Chapter 6 | Saved by the Chapter 4 training run in the project root |
| `data/vector_store_qwen.pt` | Chapter 7 | Built automatically on the first run, then reused |
| `outputs/` | Chapter 5 | Created automatically by `ModelHandler`; holds the adapter, checkpoints, tables and figures |

Chapter 4 may also save `ch4_tinygpt_best.pt`, `ch4_scores.csv`, `ch4_comparison.csv` and `ch4_results.png`, and Chapter 3 saves `tinygpt_best.pt`, `experiment_results.csv` and `decoding_comparison.csv`. These are small and can be committed if you want others to skip retraining. Keep `models/` out of Git by adding it to `.gitignore`:

```
models/
outputs/merged_model/
```

---

## Notebook Roadmap

| Chapter | Topic | Contents |
|---|---|---|
| **1** | Transformer Architecture | Input representation, Q/K/V, scaled attention, causal mask, multi-head attention, residuals, LayerNorm, FFN, next-token prediction |
| **2** | Mathematical Foundations | Linear algebra, NumPy attention demo on a 10-word poem, tiny NumPy Transformer |
| **3** | Training and Evaluation | Data preparation, training objective, validation and perplexity, decoding strategies, experiments, limitations |
| **4** | Scaling Up | Larger TinyGPT trained on Qwen-generated stories, train/validation/test split, comparison with a pretrained model, attention heatmaps |
| **5** | Fine-Tuning and Benchmarking | LoRA fine-tuning of Qwen3-0.6B, language-model metrics, place and coherence classification, decoding and reasoning benchmarks, chat and voice assistant, model export |
| **6** | Story Agent | Tool routing with Qwen, TF-IDF story search, TinyGPT writer and scorer, agent memory, tool-selection accuracy |
| **7** | RAG | Sentence chunking, hybrid retrieval, model-based reranking, query rewriting, Gradio chat, live website question answering |

**Chapter 3 sections**

| Section | Topic |
|---|---|
| 3.1 | Data preparation (train/validation split, input/target alignment) |
| 3.2 | Training objective (cross-entropy, AdamW, gradient clipping) |
| 3.3 | Training run |
| 3.4 | Validation loss, perplexity and overfitting check |
| 3.5 | Decoding strategies (greedy, temperature, top-k, top-p) |
| 3.6 | Hyperparameter experiments |
| 3.7 | Limitations and improvements |

**Chapter 4 sections**

| Section | Topic |
|---|---|
| 4.1 | Data: Qwen-generated stories and train/validation/test split |
| 4.2 | Model: TinyGPT (reusing Chapters 1 and 2) |
| 4.3 | Training (reusing Chapter 3) |
| 4.4 | Results: loss, accuracy and perplexity |
| 4.5 | Comparison with Qwen3-0.6B |
| 4.6 | Attention analysis |
| 4.7 | Limitations |

**Chapter 5 sections**

| Section | Topic |
|---|---|
| 5.1 | Configuration, model loading and LoRA adapter |
| 5.2 | Instruction data built from the story collection |
| 5.3 | Training with warmup, cosine schedule, clipping and early stopping |
| 5.4 | Language-model evaluation (loss, perplexity, top-1 and top-5 accuracy) |
| 5.5 | Place classification and real-versus-mismatched continuation detection |
| 5.6 | Decoding strategy benchmark |
| 5.7 | Reasoning strategy benchmark |
| 5.8 | Chat, voice assistant and model export |

**Chapter 6 sections**

| Section | Topic |
|---|---|
| 6.1 | Components: brain, knowledge, writer, memory |
| 6.2 | Routing: Qwen decides the tool, keyword rules act as a fallback |
| 6.3 | Agent loop: decide, act, answer |
| 6.4 | Tool-selection evaluation |
| 6.5 | Interactive loop |

**Chapter 7 sections**

| Section | Topic |
|---|---|
| 7.1 | Story RAG chatbot: chunking, embeddings, vector store |
| 7.2 | Hybrid retrieval, reranking and query rewriting |
| 7.3 | Website RAG chatbot with Playwright and BeautifulSoup |
| 7.4 | Browser tests (cookie banners, rendered HTML) |
| 7.5 | Worked examples: BBC and Yahoo Finance |

---

## Model Configuration

Chapter 3 model:

| Setting | Value |
|---|---|
| Embedding dimension `d_model` | 64 |
| Attention heads | 4 (`d_k` = 16) |
| Transformer layers | 2 |
| Feed-forward size | 128 |
| Block size (context) | 16 |
| Dropout | 0.1 |
| Optimizer | AdamW (lr = 0.001, weight decay = 0.01) |
| Gradient clipping | max norm 1.0 |
| Total parameters | **74,291** |

---

## Chapter 4: Training on Qwen-Generated Stories

Chapter 3 showed that a small model overfits a very small text. Chapter 4
reuses the same classes (`MultiHeadAttention`, `FeedForward`, `TransformerBlock`,
`TinyGPT`, `ValidationTrainer`) on a larger dataset.

**Data.** About 1,000 short stories were generated locally by Qwen3-0.6B from
templated prompts (name, object, place) and split 90% train, 5% validation and
5% test. Qwen is a model and not a dataset, so no existing corpus was used.

| Setting | Chapter 3 | Chapter 4 |
|---|---|---|
| Embedding dimension | 64 | 128 |
| Attention heads | 4 | 4 |
| Layers | 2 | 4 |
| Feed-forward size | 128 | 512 |
| Block size | 16 | 64 |
| Dropout | 0.1 | 0.1 |
| Batch size / stride | 32 / 4 | 64 / 32 |
| Epochs | 100 | 15 |
| Parameters | 74,291 | _add value_ |
| Vocabulary | _add value_ | _add value_ |

Random-guess perplexity equals the vocabulary size. Best epoch: _add_.

**Comparison with Qwen3-0.6B.** Both models continue the same prompts, saved in
`ch4_comparison.csv`. This is qualitative. Qwen receives an instruction, TinyGPT
continues raw text, and the two use different tokenizers, so their perplexities
cannot be compared.

**Attention analysis.** Heatmaps of the four heads in the first block show which
earlier tokens each position attends to, linking back to the Chapter 1 equations.

**Limitations specific to this chapter**

- The data comes from another model, so test perplexity reflects Qwen-style text, not human writing
- Prompts are templated, so near-duplicate stories may appear across train and test
- The vocabulary is built from training text only, so unseen words become `<unk>`
- Qwen also serves as the comparison model, so the comparison is not independent

To reproduce Chapter 4 without retraining, load the saved weights:

```python
model.load_state_dict(torch.load("ch4_tinygpt_best.pt", map_location="cpu"))
```

The split must use the same `set_seed()` and the same stories file, or the
vocabulary will differ and loading will fail with a size mismatch.

---

## Chapter 5: Fine-Tuning, Evaluating and Benchmarking Qwen3-0.6B

Chapter 4 trained a small model from scratch. Chapter 5 asks a different question: does fine-tuning a pretrained model on the same stories change how well it follows instructions, recognises narrative information and reasons?

```mermaid
flowchart TD
    A["Qwen stories"] --> B["Instruction examples<br/>continue, classify place"]
    B --> C["Qwen3-0.6B base model"]
    C --> D["LoRA adapter<br/>rank 8, q_proj and v_proj"]
    D --> E["Training<br/>warmup, cosine schedule, clipping,<br/>early stopping, best checkpoint"]
    E --> F["Evaluation"]
    F --> F1["Language-model metrics"]
    F --> F2["Place classification"]
    F --> F3["Coherence detection"]
    F --> F4["Decoding benchmark"]
    F --> F5["Reasoning benchmark"]
    F1 --> G["Chat and voice assistant"]
    F2 --> G
    F3 --> G
    F4 --> G
    F5 --> G
    G --> H["Merge adapter and export"]
```

**Design.** The notebook is organised as small classes, each with one job:

| Class | Purpose |
|---|---|
| `Config` | Every setting in one dataclass (paths, LoRA, optimisation, evaluation) |
| `ModelHandler` | Loads the model, attaches a LoRA, DoRA or full-training setup, saves and restores checkpoints, merges and exports |
| `StoryData` | Splits stories 90/5/5, builds instruction examples, masks the prompt so only the answer is learned |
| `LMScorer` | Loss, perplexity, top-1 and top-5 accuracy, positional loss, per-task scores |
| `Trainer` | AdamW, linear warmup, cosine decay, gradient accumulation and clipping, early stopping, best-epoch restore |
| `PlaceClassifier` | Seven-class place classification by scoring each candidate answer |
| `CoherenceClassifier` | Real versus mismatched continuation, with a validation-chosen threshold |
| `DecodingBenchmark` | Compares decoding presets on diversity, repetition and ROUGE-L |
| `ReasoningBenchmark` | Synthetic arithmetic problems solved with eight prompting strategies |
| `TextGenerator` | Generation presets, streaming and an interactive chat |
| `Plotter`, `ReportWriter` | Figures and a Markdown report |
| `GoogleSpeech`, `QwenAssistant` | Text-to-speech and a base versus fine-tuned assistant |

**Run configuration.** LoRA with rank 8 and alpha 16 on `q_proj` and `v_proj`, trained on 480 instruction examples (batch size 4, maximum length 192) with early stopping (patience 1). Only **1,146,880 of 597,196,800 parameters (0.19%)** are trainable. The split is 906 training, 50 validation and 51 test stories.

### Results

**Language modelling.** Validation loss fell from the base model's starting point to the best epoch, which was restored automatically. Training took about 16 minutes on an Apple M3.

| Model | Validation loss | Validation perplexity | Next-token accuracy |
|---|---|---|---|
| Base Qwen3-0.6B | 1.4638 | 4.32 | not recorded |
| LoRA, best epoch (5) | 1.0320 | 2.81 | 66.9% |

**Place classification** (7 classes, 44 test stories). Each candidate place is scored by the model and the most likely one is chosen.

| Model | Accuracy | Macro-F1 | AUC (macro) |
|---|---|---|---|
| Base | 0.773 | 0.752 | 0.993 |
| Fine-tuned | 1.000 | 1.000 | 1.000 |

**Real versus mismatched continuation.** Can the model tell a story's true continuation from one taken from another story? `pmi` subtracts the no-context score, so it measures how much the story start helps.

| Model | Score | Test AUC | 95% CI | Accuracy |
|---|---|---|---|---|
| Base | cond | 0.899 | 0.857 to 0.950 | 0.810 |
| Base | pmi | 0.956 | 0.913 to 0.991 | 0.908 |
| Fine-tuned | cond | 0.970 | 0.942 to 0.987 | 0.908 |
| Fine-tuned | pmi | 0.990 | 0.976 to 0.999 | 0.948 |

**Decoding strategies** (fine-tuned model, 6 test stories). Greedy, Qwen default sampling and nucleus sampling give very similar overlap with the real continuation; sampling is more diverse and top-p repeats trigrams most.

| Preset | Distinct-2 | Trigram repetition | ROUGE-L | Seconds per story |
|---|---|---|---|---|
| greedy | 0.863 | 0.049 | 0.299 | 0.89 |
| qwen | 0.887 | 0.038 | 0.299 | 0.70 |
| top_p0.9 | 0.853 | 0.096 | 0.293 | 0.67 |

**Reasoning** (12 synthetic arithmetic problems). Chain-of-thought and program-aided prompting solve far more than direct answering. After story fine-tuning, direct answering is slightly better than the base model, but still weak.

| Model | Method | Accuracy | 95% Wilson CI | Avg tokens |
|---|---|---|---|---|
| Base | direct | 0.0% | 0.0 to 24.3% | 16 |
| Base | zero-shot CoT | 66.7% | 39.1 to 86.2% | 134 |
| Base | program-aided | 66.7% | 39.1 to 86.2% | 20 |
| Fine-tuned | direct | 16.7% | 4.7 to 44.8% | 16 |

The notebook implements eight reasoning methods (direct, zero-shot CoT, few-shot CoT, self-consistency, program-aided, plan-and-solve, self-refine and thinking mode). The run above used three of them to keep the runtime short.

**Assistant and export.** `QwenAssistant` generates from the base or fine-tuned model, reads the reply aloud with Google text-to-speech, and keeps a history. `merge_and_export()` merges the LoRA adapter into the base weights and saves a standalone model to `outputs/merged_model`.

**Limitations specific to this chapter**

- The stories were written by Qwen3-0.6B, so scores describe Qwen-style text
- Place labels come from keyword matching, and the test sets are small (44 and 51 items), so perfect scores and wide intervals should be read with care
- The reasoning set has only 12 problems, so the confidence intervals overlap heavily and no strong claim is possible
- The run used a very large epoch limit with early stopping, so the warmup and cosine schedule were stretched over a schedule that never finished; the learning rate stayed small, and a shorter planned schedule would test the method more fairly
- One random seed and one adapter setting were used

To resume without retraining:

```python
handler.load_checkpoint()          # loads outputs/best_trainable.pt
```

---

## Chapter 6: Story Agent

An agent is a model that decides which action to take, takes it, and returns the result. Chapter 6 builds a small one that runs fully on a laptop.

```mermaid
flowchart LR
    Brain["Brain<br/>Local Qwen3-0.6B"]
    Knowledge["Knowledge<br/>qwen_stories.json"]
    Memory["Memory<br/>Recent chat history"]

    Agent(["Story agent<br/>Runs on your M3"])

    Tools["Tools<br/>Search, write, score"]
    Loop["Agent loop<br/>Decide, act, answer"]
    Eval["Evaluation<br/>Right tool chosen?"]

    Brain --- Agent
    Knowledge --- Agent
    Memory --- Agent
    Agent --- Tools
    Agent --- Loop
    Agent --- Eval

    classDef component fill:#e1f5ee,stroke:#1d9e75,stroke-width:2px,color:#04342c
    classDef center fill:#eeedfe,stroke:#7f77dd,stroke-width:2px,color:#26215c

    class Brain,Knowledge,Memory,Tools,Loop,Eval component
    class Agent center
```

| Component | Class | Purpose |
|---|---|---|
| Brain | `LocalQwen` | Local Qwen3-0.6B chat model used for routing, answers and conversation |
| Knowledge | `StorySearch` | TF-IDF search over the story collection (cosine similarity on unit-length vectors) |
| Writer | `TinyWriter` | Loads the trained TinyGPT to continue a story or score a sentence by perplexity |
| Agent | `StoryAgent` | Chooses a tool, runs it, keeps the last six messages as memory |

**Tools**

| Tool | What it does |
|---|---|
| `search` | Finds the most similar stories and lets Qwen answer using only those stories |
| `write` | TinyGPT continues the text after the first colon, or starts from "once upon a time" |
| `score` | TinyGPT returns the perplexity of a sentence and the number of unknown words |
| `chat` | Qwen answers normally using recent history |

**Routing.** Qwen is asked to reply with one word. If the word is a valid tool name it is used (`chosen by qwen`); otherwise simple keyword rules decide (`chosen by rules`). This keeps the agent working when the small model gives an invalid answer.

### Evaluation

Eight requests with a known correct tool were routed without running the tools.

| Request | Expected | Got | Chosen by |
|---|---|---|---|
| Find a story about a kite | search | search | rules |
| Is there a story with a boat? | search | chat | rules |
| Write a story: one day, lily | write | write | rules |
| Continue this: tom found a box | write | write | rules |
| Score this: the cat sat on the tree. | score | chat | qwen |
| What is the perplexity of: ben likes cake | score | chat | qwen |
| Hello, how are you? | chat | chat | qwen |
| What is self-attention? | chat | chat | qwen |

**Tool selection accuracy: 5 of 8.** The two failure types are informative. The keyword rules miss questions without the words "find" or "search". The 0.6B model sent both scoring requests to `chat` and, in the interactive loop, answered scoring questions with unrelated text, which shows that a model this small is an unreliable router.

**Limitations specific to this chapter**

- A 0.6B router is not dependable; the rules only cover a few keywords
- The `write` tool is a small word-level model, so its stories are short and often incoherent
- `search` can return a story that only loosely matches, and the answer is generated from it
- Only eight routing tests were run, so 5/8 is an indication, not a precise accuracy
- Memory is the last six messages only

---

## Chapter 7: Retrieval-Augmented Generation (RAG)

Chapter 6 used simple retrieval inside one tool. Chapter 7 turns retrieval into the whole system: find the passages that matter, give them to the model, and answer only from them.

```mermaid
flowchart TD
    Q[Question] --> R["Rewrite follow-up<br/>pronouns to standalone question"]
    R --> E["Embed query<br/>Qwen hidden states, mean-pooled and centred"]
    E --> H["Hybrid score<br/>embedding similarity + keyword overlap"]
    H --> T["Top 8 candidates"]
    T --> RR["Rerank with Qwen<br/>probability of yes vs no"]
    RR --> F["Keep top 3 above the score threshold"]
    F --> G["Generate answer from context only"]
    G --> A["Answer, rewritten query, sources"]
```

### Story RAG chatbot (`QwenRAGChatbot`)

| Step | Method |
|---|---|
| Chunking | Windows of 3 sentences with 1 sentence of overlap, keeping the story id |
| Embeddings | Last hidden states of Qwen3-0.6B, mean-pooled over real tokens, centred by the collection mean and normalised |
| Vector store | Cached in `data/vector_store_qwen.pt` and rebuilt only when the chunks change |
| Retrieval | Embedding similarity plus keyword overlap (stop words removed), top 8 candidates |
| Reranking | Qwen is asked whether each passage is relevant; the probability of "yes" against "no" is the score, and passages below 0.5 are dropped |
| Query rewriting | If a follow-up contains a pronoun, the model rewrites it as a standalone question |
| Answering | Greedy decoding with the instruction to answer only from the context, or say it does not know |
| Evaluation | `evaluate()` checks how many retrieved chunks contain the queried word (kite, boat, dog, cake, puppy) |
| Interface | Gradio chat window showing the answer, the search query and the sources |

The story collection produced **3,221 chunks**.

### Website RAG chatbot (`WebRAGChatbot`)

The website version inherits the retrieval and answering logic and replaces the story data with a live page.

| Step | Method |
|---|---|
| Fetching | Headless Chromium through Playwright, with a normal browser user agent and a short wait for JavaScript content |
| Cleaning | BeautifulSoup removes scripts, styles, navigation, headers, footers, side bars, forms |
| Chunking | Windows of 120 words with 30 words of overlap |
| Indexing | Chunks are embedded and centred in memory, one page at a time added to a page store |
| Answering | If nothing passes the relevance threshold the bot says the information was not found |
| Interface | Pasting a link loads the site; any other message is treated as a question |

Playwright's synchronous API runs in a separate thread so it works inside a Jupyter event loop. An asynchronous version and a visible-browser test that clicks cookie banners are included for debugging.

### Worked examples

| Page | Question | Chunks | Outcome |
|---|---|---|---|
| Yahoo Finance (NVDA) | What is NVIDIA's current share price? | 13 to 15 | Answered **$125.57**, which matches the price shown in the retrieved chunk (close of 10 December) |
| BBC homepage | What are the latest technology developments? | 21 | Answered from unrelated entertainment and security stories, so the answer was not about technology |

Printing the chunks for the Yahoo page shows why retrieval works for the first example: the price sits in one short chunk, but the first two chunks are entirely the cookie consent text. This is the main practical problem when indexing real web pages.

**Limitations specific to this chapter**

- A 0.6B model reranks and answers, so relevance judgments are noisy (the BBC example shows a confident answer to a poorly matched question)
- Consent banners and navigation text are indexed alongside the real content
- Live data such as prices changes; the answer is only as current as the moment the page was fetched
- Only one page at a time was tested, with two questions, so there is no systematic retrieval score for websites
- Pages that need a login, block automated access or load content after interaction return little or no text
- Check a site's terms of use before scraping it

---

## Installation

```bash
git clone https://github.com/analyticswithharry/llm-from-scratch-University-of-east-london.git
cd llm-from-scratch-University-of-east-london

python -m venv venv
# Windows:     venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
jupyter lab
```

**requirements.txt**

```
numpy
pandas
matplotlib
scikit-learn
torch
transformers
peft
huggingface_hub
gtts
gradio
playwright
beautifulsoup4
jupyterlab
```

Open the notebooks and run the cells from top to bottom. A GPU is not required. On Apple Silicon the notebooks use the `mps` device automatically; otherwise they use CUDA if present, or the CPU.

Chapters 4 to 7 need the Qwen3-0.6B weights in `models/Qwen3-0.6B/` (about 1.5 GB, not stored in the repo). Download them once with:

```python
from huggingface_hub import snapshot_download
snapshot_download(repo_id="Qwen/Qwen3-0.6B", local_dir="models/Qwen3-0.6B")
```

The model is public, so no Hugging Face token is needed. Never commit a token to this repository.

After downloading the model, create the remaining folders and add the data (see [Repository Structure](#repository-structure)):

```bash
mkdir -p data outputs
# place qwen_stories.json in data/
# place tinygpt_qwen_best.pt in the project root (saved by Chapter 4)
```

Run the notebooks in order: Chapter 4 produces the stories and TinyGPT weights that Chapters 5 to 7 read.

Chapter 7 also needs a browser for Playwright. Install it once with:

```bash
python -m playwright install chromium
```

Chapter 5's voice assistant uses Google text-to-speech (`gTTS`), which needs an internet connection.

---

## Quick Start

**Train and generate**

```python
model = TinyGPT(texts=train_split + val_split, embedding_dim=64, num_heads=4,
                num_layers=2, feedforward_dim=128, block_size=16, dropout=0.1)

trainer = ValidationTrainer(model, learning_rate=0.001, batch_size=32)
trainer.fit_with_validation(train_split, val_split, epochs=100)

model.load_state_dict(trainer.best_state)

print(model.generate("Water, water,", max_new_tokens=15, temperature=0.8, top_k=5))
```

**Decoding options**

| Strategy | Call |
|---|---|
| Greedy | `model.generate(prompt, temperature=0)` |
| Temperature | `model.generate(prompt, temperature=0.8)` |
| Top-k | `model.generate(prompt, top_k=5)` |
| Top-p | `model.generate(prompt, top_p=0.9)` |

**Load saved weights**

```python
model.load_state_dict(torch.load("tinygpt_best.pt", map_location="cpu"))
```

**Fine-tune Qwen3-0.6B with LoRA (Chapter 5)**

```python
cfg = Config(max_train=480, batch_size=4, max_len=192)
handler = ModelHandler(cfg).load()
handler.add_adapter()

data = StoryData(cfg, handler).load()
scorer = LMScorer(handler, data, cfg)
Trainer(handler, data, scorer, cfg).train()

generator = TextGenerator(handler, data)
print(generator.generate("Continue this story in simple English: Tom had a red ball."))
```

**Run the story agent (Chapter 6)**

```python
brain = LocalQwen(MODEL_DIR)
knowledge = StorySearch(DATA_FILE)
writer = TinyWriter(knowledge.stories, WEIGHTS)
agent = StoryAgent(brain, knowledge, writer)

print(agent.run("Find a story about a dog in the park"))
print(agent.run("Write a story: once upon a time"))
print(agent.run("Score this sentence: the dog ran to the park."))
```

**Ask a question about a website (Chapter 7)**

```python
bot = WebRAGChatbot()
print(bot.load_url("https://finance.yahoo.com/quote/NVDA/"))

answer, query, sources = bot.reply("What is NVIDIA's current share price?")
print(answer, "|", sources)

bot.launch()          # optional Gradio chat window
```

---

## Results

Headline numbers from each stage (details are in the chapter sections above).

| Chapter | Result |
|---|---|
| 3 | 74,291-parameter TinyGPT trained and evaluated with validation perplexity |
| 4 | Larger TinyGPT trained on Qwen-generated stories with a held-out test set |
| 5 | LoRA trains 0.19% of the parameters; validation perplexity 4.32 to 2.81; place accuracy 0.77 to 1.00; coherence AUC 0.956 to 0.990 |
| 6 | Tool selection accuracy 5 of 8 with a 0.6B router and keyword fallback |
| 7 | 3,221-chunk story index; live Yahoo Finance question answered correctly, BBC question answered poorly |

---

## Limitations

- Very small dataset, so validation results are noisy
- Lowercase word-level tokenizer; unseen words become `<unk>`
- Short context window and a small model
- Learned positional embeddings cannot extrapolate past the block size
- Each experiment uses a single random seed
- Early experiments trained and tested on the same repeated text, which measures memorization rather than generalization
- Chapters 4 and 5 train on text written by another model, so their test scores do not show performance on human text
- Chapter 5 test sets and the reasoning set are small, so intervals are wide
- Chapter 6 routing is unreliable with a 0.6B model
- Chapter 7 answers depend on noisy reranking and on the quality of the scraped text

---

## Future Work

- Train on a larger corpus
- Use BPE subword tokenization and keep case
- Average experiments across several seeds
- Try rotary or sinusoidal positional encodings
- Add learning-rate warmup and cosine decay to TinyGPT training
- Remove near-duplicate stories and report the unknown-token rate
- Compare models with a tokenizer-independent metric such as bits per character
- Re-run Chapter 5 with a planned schedule, DoRA and full fine-tuning, and more reasoning problems
- Train the agent's router on labelled requests, or use a larger model for routing
- Add a dedicated embedding model and a stronger reranker to the RAG pipeline
- Strip consent banners and boilerplate before indexing web pages, and build a small labelled question set for website retrieval

---

## References

1. Vaswani et al., *Attention Is All You Need*, 2017
2. NumPy documentation: https://numpy.org/doc/
3. PyTorch documentation: https://pytorch.org/docs/
4. Qwen Team, *Qwen3 Technical Report*, 2025
5. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021
6. Liu et al., *DoRA: Weight-Decomposed Low-Rank Adaptation*, 2024
7. Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, 2020
8. Hugging Face PEFT documentation: https://huggingface.co/docs/peft
9. Playwright for Python documentation: https://playwright.dev/python/
10. Gradio documentation: https://www.gradio.app/docs

---

## Author

**Hemant Thapa**
University of East London | Student ID 4084551
[u4084551@uel.ac.uk](mailto:u4084551@uel.ac.uk)

<div align="center">

&copy; Hemant Thapa 2026

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2c5364,100:0f2027&height=100&section=footer" alt="footer"/>

</div>
