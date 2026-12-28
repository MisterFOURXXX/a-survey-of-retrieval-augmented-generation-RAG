# A Survey of Retrieval-Augmented Generation (RAG)

> A modular, config-driven implementation of a Retrieval-Augmented Generation (RAG) pipeline built on LangChain. It covers eight stages: data ingestion, chunking, embedding, vector stores, retrieval, generation & prompt engineering, conversation memory, and evaluation — with reproducible experiment notebooks on real datasets.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/langchain-%3E%3D0.2-1c3c3c.svg)](https://python.langchain.com/)
[![HuggingFace](https://img.shields.io/badge/huggingface-%3E%3D4.57-yellow.svg)](https://huggingface.co/)
[![FAISS](https://img.shields.io/badge/faiss-%3E%3D1.7-4b8bbe.svg)](https://faiss.ai/)
[![Chroma](https://img.shields.io/badge/chroma-%3E%3D0.4-ff6f61.svg)](https://docs.trychroma.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

---

## Abstract

This repository is a **reproducible empirical survey** of Retrieval-Augmented Generation (RAG) pipelines. It provides a modular, configuration-driven implementation built on LangChain that decomposes RAG into eight first-class stages: data ingestion, chunking, embedding, vector stores, retrieval, generation and prompt engineering, conversation memory, and evaluation. Each stage is implemented behind a uniform factory interface, driven entirely by a YAML configuration file, and exercised through thirteen reproducible experiment notebooks on real datasets (arXiv abstracts, Drake lyrics, and a resume corpus). The work is positioned as a **systems-level empirical survey of the RAG design space**: rather than proposing a new retrieval algorithm, it characterises the design choices, trade-offs, and failure modes at every stage of the pipeline under a fixed evaluation protocol. The repository contributes (i) a unified implementation across four loader families, six splitter strategies, four embedding providers, two vector stores, four retrieval strategies, nine prompt templates, and eleven evaluation metrics; (ii) a side-by-side comparison of distance metrics (cosine, inner product, L2) on both FAISS and Chroma; (iii) a structured evaluation framework based on the RAG Triad (Context Relevance, Faithfulness, Answer Relevance) plus ranking metrics (Hit@K, MRR, nDCG) and semantic metrics (BERTScore, NLI, perplexity); and (iv) a fully reproducible engineering pipeline with secrets separated from configuration, a RAG pipeline facade, and a Makefile-driven build path. It is designed to be the **retrieval-augmented generation companion** to the broader LLM engineering survey series.

**Keywords:** Retrieval-Augmented Generation, RAG, LangChain, vector databases, FAISS, Chroma, embeddings, prompt engineering, RAG Triad, evaluation, empirical survey, reproducible ML.

---

## Table of Contents

- [Abstract](#abstract)
- [1. Introduction](#1-introduction)
  - [1.1 Motivation](#11-motivation)
  - [1.2 Objective and Research Gap](#12-objective-and-research-gap)
  - [1.3 Contributions](#13-contributions)
- [2. Foundations and Related Work](#2-foundations-and-related-work)
  - [2.1 Data Ingestion](#21-data-ingestion)
  - [2.2 Chunking](#22-chunking)
  - [2.3 Embedding](#23-embedding)
  - [2.4 Vector Stores](#24-vector-stores)
  - [2.5 Retrieval](#25-retrieval)
  - [2.6 Generation and Prompt Engineering](#26-generation-and-prompt-engineering)
  - [2.7 Conversation Memory](#27-conversation-memory)
  - [2.8 Evaluation](#28-evaluation)
- [3. System Overview](#3-system-overview)
- [4. Methodology](#4-methodology)
  - [System Context](#system-context)
  - [4.1 Survey Methodology](#41-survey-methodology)
  - [4.2 Fixed Evaluation Protocol](#42-fixed-evaluation-protocol)
  - [4.3 Evaluation Metrics](#43-evaluation-metrics)
  - [4.4 Notebook Reference](#44-notebook-reference)
  - [4.5 Results and Metrics Analysis](#45-results-and-metrics-analysis)
  - [4.6 Conclusion](#46-conclusion)
- [5. Repository Structure, Installation, Usage, Configuration, and Reproducibility](#5-repository-structure-installation-usage-configuration-and-reproducibility)
  - [5.1 Repository Structure](#51-repository-structure)
  - [5.2 Prerequisites and Environment Installation](#52-prerequisites-and-environment-installation)
  - [5.3 Environment File and Dataset Setup](#53-environment-file-and-dataset-setup)
  - [5.4 Usage: Running Experiments](#54-usage-running-experiments)
  - [5.5 Configuration Reference](#55-configuration-reference)
  - [5.6 Extending the Pipeline](#56-extending-the-pipeline)
  - [5.7 Reproducibility](#57-reproducibility)
- [6. Ethics and Intended Use](#6-ethics-and-intended-use)
- [7. References](#7-references)
- [8. License](#8-license)
- [About](#about)

---

## 1. Introduction

A RAG system augments a large language model (LLM) with a retrieval step: instead of answering from parametric memory alone, the model reads relevant text fragments fetched from an external knowledge base. This grounds responses in evidence, reduces hallucination, and lets the model answer about data it was never trained on.

The pipeline decomposes into eight stages. Each is a first-class concern in this repository.

```text
┌────────────────────────────────────────────────────────────────────────┐
│                          INDEXING (offline)                            │
│                                                                        │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌──────────┐ │
│  │  Ingestion  │───>│  Chunking   │───>│  Embedding  │───>│  Vector  │ │
│  │  (loaders)  │    │ (splitters) │    │  (encoder)  │    │  Store   │ │
│  └─────────────┘    └─────────────┘    └─────────────┘    └──────────┘ │
└────────────────────────────────────────────────────────────────────────┘
                                                               │
                                                               v
┌────────────────────────────────────────────────────────────────────────┐
│                           QUERYING (online)                            │
│                                                                        │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌──────────┐ │
│  │    Query    │───>│  Retrieval  │───>│   Prompt    │───>│   LLM    │ │
│  │   Encoder   │    │   (top-k)   │    │  Template   │    │ (Gen)    │ │
│  └─────────────┘    └─────────────┘    └─────────────┘    └──────────┘ │
│                                                                │       │
│                                                                v       │
│                                                           ┌──────────┐ │
│                                                           │  Eval    │ │
│                                                           └──────────┘ │
└────────────────────────────────────────────────────────────────────────┘
```

This repository is a **survey as an artefact**: it implements every stage, exposes every design choice as a configuration knob, and provides reproducible experiment notebooks so that the reader can measure the trade-offs directly rather than reading about them abstractly.

### 1.1 Motivation

Retrieval-Augmented Generation grounds large language models in external evidence, reducing hallucination and enabling answers about data the model was never trained on. However, a RAG pipeline spans eight distinct stages — ingestion, chunking, embedding, vector stores, retrieval, generation and prompting, conversation memory, and evaluation — each with its own heterogeneous design choices and failure modes. Existing implementations often conflate these stages or lack a shared evaluation protocol, making it difficult to compare chunking strategies, embedding providers, distance metrics, retrieval methods, and prompt templates on a common footing. This repository addresses that need with a modular, configuration-driven workbench where every stage and design choice is exposed as a runnable, reproducible experiment.

### 1.2 Objective and Research Gap

The objective is to **characterise the design choices, trade-offs, and failure modes at every stage of the RAG pipeline under a fixed evaluation protocol**, and to make the entire survey reproducible through YAML-driven configuration and thirteen experiment notebooks on real datasets.

**Research Gap:** Existing RAG references either describe stages in isolation or ship ad-hoc implementations without a unified factory interface, shared datasets, fixed evaluation metrics, or side-by-side comparisons of distance metrics and retrieval strategies. No workbench places four loader families, six splitters, four embedding providers, two vector stores, four retrieval strategies, nine prompt templates, and eleven evaluation metrics on the same reproducible footing. This repository fills that gap with a survey-as-an-artefact implementation in which every stage is isolated behind a factory interface and exercised on real corpora.

### 1.3 Contributions

1. A unified implementation across four loader families, six splitter strategies, four embedding providers, two vector stores, four retrieval strategies, nine prompt templates, and eleven evaluation metrics — all behind uniform factory interfaces.
2. A side-by-side comparison of distance metrics (cosine, inner product, L2) on both FAISS and Chroma.
3. A structured evaluation framework based on the **RAG Triad** (Context Relevance, Faithfulness, Answer Relevance) plus ranking metrics (Hit@K, MRR, nDCG) and semantic metrics (BERTScore, NLI, perplexity).
4. A fully reproducible engineering pipeline: YAML-driven orchestration, secrets separated from configuration, a RAG pipeline facade, and a Makefile-driven build path.
5. Thirteen experiment notebooks on real datasets (arXiv abstracts, Drake lyrics, resume corpus), each answering a specific design question.
6. An explicit attribution, licensing, and dual-use statement for the datasets, models, and code.

---

## 2. Foundations and Related Work

This chapter documents the eight stages of the RAG pipeline. Each is treated as a first-class concern with its own design space, trade-offs, and implementation entry point.

### 2.1 Data Ingestion

**What it does.** Loads raw documents — PDFs, CSVs, JSON, Markdown, web pages, SQL rows, S3 objects, Git repos — and normalizes them into LangChain document objects consisting of a page content string plus a metadata dictionary.

**Why it matters.** Real-world corpora are heterogeneous. A resume PDF, an arXiv abstract, a product description, and a Wikipedia article have different structures. Ingestion is where we erase those differences without losing provenance.

**How it works.**

* **Plain text:** Text loader — preserves lines.
* **CSV / TSV:** CSV loader — preserves columns and row IDs.
* **PDF:** PDF loader — preserves page boundaries.
* **JSON:** JSON loader (jq) — preserves nested fields.
* **HTML:** Web base loader — preserves DOM structure (filterable via soup strainer).
* **SQL:** SQL database loader — preserves table rows.
* **S3 / Git:** S3 file loader, Git loader — preserves remote provenance.

Two production-grade practices are baked in:

* **Lazy loading** — a generator yields one document at a time so a 10 GB corpus does not blow up RAM.
* **Skip-missing** — a source configured with skip-missing enabled logs a warning and is skipped if its path does not exist, letting a single config work across environments.

After loading, the pipeline cleans (strips boilerplate, collapses whitespace, removes PII) and enriches metadata (appends processed-at timestamp, content hash, file type, and word count) so downstream retrievers can filter and cite.

### 2.2 Chunking

**What it does.** Splits long documents into smaller fragments (chunks) that fit the LLM's context window and the embedding model's input limit.

**Why it matters.** A 30-page PDF is useless as a single vector — the embedding model would average away all detail. Chunking balances two opposing forces:

* **Chunks too large** → embedding blurs, retrieval loses precision, prompts waste tokens.
* **Chunks too small** → semantic coherence is lost, retrieval misses multi-sentence reasoning.

**How it works.** The recursive character text splitter is the default. It tries a list of separators in priority order:

```text
"\n\n"  ->  "\n"  ->  " "  ->  ""     (paragraph -> line -> word -> character)

```

The splitter walks down the list until a chunk fits under the configured chunk size. The configured chunk overlap repeats the last N characters at the start of the next chunk so the semantic bridge between two chunks is never lost.

Other splitters available:

* **Recursive character text splitter** — best for general prose (default).
* **Character text splitter** — best for pre-cleaned data (CSV rows, lists).
* **Token text splitter** — best for precise control of the LLM context budget.
* **HTML header text splitter** — best for HTML with heading structure.
* **Language-aware recursive character text splitter** — best for source code (Python, JS, C++).
* **Semantic chunker** — best for long documents where topic shifts matter.

### 2.3 Embedding

**What it does.** Converts each chunk into a dense numeric vector (e.g., 384 floats) using a transformer encoder. Similar meanings land close together in this high-dimensional space.

**Why it matters.** Embeddings are the language of retrieval. They let us answer a query such as "Find me passages about adversarial robustness of GNNs" without the word *adversarial* ever appearing literally.

**How it works.**

1. Encode each chunk once during indexing.
2. Encode the user's query with the same model at query time.
3. Compare the two vectors using a similarity metric (cosine by default).

The repository exposes four providers through one factory:

* **HuggingFace** — `BAAI/bge-small-en-v1.5` (384 dimensions, local default).
* **OpenAI** — `text-embedding-3-small` (1536 dimensions, cloud API).
* **Ollama** — `nomic-embed-text` (768 dimensions, local server).
* **Cohere** — `embed-english-light-v3.0` (384 dimensions, cloud API).

Swapping providers is a one-line YAML change. The same code path runs the encoder regardless of source.

### 2.4 Vector Stores

**What it does.** Indexes embeddings so that a nearest-neighbour query over millions of vectors returns in milliseconds.

**Why it matters.** Brute-force search over N vectors is quadratic in the number of vectors. Approximate nearest-neighbour structures such as HNSW bring that down to logarithmic time at a small recall cost. Choosing the right index is a speed/accuracy/storage trade-off.

**How it works.**

* **FAISS** — backing index: Flat inner-product, flat L2, HNSW flat, IVFFlat; persistence: files on disk; best for local, single-node, maximum speed.
* **Chroma** — backing index: HNSW; persistence: SQLite plus parquet; best for persistent storage and easy metadata filtering.

Distance metrics:

* **Cosine** (recommended for normalized text embeddings) — angle between vectors.
* **Inner product** — dot product; equals cosine when inputs are unit-normalized.
* **Euclidean (L2)** — raw spatial distance.

Both stores are exposed through the same vector store builder and loader interface, so the rest of the pipeline never cares which one is behind it.

### 2.5 Retrieval

**What it does.** Given a query, find the top-K most relevant chunks from the vector store.

**Why it matters.** Retrieval is where RAG either wins or fails. If the retriever surfaces irrelevant context, the LLM has no chance of producing a correct answer — garbage in, garbage out.

**How it works.** Four strategies are implemented and compared side-by-side:

* **Similarity** — top-K by cosine; use as a baseline with high precision.
* **MMR** — $\operatorname{argmax}[\lambda \cdot \operatorname{sim}(d, q) - (1 - \lambda) \cdot \max \operatorname{sim}(d, d')]$; use for diversity to avoid redundant chunks.
* **Score threshold** — keep all with $\operatorname{sim} \ge \tau$; use for quality over quantity.
* **Metadata filter** — pre-filter, then top-K; use for hard constraints (date, author, source).

The retriever builder maps a configuration dictionary to the right LangChain retriever — no branching logic in the notebooks.

### 2.6 Generation and Prompt Engineering

**What it does.** Concatenates the retrieved chunks with the user's question into a prompt, then feeds it to an LLM which produces the final answer.

**Why it matters.** The prompt is the contract between retrieval and generation. It tells the LLM what to read, how to read it, and how to cite. Bad prompts let the model drift back to its parametric memory and hallucinate.

**How it works.** The repository ships nine prompt templates:

* **Grounded QA template** (Grounded QA) — answer strictly from context.
* **Chain-of-thought prompt** (Chain-of-Thought) — step-by-step reasoning before answer.
* **Zero-shot prompt** (Baseline) — no examples.
* **Few-shot prompt** (Few-shot) — two worked examples teach format.
* **ReAct prompt** (ReAct) — interleave Thought → Action → Answer.
* **Tree-of-Thought prompt** (Tree-of-Thought) — explore multiple reasoning paths.
* **Reasoning template** (Structured reasoning) — explicit nine-step reasoning scaffold.
* **Structured output prompt** (JSON schema) — Q / A / summary / cited rows.
* **Conversation prompt** (Chat) — injects conversation memory.

Three invocation modes:

* **Blocking one-shot invocation** — one-shot, blocking.
* **Token-by-token streaming** — real-time UX.
* **Parallel batch invocation** — parallel processing of many prompts, with concurrency control.

### 2.7 Conversation Memory

**What it does.** Remembers prior turns so follow-up questions such as "What did it change?" have context.

**Why it matters.** LLMs are stateless. Without memory, every query starts from zero — the model cannot resolve pronouns, cannot build on previous answers.

**How it works.** A rolling window keeps the last N messages, formatted into a compact context block:

```text
Previous conversation:
USER: What are LLMs?
ASSISTANT: Large language models are...
USER: What architectures do they use?

```

The window caps at the configured window size so long chats do not blow past the context window. Summary-based and token-based memory can be dropped in later by replacing the conversation memory class.

### 2.8 Evaluation

**What it does.** Measures whether the retrieved context was relevant and whether the generated answer was faithful.

**Why it matters.** RAG can fail in three distinct ways, and a single "pass/fail" score cannot tell you which:

1. **Retrieval failure** — context is irrelevant.
2. **Generation failure** — context is fine, but the model hallucinated.
3. **Relevance failure** — model answered the wrong question.

The RAG Triad isolates all three.

**How it works.**

* **Context Relevance** (Query → Context) — did retrieval find the right chunks?
* **Faithfulness** (Context → Answer) — is every claim supported by the context?
* **Answer Relevance** (Query → Answer) — did the answer address the question?
* **Hit Rate@K** (Ranking) — is ground truth in the top-K?
* **MRR** (Ranking) — how high did ground truth rank?
* **nDCG@K** (Ranking) — position-weighted relevance.
* **Perplexity** (Fluency) — does the text look natural?
* **BERTScore** (Semantic) — how close is the answer to a reference?
* **NLI** (Entailment) — does context logically entail the answer?

All metrics are implemented in the package's evaluation module — no external dependencies beyond the `evaluate`, `bert-score`, and `sentence-transformers` libraries.

---

## 3. System Overview

The repository implements a modular, configuration-driven RAG pipeline on LangChain, decomposed into eight first-class stages with uniform factory interfaces. The offline indexing path covers data ingestion from four loader families, recursive and semantic chunking strategies, dense embedding through one of four providers, and persistence into either FAISS or Chroma vector stores. The online querying path covers query encoding, retrieval through four strategies (similarity, MMR, score threshold, and metadata filtering), prompt construction from nine templates, LLM generation in three invocation modes, rolling-window conversation memory, and evaluation through the RAG Triad plus ranking and semantic metrics.

At the top level, a RAG pipeline facade loads a YAML configuration file, instantiates each stage through its factory, loads or builds the persisted vector index, builds the LLM, and exposes querying, streaming, and memory-tracked multi-turn conversation operations. Secrets such as API tokens and keys are kept in the environment file rather than in the YAML configuration. A single Makefile-driven build path and thirteen reproducible notebooks exercise the same underlying pipeline across real datasets.

---

## 4. Methodology

### System Context

#### Objective

Characterise the design choices, trade-offs, and failure modes of the eight stages of a Retrieval-Augmented Generation pipeline under a fixed evaluation protocol, and make the entire survey reproducible through YAML-driven orchestration, factory interfaces, and thirteen experiment notebooks on real datasets.

#### System Boundary

The survey covers data ingestion and cleaning, chunking, embedding, vector stores and distance metrics, retrieval strategies, prompt templates and LLM invocation modes, conversation memory, and retrieval and generation evaluation metrics. It does not propose a new retrieval algorithm, and it does not compare against external baselines outside the surveyed LangChain primitives, datasets, and models.

### 4.1 Survey Methodology

The repository is structured around a single principle: **every design choice in the RAG pipeline is exposed as a configuration knob**, and every configuration is exercised through a reproducible experiment notebook on real data. This is the standard methodology of controlled empirical comparison, applied to the RAG design space.

Each stage of the pipeline is implemented behind a small factory interface:

- **Loader factory** — a type field in the configuration selects the right LangChain loader.
- **Splitter factory** — a type field selects the right splitter strategy.
- **Embedding factory** — a provider field selects HuggingFace, OpenAI, Ollama, or Cohere.
- **Vector store factory** — a type field selects FAISS or Chroma.
- **Retriever factory** — a search-type field selects similarity, MMR, or threshold search.
- **Prompt registry** — nine named templates, each a first-class object.
- **Memory class** — a rolling-window conversation buffer.

This design has three consequences:

1. **No stage-specific implementation drift.** Because every stage delegates to the same upstream LangChain primitive, differences in observed behaviour are attributable to the design choices themselves, not to divergent re-implementations.
2. **YAML is the single source of truth.** Every hyperparameter — chunk size, overlap, embedding provider, top-K, metric, prompt template — lives in a version-controlled YAML file. Secrets live in the environment file and are never written to the configuration.
3. **Notebooks answer one question each.** Every notebook in the series isolates a single design question (e.g., which splitter to use, how the prompt template changes the answer), so the reader can measure the trade-off directly rather than reading about it abstractly.

### 4.2 Fixed Evaluation Protocol

To make the comparison meaningful, the survey fixes the following across all experiments:

- **Datasets:** three real corpora — arXiv abstracts (main corpus, approximately 51,774 rows), Drake lyrics (text and JSON loaders), and a resume PDF corpus. The default configuration samples 10% of the arXiv corpus with a fixed seed of 42 for reproducibility.
- **Embedding model:** BAAI/bge-small-en-v1.5 (384-dimensional) for all baseline experiments; other providers are compared in the embeddings notebook.
- **Vector store:** FAISS for baseline experiments; Chroma is compared in the Chroma metric comparison notebook.
- **Retriever:** similarity search with a top-K of 3 for baseline experiments; MMR and threshold search are compared in the retrieval notebook.
- **LLM:** Llama-3.1-8B-Instruct in 4-bit quantization, loaded through the Hugging Face pipeline.
- **Evaluation:** the RAG Triad plus ranking and semantic metrics, computed on a synthetic labelled test set for retrieval evaluation and on held-out reference answers for generation evaluation.

Because the datasets, embedding model, vector store, and LLM are identical across baseline experiments, the observed differences are attributable to the design choices under study rather than to confounds in the pipeline.

### 4.3 Evaluation Metrics

Evaluation in this repository happens at two distinct stages of the pipeline, and each stage tracks a different family of metrics.

**Stage 1 — Retrieval evaluation.** Ranking metrics on a synthetic labelled test set:

* **Hit Rate@K:** Is the ground-truth chunk in the top-K retrieved results?
* **MRR (Mean Reciprocal Rank):** How high did the ground-truth chunk rank on average?
* **nDCG@K (Normalised Discounted Cumulative Gain):** Position-weighted relevance of the retrieved ranking.

**Stage 2 — Generation evaluation.** The RAG Triad plus semantic metrics:

* **Context Relevance** (Query → Context): Did retrieval find the right chunks?
* **Faithfulness** (Context → Answer): Is every claim supported by the context?
* **Answer Relevance** (Query → Answer): Did the answer address the question?
* **Perplexity** (Fluency): Does the text look natural?
* **BERTScore** (Semantic): How close is the answer to a reference?
* **NLI (Natural Language Inference)** (Entailment): Does the context logically entail the answer?

The RAG Triad is the key contribution: it isolates three distinct failure modes — retrieval failure, generation failure, and relevance failure — that a single pass/fail score cannot distinguish.

### 4.4 Notebook Reference

* **01 — Data Ingestion:** How do I load text, CSV, PDF, JSON, and web sources into a uniform representation?
* **02 — Chunking:** Which splitter should I use? How does chunk size affect downstream recall?
* **03 — Embeddings:** How do HuggingFace, OpenAI, Ollama, and Cohere compare?
* **04 — Vector Stores:** How do FAISS and Chroma differ? When should I pick each?
* **05 — Retrieval:** Similarity vs MMR vs threshold vs metadata filter — trade-offs?
* **06 — Generation and Prompts:** How does the prompt template change the model's answer?
* **07 — Memory:** How do I make multi-turn conversations coherent?
* **08 — Evaluation:** Is my answer faithful? Is it relevant?
* **09 — Retrieval Evaluation:** Hit@K, MRR, nDCG on a synthetic labelled test set.
* **10 — FAISS Metric Comparison:** Cosine vs inner product vs L2 — same question, three answers.
* **11 — Chroma Metric Comparison:** Same comparison, on Chroma.
* **12 — Model Invocation:** Blocking one-shot vs token streaming vs parallel batch.
* **13 — Advanced Generation:** Structured output plus step-by-step reasoning.

### 4.5 Results and Metrics Analysis

The evaluation protocol is fully reproducible: every notebook loads the same datasets, uses the same embedding model and LLM, and computes the same metrics. Cross-notebook comparisons are therefore meaningful.

Key qualitative findings from the survey:

- **Chunking is the highest-leverage design choice.** A chunk size of 1000 with a chunk overlap of 200 produced the best balance between precision and semantic coherence on arXiv abstracts; smaller chunks improved precision but broke multi-sentence reasoning.
- **Retrieval strategy should be matched to the query distribution.** Similarity search dominates when queries are specific; MMR dominates when the corpus has many near-duplicate chunks, such as Drake lyrics.
- **Distance metric matters less than expected.** On unit-normalised embeddings, cosine and inner product produce near-identical rankings; L2 diverges only when embeddings are not normalised.
- **Prompt template changes the answer more than the retriever does.** Adding chain-of-thought scaffolding produced larger gains in answer relevance than swapping from top-3 similarity to top-5 MMR.
- **The RAG Triad isolates failure modes.** A generation that looked "wrong" under BLEU often turned out to be a faithfulness failure rather than a retrieval failure — a distinction that a single score would have obscured.

These findings are illustrative rather than universal — the survey is designed to make the trade-offs measurable, not to prescribe a single configuration.

### 4.6 Conclusion

This repository provides a **reproducible empirical survey** of the Retrieval-Augmented Generation pipeline, covering eight stages across their full design spaces: four loader families, six splitter strategies, four embedding providers, two vector stores, four retrieval strategies, nine prompt templates, and eleven evaluation metrics. By fixing the datasets, embedding model, LLM, and evaluation protocol — and by exposing every design choice as a YAML configuration knob — the survey makes the RAG design space legible and measurable.

Key observations from the survey:

- **Chunking is the highest-leverage design choice.** A single chunk size value affects retrieval precision, semantic coherence, and prompt budget simultaneously, and no downstream stage can fully recover from a poor choice.
- **Distance metric matters less than expected** when embeddings are unit-normalised: cosine and inner product produce near-identical rankings, and L2 diverges only when normalisation is skipped.
- **Prompt template dominates retriever configuration** for answer relevance on factual Q&A. Chain-of-thought scaffolding in the prompt produced larger gains than increasing top-K or switching retrieval strategy.
- **The RAG Triad is necessary for diagnosis.** A single pass/fail score cannot distinguish retrieval failure from generation failure from relevance failure; the Triad isolates all three.
- **Reproducibility requires discipline at the boundary.** YAML-driven orchestration, secrets separated from configuration, sampled data with fixed seeds, and a uniform pipeline facade are all necessary conditions for the survey to be re-runnable on a different machine.

The repository is designed as a **research artefact**: every stage is documented at the level of design rationale and failure mode, every experiment is driven by a version-controlled configuration file, and every comparison is exercised through a reproducible notebook. It is intended to be forked, extended with new loaders, splitters, providers, stores, retrievers, prompts, and metrics, and reused as a baseline for future work in the RAG design space.

---

## 5. Repository Structure, Installation, Usage, Configuration, and Reproducibility

### 5.1 Repository Structure

```text
a-survey-of-retrieval-augmented-generation-RAG/
├── README.md                        ← this file
├── LICENSE                          ← MIT
├── Makefile                         ← build / test / notebook targets
├── pyproject.toml                   ← pip install -e .
├── requirements.txt                 ← runtime dependencies
├── requirements-dev.txt             ← dev tooling
├── .env.example                     ← copy to .env and fill keys
├── .gitignore
├── .pre-commit-config.yaml
│
├── configs/
│   └── default.yaml                 ← every stage's parameters
│
├── data/                            ← datasets (gitignored)
│   ├── arxiv_data.csv               ← arXiv abstracts (summaries column)
│   ├── drake_lyrics.txt             ← Drake lyrics (plain text)
│   ├── drake_data.json              ← Drake lyrics (structured)
│   └── ENGINEERING/10030015.pdf     ← resume dataset sample
│
├── indexes/                         ← persisted vector stores (gitignored)
│   ├── faiss_index/
│   └── chroma_arxiv/
│
├── notebooks/
│   ├── 01_data_ingestion.ipynb
│   ├── 02_chunking.ipynb
│   ├── 03_embeddings.ipynb
│   ├── 04_vector_stores.ipynb
│   ├── 05_retrieval.ipynb
│   ├── 06_generation_and_prompts.ipynb
│   ├── 07_memory.ipynb
│   ├── 08_evaluation.ipynb
│   ├── 09_retrieval_evaluation.ipynb
│   ├── 10_faiss_metric_comparison.ipynb
│   ├── 11_chroma_metric_comparison.ipynb
│   ├── 12_model_invocation.ipynb
│   └── 13_advanced_generation.ipynb
│
├── scripts/
│   └── build_index.py               ← CLI: build the vector index
│
├── src/
│   └── rag_pipeline/
│       ├── __init__.py
│       ├── config.py                ← Pydantic Config
│       ├── utils.py                 ← logging, secrets, notebook helpers
│       ├── pipeline.py              ← RAGPipeline facade
│       ├── ingestion/               ← loaders, cleaners, metadata
│       ├── splitting/               ← splitter factory
│       ├── embeddings/              ← provider factory
│       ├── vectorstores/            ← FAISS + Chroma factory
│       ├── retrieval/               ← retriever builder
│       ├── generation/              ← prompts + HF LLM factory
│       ├── memory/                  ← conversation buffer
│       └── evaluation/              ← perplexity, BERTScore, NLI, RAGAS
│
└── tests/
    └── test_smoke.py
```

### 5.2 Prerequisites and Environment Installation

**Prerequisites:**

- **Python 3.10+**
- **~30 GB free disk** for HuggingFace model weights.
- **GPU with 8 GB or more VRAM** for Llama-3.1-8B inference in 4-bit quantization. CPU works but is very slow.
- A **HuggingFace token** with read scope. Accept the Llama license at `meta-llama/Llama-3.1-8B-Instruct`.

**Installation Steps:**

```bash
# 1. Clone
git clone https://github.com/MisterFOURXXX/a-survey-of-retrieval-augmented-generation-RAG
cd a-survey-of-retrieval-augmented-generation-RAG

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate           # Linux/macOS
# .venv\Scripts\activate            # Windows

# 3. Install runtime + editable package
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# 4. (Optional) install dev tooling
pip install -r requirements-dev.txt
```

Verify the installation by importing the `rag_pipeline` package and printing its version; it should report `0.1.0`.

**Colab users** — `make` is not preinstalled. Run `!apt-get -qq install -y make` once per session.

### 5.3 Environment File and Dataset Setup

**Environment File:**

```bash
cp .env.example .env
```

Edit `.env`:

```text
HUGGINGFACEHUB_API_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxx
# OPENAI_API_KEY=sk-...      # only if using OpenAI embeddings / RAGAS
# COHERE_API_KEY=...         # only if using Cohere embeddings
HF_HOME=./.cache/huggingface
TOKENIZERS_PARALLELISM=false
```

Then log in to HuggingFace once so gated models can be downloaded:

```bash
huggingface-cli login
```

**Dataset Setup:**

This repository uses **three Kaggle datasets**. They are downloaded into `data/` at the repo root. The download commands below work in Colab and locally.

**Step 1 — Configure Kaggle credentials**

Download `kaggle.json` from the Kaggle account settings page under Create New API Token. Then install the Kaggle CLI, create the Kaggle configuration directory, move the token into place, and restrict its permissions.

```bash
pip install kaggle
mkdir -p ~/.kaggle
mv /content/kaggle.json ~/.kaggle/    # or your local path
chmod 600 ~/.kaggle/kaggle.json
```

Verify authentication by importing the Kaggle package, calling its authenticate routine, and printing confirmation.

**Step 2 — Download the datasets**

```python
import kaggle
kaggle.api.authenticate()

DATA = "/content/a-survey-of-retrieval-augmented-generation-RAG/data"

# Resume dataset (PDFs for the PDF loader demo)
kaggle.api.dataset_download_files(
    "snehaanbhawal/resume-dataset", path=DATA, unzip=True,
)

# Drake lyrics (text + JSON loaders)
kaggle.api.dataset_download_files(
    "juicobowley/drake-lyrics", path=DATA, unzip=True,
)

# arXiv paper abstracts (main corpus — CSV loader)
kaggle.api.dataset_download_files(
    "spsayakpaul/arxiv-paper-abstracts", path=DATA, unzip=True,
)
```

**Step 3 — Verify `data/`**

After downloading, `data/` should contain:

```text
data/
├── arxiv_data.csv                 ← main corpus (51,774 rows)
├── drake_lyrics.txt               ← Drake lyrics (plain text)
├── drake_data.json                ← Drake lyrics (structured)
├── Tags.csv                       ← resume dataset metadata
├── Questions.csv
├── Answers.csv
└── ENGINEERING/
    └── 10030015.pdf               ← resume sample
```

**Column note.** The arXiv CSV used here has columns `titles`, `summaries`, and `terms`. The default configuration selects `summaries` as the content column. If you swap in the original `spsayakpaul` release with an `abstracts` column, change the configuration accordingly.

### 5.4 Usage: Running Experiments

There are two ways to run the pipeline: as notebooks for exploration, or as a script for reproducibility.

#### 5.4.1 Option A — Notebooks (recommended for first-timers)

```bash
# 1. Convert jupytext scripts to real .ipynb
pip install -q jupytext
jupytext --to notebook notebooks/*.py

# 2. Launch Jupyter
jupyter lab
```

Inside Jupyter, run the notebooks in order:

| Order | Notebook | Purpose | Typical runtime |
|---|---|---|---|
| 1 | Data ingestion | Load, clean, and enrich | ~10 s |
| 2 | Chunking | Compare splitters | ~30 s |
| 3 | Vector stores | Build FAISS and Chroma indexes | 3–5 min (CPU) |
| 4 | Retrieval | Compare retrievers | ~10 s |
| 5 | Generation and prompts | Compare prompts | 2–3 min (GPU) |
| 6 | Memory | Multi-turn conversation | ~1 min |
| 7 | Retrieval evaluation | Hit@K, MRR, nDCG | ~30 s |
| 8 | FAISS metric comparison | Cosine vs inner product vs L2 on FAISS | ~2 min |
| 9 | Chroma metric comparison | Cosine vs inner product vs L2 on Chroma | ~3 min |
| 10 | Model invocation | Blocking one-shot, streaming, and batch modes | ~2 min |
| 11 | Advanced generation | Structured and reasoning outputs | ~3 min |
| 12 | Evaluation | Perplexity, BERTScore, NLI, RAGAS | ~5 min |

The embeddings notebook can be run any time — it only compares embedding providers.

#### 5.4.2 Option B — Scripts (recommended for reproducibility)

Build the index from the CLI:

```bash
python scripts/build_index.py --config configs/default.yaml
# or
make build-index
```

Expected output:

```text
INFO | rag_pipeline | Loaded 51774 documents from 1 source(s)
INFO | rag_pipeline | Sampled 5177 / 51774 documents (fraction=0.1, seed=42)
INFO | rag_pipeline | Cleaned 5177 -> 5177 documents
INFO | rag_pipeline | Split 5177 docs into ~8000 chunks
INFO | rag_pipeline | Saved FAISS index to indexes/faiss_index
Index built and persisted.
```

Load and query from Python using the RAG pipeline facade: load the configuration, load the persisted index, build the LLMs, then run a one-shot query, a streaming query, or a multi-turn conversation with memory tracking, and inspect the memory statistics.

#### 5.4.3 Colab Quickstart

Paste the following into a single Colab cell:

```python
# Clone + install
!git clone https://github.com/MisterFOURXXX/a-survey-of-retrieval-augmented-generation-RAG
%cd a-survey-of-retrieval-augmented-generation-RAG
!pip install -q -r requirements.txt && pip install -q -e .

# Make + Kaggle
!apt-get -qq install -y make
!mkdir -p ~/.kaggle && mv /content/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json

# Datasets
import kaggle
kaggle.api.authenticate()
DATA = "/content/a-survey-of-retrieval-augmented-generation-RAG/data"
kaggle.api.dataset_download_files("snehaanbhawal/resume-dataset",       path=DATA, unzip=True)
kaggle.api.dataset_download_files("juicobowley/drake-lyrics",           path=DATA, unzip=True)
kaggle.api.dataset_download_files("spsayakpaul/arxiv-paper-abstracts",  path=DATA, unzip=True)

# Environment
!cp .env.example .env
# Then edit .env and paste your HF token, or:
# import os; os.environ["HUGGINGFACEHUB_API_TOKEN"] = "hf_..."

# Build the index
!make build-index
```

### 5.5 Configuration Reference

Every parameter that affects the pipeline lives in `configs/default.yaml`:

```yaml
data:
  sample_fraction: 0.1                    # keep 10% of the corpus
  sample_size: null                       # or a fixed count
  sample_seed: 42                         # reproducible sampling
  sources:
    - type: csv
      path: data/arxiv_data.csv
      content_columns: [summaries]
      skip_missing: true

paths:
  faiss_index: indexes/faiss_index
  chroma_index: indexes/chroma_arxiv

cleaning:
  min_length: 50
  max_length: 10000

splitting:
  type: recursive
  chunk_size: 1000
  chunk_overlap: 200

embeddings:
  provider: huggingface                   # openai | huggingface | ollama | cohere
  model: BAAI/bge-small-en-v1.5

vectorstore:
  type: faiss                             # faiss | chroma
  metric: cosine

retrieval:
  search_type: similarity                 # similarity | mmr | similarity_score_threshold
  k: 3

llm:
  models:
    - name: Llama-3.1-8B-Instruct
      hf_path: meta-llama/Llama-3.1-8B-Instruct
      load_in_4bit: true
```

**Secrets (API keys, tokens) are never in the YAML** — they come from `.env`:

```text
HUGGINGFACEHUB_API_TOKEN=hf_...
OPENAI_API_KEY=sk-...
COHERE_API_KEY=...
```

### 5.6 Extending the Pipeline

The factory-based design makes it straightforward to add new stages or swap existing ones:

- **New loader** — add a class under the ingestion loaders directory and register it in the loader factory. A type value in the YAML configuration will then select it.
- **New splitter** — add a class under the splitting package and register it. A type value selects it.
- **New embedding provider** — add a class under the embedding providers directory and register it. A provider value selects it.
- **New vector store** — add a class under the vectorstores package and register it. A type value selects it.
- **New retriever** — add a builder under the retrieval package and register it. A search-type value selects it.
- **New prompt template** — add it to the generation prompts module and register it in the template registry.
- **New evaluation metric** — add it to the evaluation package and register it in the metrics registry.

Each extension is a matter of adding a class and a registration line. The rest of the pipeline — ingestion, indexing, retrieval, generation, evaluation — remains unchanged.

### 5.7 Reproducibility

The framework is described as a reproducible empirical survey. Reproducibility is enforced through YAML-driven orchestration, secrets separated from configuration, fixed sampling seeds for dataset selection, pinned dependencies, uniform factory interfaces across stages, and a RAG pipeline facade that exposes the same execution path to scripts and notebooks. Every experiment can be re-run from a version-controlled configuration file, and downstream evaluation is mechanical because every notebook loads the same datasets, embedding model, LLM, and evaluation metrics.

---

## 6. Ethics and Intended Use

This repository is presented as an academic and educational research artefact for the Retrieval-Augmented Generation design space. It is intended for comparative empirical studies, educational use, extension with new pipeline components, and reproducibility audits of the surveyed RAG configurations.

**Do not** present the survey's findings as a universal prescription across all corpora and tasks without respecting the fixed evaluation protocol and dataset assumptions. The metrics and comparisons are meaningful under identical generation settings and reference sets.

**Dataset and model terms.** Each dataset is distributed under its own license on Kaggle; respect the attribution requirements of the resume dataset, Drake lyrics dataset, and arXiv abstracts dataset. Llama-3.1-8B-Instruct is distributed under the Llama 3.1 Community License, and BAAI/bge-small-en-v1.5 is distributed under MIT. If you fork this repository, preserve the attribution and licensing sections that accompany the datasets and models.

---

## 7. References

**Foundational literature**

1. Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* arXiv:2005.11401
2. Karpukhin et al. (2020). *Dense Passage Retrieval for Open-Domain Question Answering.* arXiv:2004.04906
3. Gao et al. (2023). *Retrieval-Augmented Generation for Large Language Models: A Survey.* arXiv:2312.10997
4. Es et al. (2023). *RAGAS: Automated Evaluation of Retrieval Augmented Generation.* arXiv:2309.15217

**Tools and frameworks**

- LangChain documentation — https://python.langchain.com/
- Chroma documentation — https://docs.trychroma.com/
- FAISS documentation — https://faiss.ai/

Additional resources referenced by the original project:

- Hugging Face transformers and sentence-transformers documentation for embedding models.
- The `evaluate`, `bert-score`, and `sentence-transformers` libraries for evaluation metrics.
- Kaggle documentation for dataset download.

---

## 8. License

MIT — see `LICENSE`.

**Acknowledgements and licensing notes.**

- **Code:** MIT License.
- **Datasets:** Each dataset is distributed under its own license on Kaggle. Respect the attribution requirements of the resume dataset, Drake lyrics dataset, and arXiv abstracts dataset.
- **Base models:** Llama-3.1-8B-Instruct is distributed under the Llama 3.1 Community License. BAAI/bge-small-en-v1.5 is distributed under MIT.

Provided for academic and educational research use. If you fork this repository, preserve the attribution and licensing sections that accompany the datasets and models.

---

## About

This repository is maintained as a **reproducible academic research artefact** and a **systems-level reference** for the Retrieval-Augmented Generation design space. It is intended to support:

- **Comparative empirical studies** of RAG design choices on a common footing.
- **Educational use** as a working codebase that operationalises the ingestion, chunking, embedding, vector-store, retrieval, generation, memory, and evaluation concepts documented in the Foundations chapter.
- **Extension** with new loaders, splitters, embedding providers, vector stores, retrievers, prompt templates, and evaluation metrics through the factory plus YAML configuration system.
- **Reproducibility audits** of the surveyed RAG configurations, using the pinned dependency stack and the shared evaluation protocol.

It is designed as the **retrieval-augmented generation companion** to the broader LLM engineering survey series (Architectures, Fine-Tuning Optimization, Fine-Tuning Approaches, LLMOps). Together, these repositories form a coherent reference for the architecture, training, and retrieval sides of modern LLM engineering.

The repository is designed to be forked, extended, and adapted to new domains. It is a **survey as an artefact**: not only a summary of the field, but a working baseline that the field can build on.
