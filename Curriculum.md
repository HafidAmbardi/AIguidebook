# The AI & Systems Engineering Curriculum

*A complete, self-directed curriculum covering the full AI stack — from mathematical foundations to production infrastructure — plus supplementary tracks in system design and Rust.*

---

## How to Use This Book

Every topic in this curriculum should be studied with the same discipline:

1. **Understand the concept** — what is it, and what problem does it exist to solve?
2. **Understand the use cases** — when should you reach for it?
3. **Understand the code implementation** — build a minimal version yourself.
4. **Understand the math** — if there is theory behind it, learn the theory.
5. **Always include sources** — courses, papers, and official documentation.
6. **Document from the beginning** — keep notes using the template in Appendix A.

To these, add four more working principles:

7. **Understand the trade-offs.** Don't just learn "Kubernetes can scale containers" — ask *why Kubernetes instead of Cloud Run?* and *when is Kubernetes overkill?*
8. **Build it from scratch once.** Neural network → NumPy. Attention → PyTorch. RAG → raw Python. Agent → raw Python. API → FastAPI. Then use frameworks. This prevents framework dependency.
9. **Break things deliberately.** For every production technology ask: *what happens if X fails?* GPU crashes, database unavailable, LLM timeout, network partition, bad deployment, corrupted model, expired API key, 10x traffic, 100x traffic.
10. **Always measure.** Accuracy, quality, latency, throughput, cost, memory, GPU utilization. A project isn't finished when it works — it's finished when you know *how well* it works and *why*.

The single most important mindset:

> **Don't learn AI technologies. Learn the layers of an AI system.** Once you understand the layers, Kubernetes, GCP, LangChain, vLLM, BigQuery, GPUs, and RAG become tools you can reason about rather than technologies you have to memorize.

---

## Contents

- [Part I — Foundations](#part-i--foundations)
  - Chapter 1. Engineering Foundations
  - Chapter 2. Mathematics for Machine Learning
  - Chapter 3. Classical Machine Learning
- [Part II — Deep Learning](#part-ii--deep-learning)
  - Chapter 4. Neural Networks, Backpropagation & Optimization
  - Chapter 5. Deep Learning Architectures
  - Chapter 6. Natural Language Processing & Computer Vision
- [Part III — Large Language Models](#part-iii--large-language-models)
  - Chapter 7. LLM Fundamentals & Transformer Internals
  - Chapter 8. Training, Fine-Tuning & Alignment
  - Chapter 9. Retrieval-Augmented Generation & Vector Databases
  - Chapter 10. LLM Serving & Inference
  - Chapter 11. The Open-Source Model Ecosystem
- [Part IV — Agentic AI](#part-iv--agentic-ai)
  - Chapter 12. Agent Fundamentals
  - Chapter 13. Orchestration Frameworks
  - Chapter 14. AI Harnesses & Coding Agents
- [Part V — Evaluation, Security & Governance](#part-v--evaluation-security--governance)
  - Chapter 15. Evaluation & Observability
  - Chapter 16. AI Security & Governance
- [Part VI — MLOps, Cloud & Infrastructure](#part-vi--mlops-cloud--infrastructure)
  - Chapter 17. Linux, Docker & Containers
  - Chapter 18. Kubernetes
  - Chapter 19. Git, GitOps & CI/CD
  - Chapter 20. The MLOps Lifecycle
  - Chapter 21. Cloud Platforms & Data Engineering
  - Chapter 22. Infrastructure as Code & GPU Infrastructure
- [Part VII — System Design & Production Engineering](#part-vii--system-design--production-engineering)
  - Chapter 23. System Design Fundamentals
  - Chapter 24. Networking, HTTP & Data Ingestion
  - Chapter 25. Databases & Storage
  - Chapter 26. APIs & Service Architecture
  - Chapter 27. Scalability, Queues & Distributed Processing
  - Chapter 28. Reliability, Consistency & Fault Tolerance
  - Chapter 29. Production Architecture, Deployment & Observability
  - Chapter 30. Large-Scale Systems & Case Studies
  - Chapter 31. AI System Architecture
- [Part VIII — Low-Level AI Engineering](#part-viii--low-level-ai-engineering)
  - Chapter 32. GPU Programming
  - Chapter 33. Compilation & Model Optimization
  - Chapter 34. Distributed Training
  - Chapter 35. Inference System Internals
  - Chapter 36. Framework Internals
- [Part IX — Research & Frontier Topics](#part-ix--research--frontier-topics)
  - Chapter 37. Research Skills & Reading Papers
  - Chapter 38. Reinforcement Learning & Alignment
- [Part X — Capstone Project](#part-x--capstone-project)
  - Chapter 39. Building a Production AI Platform
- [Part XI — The Rust Language (Supplementary Track)](#part-xi--the-rust-language-supplementary-track)
  - Chapter 40. Rust Fundamentals & Tooling
  - Chapter 41. Ownership & Data Structures
  - Chapter 42. The Type System & Functional Rust
  - Chapter 43. Idiomatic Rust & Testing
  - Chapter 44. Concurrency & Async Rust
  - Chapter 45. Backend Development in Rust
  - Chapter 46. Advanced Rust & Performance
- [Appendix A — The Topic Study Template](#appendix-a--the-topic-study-template)
- [Appendix B — Suggested Study Plan](#appendix-b--suggested-study-plan)
- [Appendix C — The Anchor Resource Stack](#appendix-c--the-anchor-resource-stack)

---

# Part I — Foundations

## Chapter 1. Engineering Foundations

*The baseline tooling every later chapter assumes: a working command of Python, Linux, Git, SQL, and the scientific Python stack.*

### 1.1 Linux & the Command Line

- Topics: processes, threads, memory, CPU, networking, filesystems, SSH, Bash, environment variables
- These fundamentals pay off directly in Docker, Kubernetes, and GPU work later

### 1.2 Python, NumPy & PyTorch Basics

- Topics: core Python, NumPy array programming, PyTorch tensors and basic training loops
- **Dive into Deep Learning** — combines concepts, math, explanations and executable code in Jupyter notebooks; use it as a running companion through Parts I–III: [D2L](https://d2l.ai)

### 1.3 Git Essentials

- **Pro Git** — free, canonical: [Pro Git](https://git-scm.com/book/en/v2)
- Advanced workflows (branching strategy, rebase, GitOps, CI/CD) are covered in Chapter 19

### 1.4 SQL

- Basic querying, joins, aggregations — deepened in Chapters 21 and 25

### 1.5 Practical Python: CLIs & Data Processing

- **Typer** — modern Python CLI framework with type hints and automatic help generation: [Typer](https://typer.tiangolo.com/)
- **Click** — mature alternative for building composable command-line applications: [Click](https://click.palletsprojects.com/)
- **Polars** — fast DataFrame library with an excellent lazy/streaming model for larger datasets: [Polars](https://docs.pola.rs/)
- **Pandas** — general-purpose tabular data manipulation and ecosystem compatibility: [Pandas](https://pandas.pydata.org/docs/)
- **Python Packaging User Guide** — project structure, dependencies, packaging and distribution: [Python Packaging](https://packaging.python.org/)
- **Real Python** — practical Python project and CLI tutorials: [Real Python](https://realpython.com/)

### Practice

Build a CLI data pipeline with configuration, logging and proper error handling:

```text
app scrape → app clean → app validate → app transform → app export
```

## Chapter 2. Mathematics for Machine Learning

*The single biggest prerequisite gap for most engineers. Do this before backpropagation, not after — it's the difference between memorizing the chain rule and actually understanding it.*

### 2.1 Linear Algebra

- Topics: vectors, matrices, matrix multiplication, dot products, norms, eigenvalues/eigenvectors, projections, tensor operations
- You should be able to look at these and understand them geometrically:

```text
XW + b
QKᵀ
softmax(QKᵀ / √d)
```

- **3Blue1Brown — "Essence of Linear Algebra"** and **"Essence of Calculus"** — free, best intuition-first source: [3Blue1Brown](https://www.3blue1brown.com/topics/linear-algebra)

### 2.2 Calculus

- Topics: derivatives, partial derivatives, chain rule, gradients, Jacobians, computational graphs
- Leads directly into backpropagation (Chapter 4)

### 2.3 Probability & Statistics

- Topics: probability distributions, expectation, variance, conditional probability, Bayes' theorem, maximum likelihood, cross entropy, KL divergence, entropy, sampling, confidence intervals
- **StatQuest** (Josh Starmer) — free YouTube, best for probability/statistics intuition
- This becomes extremely important for ML and LLM evaluation (Chapter 15)

### 2.4 Optimization

- Topics: gradient descent, SGD, momentum, Adam, learning-rate schedules, weight decay, regularization, convex vs non-convex optimization
- **Dive into Deep Learning** — math + concepts + executable code in one place: [D2L](https://d2l.ai)

## Chapter 3. Classical Machine Learning

*Do not jump directly from mathematics to neural networks. Classical ML teaches the core concepts — generalization, evaluation, data hygiene — that every later chapter depends on.*

### 3.1 Supervised Learning

- Topics: linear regression, logistic regression, decision trees, random forests, gradient boosting, XGBoost

### 3.2 Unsupervised Learning

- Topics: k-means, PCA, clustering, dimensionality reduction

### 3.3 Core Concepts

- Topics: train/validation/test split, overfitting, underfitting, bias/variance, feature engineering, regularization, cross-validation, data leakage, class imbalance

### 3.4 Evaluation

- Metrics you must know cold: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, log loss, MSE, MAE, calibration
- **Being able to train a model is not the same as knowing whether the model is good** — evaluation is developed further in Chapter 15

---

# Part II — Deep Learning

## Chapter 4. Neural Networks, Backpropagation & Optimization

*Build the core progression from scratch before touching any framework.*

### 4.1 The Progression

```text
Perceptron → MLP → Activation functions → Loss functions
→ Backpropagation → Gradient descent → Regularization
```

- Implement a tiny neural network **from scratch in NumPy**, then implement it again in **PyTorch**

### 4.2 Optimization & Training Dynamics

- Topics: loss functions, gradient descent variants (SGD, momentum, Adam), regularization (dropout, weight decay, batch norm), and loss-landscape intuition for why some architectures train more easily than others

### 4.3 Resources

- **Karpathy — "Neural Networks: Zero to Hero"** — the best from-scratch treatment; starts with backpropagation and builds up to GPT-like architectures: [Zero to Hero](https://karpathy.ai/zero-to-hero.html)
- **3Blue1Brown — Neural Networks series** — best visual/intuitive treatment of backprop: [3Blue1Brown Neural Networks](https://www.3blue1brown.com/topics/neural-networks)
- **Andrew Ng — Deep Learning Specialization** (Coursera) — Courses 1 & 2 cover backprop and optimization rigorously with math + code: [Deep Learning Specialization](https://www.coursera.org/specializations/deep-learning)
- **MIT 6.S191 — Introduction to Deep Learning** — strong overall DL foundation: [MIT 6.S191](http://introtodeeplearning.com)

## Chapter 5. Deep Learning Architectures

*A progression through the major architecture families, each studied to the point where you can explain why it exists.*

### 5.1 Convolutional Neural Networks

- Topics: convolution, kernels, stride, padding, pooling, feature maps, receptive fields, batch normalization, ResNet
- **Stanford CS231n** — theory + implementation; assignments cover CNNs, RNNs, Transformers, self-supervised learning, diffusion, CLIP and DINO: [CS231n](https://cs231n.stanford.edu)

### 5.2 Sequence Models

- Topics: RNN, LSTM, GRU, Seq2Seq, attention
- Then: encoder, decoder, encoder-decoder, cross-attention, self-attention

### 5.3 Transformers

This deserves a huge amount of attention. You should be able to explain the full stack:

```text
Tokenization → Embeddings → Positional encoding → Q / K / V
→ Self-attention → Multi-head attention → Feed-forward network
→ Residual connections → Layer normalization → Transformer block
→ Stacked transformer
```

Then the model families: **BERT, GPT, T5, Vision Transformer**.

- **"The Illustrated Transformer"** (Jay Alammar) — still the best single explainer for attention and encoder-decoder architecture: [Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- Full internals are treated in Chapter 7

### 5.4 Graph Neural Networks

- **Stanford CS224W — Machine Learning with Graphs** — the canonical GNN course: [CS224W](http://web.stanford.edu/class/cs224w/)

### 5.5 Generative Models

- Topics: diffusion models as an architecture family — increasingly relevant alongside CNN/RNN/Transformers, especially if CV or generative work is in scope

## Chapter 6. Natural Language Processing & Computer Vision

- **Stanford CS224N — NLP with Deep Learning** — word vectors, optimization, RNNs, attention, Transformers, and building NLP systems in PyTorch: [CS224N](http://web.stanford.edu/class/cs224n/)
- **Stanford CS231n** (Chapter 5) for computer vision, including detection and segmentation
- Topics beyond the courses: multimodal models (text + vision)
- Both courses are free with lecture videos and assignments publicly available; most industry courses are downstream summaries of these two

---

# Part III — Large Language Models

## Chapter 7. LLM Fundamentals & Transformer Internals

*Understand what is actually happening inside a language model before orchestrating one.*

### 7.1 Core Mechanics

- Topics: tokenization (BPE/WordPiece), embeddings, context windows, positional encoding, attention, KV cache, sampling (temperature, top-k, top-p), log probabilities, training objective

### 7.2 Modern Architecture Features

- Topics: GQA / MQA, RoPE, Mixture of Experts, long-context mechanisms, KV cache design

### 7.3 Resources

- **Stanford CS336 — Language Modeling from Scratch**: [CS336](https://cs336.stanford.edu/)
- **"Attention Is All You Need"** — the original Transformer paper: [arXiv 1706.03762](https://arxiv.org/abs/1706.03762)
- **Hugging Face LLM Course** — free, community-maintained; covers transformer internals and tokenization from the ground up: [HF LLM Course](https://huggingface.co/learn/llm-course)
- **Hugging Face Transformers docs**: [Transformers](https://huggingface.co/docs/transformers/)
- *Model technical papers* — read the reports for the models you actually use

## Chapter 8. Training, Fine-Tuning & Alignment

*Supervised fine-tuning and preference alignment are different skills with different math and different failure modes.*

### 8.1 The Training Pipeline

```text
Pretraining → Instruction tuning → SFT → Preference optimization → RLHF / DPO
```

You don't necessarily need to implement all of these — but you must understand them conceptually.

### 8.2 Parameter-Efficient Fine-Tuning

- Topics: LoRA, QLoRA, adapters
- **Hugging Face LLM Course** — chapters 11–12 cover LoRA, SFTTrainer, and GRPO reasoning-model training: [HF LLM Course](https://huggingface.co/learn/llm-course)
- **Hugging Face TRL** — the practical library for SFT/DPO/RLHF: [TRL](https://huggingface.co/docs/trl/)
- **DPO paper**: [arXiv 2305.18290](https://arxiv.org/abs/2305.18290)

### 8.3 Training Considerations

- Topics: batch size, gradient accumulation, learning rate, sequence length, GPU memory, gradient checkpointing
- Numeric precision: FP32, FP16, BF16, INT8, INT4

### 8.4 Dataset Engineering

- Topics: data collection, cleaning, deduplication, formatting, train/test split, synthetic data, data quality

### 8.5 The Decision That Matters Most

> **When should I fine-tune instead of using prompting or RAG?**

That decision is more important than knowing how to execute the training command. Compare against Chapter 9.

## Chapter 9. Retrieval-Augmented Generation & Vector Databases

*Load-bearing for nearly all production LLM applications.*

### 9.1 The RAG Pipeline

```text
Documents → Chunking → Embedding → Vector database
→ Retrieval → Reranking → Context construction → LLM
```

### 9.2 Topics

- Vector embeddings, similarity search, approximate nearest neighbors (ANN)
- Chunking strategies, metadata filtering, hybrid search, reranking
- Vector databases: pgvector, Pinecone, Weaviate
- Retrieval evaluation: recall@k, RAGAS
- Understand **when RAG is better than fine-tuning** (and vice versa)

### 9.3 Resources

- **RAG paper**: [arXiv 2005.11401](https://arxiv.org/abs/2005.11401)
- **Hugging Face Agents Course — agentic RAG module** (see Chapter 12): [HF Agents Course](https://huggingface.co/learn/agents-course)

## Chapter 10. LLM Serving & Inference

*"Hosting a model" is its own engineering discipline: memory, batching, and the latency/throughput/cost trade-off.*

### 10.1 Serving Stacks

- Topics: vLLM, Hugging Face TGI, Ollama, TensorRT-LLM; model quantization for serving; batching and continuous batching; KV cache; tensor parallelism; GPU memory; throughput, latency, tokens/sec

### 10.2 The Trade-Off to Internalize

```text
                    Latency
                       ↑
                 ┌─────┴─────┐
                 │   Model   │
                 └─────┬─────┘
        Cost ←─────────┼─────────→ Quality
                       ↓
                  Throughput
```

### 10.3 Resources

- **"Fast & Efficient LLM Inference with vLLM"** — DeepLearning.AI × Red Hat, free, taught by Cedric Clyburn. Covers quantization (LLM Compressor), serving with vLLM (PagedAttention, continuous batching, KV-cache sizing), and benchmarking with GuideLLM — the single best current source for what production LLM hosting means: [DeepLearning.AI vLLM Course](https://www.deeplearning.ai/courses/fast-and-efficient-llm-inference-with-vllm)
- **vLLM official docs**: [vLLM](https://docs.vllm.ai)
- GPU hardware, memory estimation, and renting GPUs are covered in Chapter 22; inference-system internals (PagedAttention, speculative decoding) in Chapter 35

## Chapter 11. The Open-Source Model Ecosystem

### 11.1 The Landscape

- Model families: *Llama*, *Qwen*, *DeepSeek*, *GLM*, *Mistral*
- Topics: model architecture differences, checkpoints/weights, the inference stack, the fine-tuning stack
- **Hugging Face Model Hub**: [Hugging Face](https://huggingface.co/models)

### 11.2 Hands-On Model Inspection & Modification

- Inspect model config, architecture, and weights; modify layers; run inference; experiment with checkpoints
- **Hugging Face Transformers**: [Transformers](https://huggingface.co/docs/transformers/)
- **PyTorch docs**: [PyTorch](https://pytorch.org/docs/stable/)

---

# Part IV — Agentic AI

## Chapter 12. Agent Fundamentals

*Learn the concepts before the frameworks — frameworks are a relatively small subsection of agent engineering.*

### 12.1 The Agent Loop

```text
LLM → Tool calling → State → Memory → Planning
→ Execution → Observation → Reflection
```

### 12.2 Topics

- ReAct, tool use, function calling, structured outputs
- Multi-agent systems, workflow vs agent, human-in-the-loop
- Memory, planning, state machines
- MCP (Model Context Protocol)
- Agent evaluation (developed in Chapter 15)

### 12.3 Resources

- **DeepLearning.AI "Agentic AI"** (Andrew Ng) — the four core design patterns (reflection, tool use, planning, multi-agent) from first principles before frameworks: [Agentic AI](https://www.deeplearning.ai/courses/agentic-ai)
- **Hugging Face AI Agents Course** — free, certificate; starts from agent fundamentals then moves into smolagents, LangGraph and LlamaIndex: [HF Agents Course](https://huggingface.co/learn/agents-course)
- **Google/Kaggle 5-Day AI Agents Intensive** — free, live cohort, good for structured pacing: search "Kaggle 5-Day Agents Intensive"

## Chapter 13. Orchestration Frameworks

- **LangChain** — official docs: [LangChain](https://python.langchain.com/docs/introduction/)
- **LangGraph** — DeepLearning.AI "AI Agents in LangGraph" (free, LangChain-partnered): [AI Agents in LangGraph](https://www.deeplearning.ai/courses/ai-agents-in-langgraph) · [LangGraph docs](https://langchain-ai.github.io/langgraph/)
- **LangChain Academy** — production agent engineering: LangGraph, observability, evaluation, reliable agents, deployment: [LangChain Academy](https://academy.langchain.com/)
- **LlamaIndex** — skim the docs; the dominant alternative for retrieval-heavy pipelines, and you'll encounter it even if you standardize on LangChain
- **smolagents** — covered in the Hugging Face Agents Course (Chapter 12)

## Chapter 14. AI Harnesses & Coding Agents

*How production coding agents are actually built.*

### 14.1 Harness Architecture

- Resources: *OpenCode source*, *SWE-agent*, *Claude Code concepts*
- Topics: agent loop & execution model, context orchestration, tool runtime, state & session management, permissions/sandboxing

### 14.2 OpenCode Internals

- Resources: [OpenCode](https://github.com/anomalyco/opencode), [OpenCode Docs](https://opencode.ai/docs/)
- Topics: agent/tool/provider abstraction, skill & plugin architecture, context loading, sub-agent orchestration, hooks & extensibility

### 14.3 Coding Agent Engineering

- Resources: [SWE-agent](https://github.com/SWE-agent/SWE-agent), [SWE-bench](https://www.swebench.com/), [Agentless](https://github.com/OpenAutoCoder/Agentless)
- Topics: repository exploration, planning/execution, error recovery, context compression, agent evaluation

---

# Part V — Evaluation, Security & Governance

## Chapter 15. Evaluation & Observability

*The question every AI engineer must be able to answer: "How do I know that my AI system actually improved?"*

### 15.1 Metrics

- Traditional ML: accuracy, F1, AUC, MSE (Chapter 3)
- LLMs: correctness, faithfulness, relevance, groundedness, toxicity, safety, latency, cost, tool-call accuracy, agent success rate

### 15.2 Evaluation Systems

- Topics: golden datasets, LLM-as-judge, human evaluation, automated evaluation, regression testing, prompt evaluation, RAG evaluation (RAGAS, recall@k), agent evaluation

### 15.3 Observability

- **LangSmith** — tracing, evals, dataset-based regression testing: [LangSmith Docs](https://docs.smith.langchain.com)
- **LangChain Academy** — dedicated material on agent observability and evaluations, including monitoring cost, quality and latency in production: [LangChain Academy](https://academy.langchain.com/)
- **lm-evaluation-harness** — standard benchmark harness for language models: [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
- **SWE-bench** — the benchmark for coding agents: [SWE-bench](https://www.swebench.com/)
- This is what turns "I fine-tuned a model" into "I can prove it's better and it isn't regressing"

## Chapter 16. AI Security & Governance

*Especially important for regulated industries such as payments — PII redaction, audit logging, and access control on AI systems will come up in compliance reviews.*

### 16.1 Traditional Security

- Topics: authentication, authorization, IAM, secrets management, encryption, network security, API security

### 16.2 AI-Specific Security

- Topics: prompt injection, jailbreaking, data leakage, tool abuse, excessive agency, supply-chain attacks, model/data poisoning, PII leakage
- **OWASP Top 10 for LLM Applications** — the standard reference: [OWASP LLM Top 10](https://owasp.org/www-project-top-10-for-large-language-model-applications/)

### 16.3 The Question to Ask of Every Agent

For any chain of `User → Agent → Tool → Database`:

> What prevents the user from making the agent execute something it shouldn't?

---

# Part VI — MLOps, Cloud & Infrastructure

## Chapter 17. Linux, Docker & Containers

- Linux fundamentals from Chapter 1 are the prerequisite
- Docker topics: images, containers, volumes, networks, Dockerfiles, Docker Compose, registries
- **Docker Get Started** — container fundamentals and deployment concepts: [Docker](https://docs.docker.com/get-started/)
- **Docker Python Guide** — containerizing Python applications specifically: [Docker Python Guide](https://docs.docker.com/guides/python/)

## Chapter 18. Kubernetes

### 18.1 Core Objects

- Topics: Pod, Deployment, Service, Ingress, ConfigMap, Secret, Namespace, PersistentVolume, StatefulSet, Job, CronJob, Horizontal Pod Autoscaler, resource requests/limits, GPU scheduling

### 18.2 Architecture

```text
Control Plane                    Worker Nodes
 ├── API Server                   ├── kubelet
 ├── Scheduler                    ├── container runtime
 ├── Controller Manager           └── pods
 └── etcd
```

And the full deployment stack:

```text
Application → Docker → Kubernetes → GKE → Load Balancer → Monitoring
```

### 18.3 Resources

- **Kubernetes official docs/tutorials** — best free source, always current: [Kubernetes Tutorials](https://kubernetes.io/docs/tutorials/)
- **KodeKloud** — hands-on Kubernetes courses/labs, widely used by DevOps engineers moving into MLOps: [KodeKloud](https://kodekloud.com)
- **Kubeflow** — Kubernetes-native ML pipelines; bridges K8s and MLOps directly: [Kubeflow Docs](https://www.kubeflow.org/docs/)
- **KServe** — model serving on Kubernetes: [KServe](https://kserve.github.io/website/)

## Chapter 19. Git, GitOps & CI/CD

*More than version control: the delivery machinery for software and models alike.*

### 19.1 Advanced Git

- Topics: branching, merge, rebase, cherry-pick, revert, tags, git hooks, PR workflow, code review, semantic versioning
- **Pro Git**: [Pro Git](https://git-scm.com/book/en/v2)

### 19.2 CI/CD

```text
git push → tests → lint → build → Docker image
→ registry → deployment → smoke test
```

- **GitHub Actions** — free, official: [GitHub Actions](https://docs.github.com/actions) — pair with a Jenkins basics tutorial, since many enterprise MLOps stacks still use Jenkins

### 19.3 GitOps

- **ArgoCD** — official docs + tutorial: [ArgoCD](https://argo-cd.readthedocs.io/)

### 19.4 CI/CD for Machine Learning

ML delivery versions four things at once:

```text
code + data + model + configuration
```

- **Abhishek Veeramalla's MLOps course** — consistently ranked top for DevOps→MLOps transitions; covers DVC + MLflow + Docker + KServe on Kubernetes: search "Abhishek Veeramalla MLOps" on Udemy/YouTube

## Chapter 20. The MLOps Lifecycle

*Experiment tracking, versioning, registries, monitoring, and reproducibility — the connective tissue between Git and Kubernetes.*

### 20.1 Experiment Tracking

- **MLflow** — experiment tracking + model registry: [MLflow Docs](https://mlflow.org/docs/latest/index.html)
- **Weights & Biases** — the main commercial alternative

### 20.2 Model Registry

- Version models (`v1 → v2 → v3`) and promote them through environments: `Development → Staging → Production`

### 20.3 Data & Model Versioning

- **DVC** — data/model versioning, git-like: [DVC Docs](https://dvc.org/doc)

### 20.4 Model Monitoring

- Topics: latency, throughput, errors, data drift, concept drift, prediction drift, model quality

### 20.5 Reproducibility

You should eventually be able to answer:

> "Why did the model deployed on August 12 perform differently from the model we trained on August 1?"

### 20.6 Resources

- **Google Cloud MLOps Specialization** — explicitly covers CI/CD, Google Cloud architectures, repeatable training/inference workflows, and model evaluation: [MLOps on Google Cloud](https://www.coursera.org/specializations/machine-learning-operations-mlops-on-google-cloud)
- **Coursera MLOps catalog** — a useful sanity check on deployment, monitoring, CI/CD, data pipelines and governance coverage: [Coursera MLOps](https://www.coursera.org/courses?query=mlops)

## Chapter 21. Cloud Platforms & Data Engineering

*MLOps isn't "Kubernetes + model + GPU." It's the full data lifecycle.*

### 21.1 The Data Lifecycle

```text
Data → Ingestion → Storage → Processing → Feature/data preparation
→ Training → Evaluation → Registry → Deployment → Monitoring
→ Feedback → New data
```

### 21.2 Data Engineering Fundamentals

- Topics: SQL, data modeling, OLTP vs OLAP, data warehouses, data lakes, ETL/ELT, batch processing, streaming, data quality, data versioning

### 21.3 Google Cloud Platform

Learn services **as parts of an architecture**, not as isolated products:

- IAM, service accounts, VPC, Compute Engine, Cloud Storage, Cloud Run, GKE, BigQuery, Pub/Sub, Artifact Registry, Secret Manager, Cloud Logging, Cloud Monitoring, Vertex AI

### 21.4 Resources

- **Google Cloud free training path** — always current, since it's vendor material: [Data Engineering & Analytics Training](https://cloud.google.com/learn/training/data-engineering-and-analytics)
- **Coursera: "Data Engineering, Big Data, and Machine Learning on GCP"** — official specialization with hands-on Qwiklabs: [Coursera Specialization](https://www.coursera.org/specializations/gcp-data-machine-learning)
- **Google Cloud Skills Boost** — hands-on cloud labs: [Skills Boost](https://www.cloudskillsboost.google/)
- **BigQuery ML** — train models directly in SQL; useful when overseeing analytics + ML teams (built into the specializations above)

## Chapter 22. Infrastructure as Code & GPU Infrastructure

### 22.1 Infrastructure as Code

- **Terraform on GCP** — official HashiCorp tutorial: [Terraform GCP Get Started](https://developer.hashicorp.com/terraform/tutorials/gcp-get-started)

### 22.2 Hardware Fundamentals

- Topics: CPU, GPU, CUDA, VRAM, RAM, PCIe, NVLink, TPU
- Why GPUs work for ML: `matrix multiplication → parallel computation → GPU`

### 22.3 GPU Memory Estimation

Understand why a `7B model × FP16` requires a certain amount of memory, and why training and inference need additional memory for:

```text
Weights + Activations + Gradients + Optimizer states + KV cache
```

Then: GPU utilization, memory utilization, batch size, quantization, multi-GPU setups.

### 22.4 Renting & Procuring GPUs

- Topics: on-demand vs spot/preemptible pricing; providers (GCP, RunPod, Lambda Labs, CoreWeave); multi-GPU parallelism strategies (data/tensor/pipeline parallelism)
- The vLLM course (Chapter 10) covers GPU memory and KV-cache management — the practical skill that makes "renting the right GPU" possible
- Deep dives: CUDA programming in Chapter 32, distributed training in Chapter 34

---

# Part VII — System Design & Production Engineering

*Theory and practice are interleaved: each chapter pairs the concepts with hands-on builds, growing one data platform from a single script into a distributed system.*

## Chapter 23. System Design Fundamentals

### 23.1 Core Concepts

- **ByteByteGo** — very visual explanations of scalability, availability, caching, databases, load balancing, and common architectures; also has dedicated **ML System Design** and **Generative AI System Design** tracks: [ByteByteGo](https://bytebytego.com/)
- **System Design Primer** — one of the best free, comprehensive references with diagrams and examples: [System Design Primer](https://github.com/donnemartin/system-design-primer)
- **Designing Data-Intensive Applications** (Martin Kleppmann) — the canonical book for the *why* behind system design decisions: [DDIA](https://dataintensive.net/)
- **GeeksforGeeks System Design** — quick reviews of individual concepts: [System Design Tutorial](https://www.geeksforgeeks.org/system-design-tutorial/)
- Core vocabulary: load balancing, horizontal vs vertical scaling, caching, CDN, queues, pub/sub, replication, sharding, partitioning, consistency, CAP theorem, idempotency, rate limiting, circuit breakers

### 23.2 Practice

- Start with **URL Shortener, Pastebin, Rate Limiter, and File Storage**
- **Hello Interview** — structured system-design practice and interview-style problems: [Hello Interview](https://www.hellointerview.com/)

## Chapter 24. Networking, HTTP & Data Ingestion

### 24.1 Networking Fundamentals

- **Cloudflare Learning Center** — excellent visual explanations of DNS, HTTP, TLS, TCP, CDN, caching, proxies, and load balancing: [Cloudflare Learning Center](https://www.cloudflare.com/learning/)
- **ByteByteGo** — how a request travels through DNS → CDN → load balancer → application → database: [ByteByteGo](https://bytebytego.com/)
- **Hussein Nasser** — practical networking/backend explanations: HTTP, TCP, proxies, databases, distributed systems

### 24.2 HTTP & APIs

- **MDN Web Docs** — authoritative reference for HTTP, WebSockets, TLS-related web concepts, and browser networking: [MDN HTTP](https://developer.mozilla.org/en-US/docs/Web/HTTP)
- **gRPC documentation** — learn RPC after understanding REST and HTTP: [gRPC](https://grpc.io/docs/)

### 24.3 Hands-On: Web Scraping & Reliable Ingestion

- **Scrapy** — production-oriented Python scraping framework: spiders, selectors, pagination, pipelines, concurrency: [Scrapy](https://docs.scrapy.org/)
- **Requests** — HTTP requests, sessions, timeouts, authentication: [Requests](https://requests.readthedocs.io/)
- **HTTPX** — modern async HTTP client for concurrent ingestion: [HTTPX](https://www.python-httpx.org/)
- **ScrapeOps** — practical guides for proxies, rate limits, retries, and production scraping: [ScrapeOps](https://scrapeops.io/)
- **Real Python** — practical scraping tutorials (Requests, BeautifulSoup, APIs): [Real Python](https://realpython.com/tutorials/web-scraping/)

### 24.4 Practice

Build:

```text
Website / API → HTTP Client → Parser → Validation → Clean Dataset → JSON / CSV
```

## Chapter 25. Databases & Storage

### 25.1 Relational Fundamentals

- **PostgreSQL Documentation & Tutorial** — the practical reference for relational databases: SQL, schemas, indexes, transactions, constraints: [PostgreSQL](https://www.postgresql.org/docs/) · [Tutorial](https://www.postgresql.org/docs/current/tutorial.html)
- **Use The Index, Luke!** — excellent practical resource for indexing and query performance: [Use The Index, Luke!](https://use-the-index-luke.com/)
- **CMU Database Group lectures** — deep explanations of database internals: storage, indexes, transactions, query processing

### 25.2 NoSQL & Distributed Storage

- **AWS Database Blog** — comparisons of relational, key-value, document, graph, and other storage models: [AWS Database Blog](https://aws.amazon.com/blogs/database/)
- **Martin Kleppmann's talks** — replication, partitioning, consistency, distributed data, stream processing

### 25.3 Hands-On: Python Database Integration & Object Storage

- **SQLAlchemy** — ORM + SQL expression concepts and connection management: [SQLAlchemy](https://docs.sqlalchemy.org/)
- **Alembic** — database migrations for SQLAlchemy projects: [Alembic](https://alembic.sqlalchemy.org/)
- **MinIO** — S3-compatible object storage you can run locally: [MinIO](https://min.io/docs/minio/linux/index.html)
- **AWS S3 documentation** — production object-storage concepts: [Amazon S3](https://docs.aws.amazon.com/s3/)

### 25.4 Practice

Design an e-commerce database, chat/messaging storage, Dropbox-like file storage, and social-media feed storage — focusing on **why you choose a database**, not simply naming technologies. Then build:

```text
Web / API → Scraper → Raw Data → Processing ─┬──→ PostgreSQL
                                             └──→ Object Storage
```

Learn the distinction between **database storage vs object storage** rather than treating them as interchangeable.

## Chapter 26. APIs & Service Architecture

### 26.1 Building APIs

- **FastAPI** — production APIs with validation, dependency injection, async support, automatic OpenAPI docs: [FastAPI](https://fastapi.tiangolo.com/)
- **Pydantic** — type-based validation and serialization: [Pydantic](https://docs.pydantic.dev/)
- **REST API Tutorial** — HTTP methods, status codes, resources, pagination, API conventions: [REST API Tutorial](https://restfulapi.net/)
- **MDN HTTP** — keep using this to understand what happens underneath the framework: [MDN HTTP](https://developer.mozilla.org/en-US/docs/Web/HTTP)

### 26.2 Practice

Turn your dataset into a layered service and implement filtering, pagination, search, CRUD, validation, authentication, and error handling:

```text
Client → FastAPI → Service Layer → Repository / Data Access → PostgreSQL
```

## Chapter 27. Scalability, Queues & Distributed Processing

### 27.1 Scaling Concepts

- **ByteByteGo** — horizontal scaling, sharding, caching, replication, queues, load balancing: [ByteByteGo](https://bytebytego.com/)
- **System Design Primer** — scaling systems from thousands to millions of users: [System Design Primer](https://github.com/donnemartin/system-design-primer)
- **AWS Architecture Center** — real production architecture patterns: [AWS Architecture Center](https://aws.amazon.com/architecture/)

### 27.2 Distributed Systems Theory

- **MIT 6.824 — Distributed Systems** — replication, consensus, fault tolerance: [MIT 6.824](https://pdos.csail.mit.edu/6.824/)
- **Martin Kleppmann's lectures** — why distributed systems behave differently from single-machine systems

### 27.3 Hands-On: Queues, Workers & Async

- **Celery** — distributed task queues, workers, retries, scheduling: [Celery](https://docs.celeryq.dev/)
- **RabbitMQ Tutorials** — queues, producers, consumers, acknowledgements, routing: [RabbitMQ Tutorials](https://www.rabbitmq.com/tutorials)
- **Redis** — queues, caching, distributed coordination: [Redis Docs](https://redis.io/docs/)
- **Python asyncio** — understand asynchronous I/O before distributed workers: [asyncio](https://docs.python.org/3/library/asyncio.html) · [Real Python — Async IO](https://realpython.com/async-io-python/)

### 27.4 Practice

Take a simple `Client → Application → Database` and progressively introduce:

```text
CDN → Load Balancer → Multiple Application Servers → Cache
→ Database Replicas → Message Queue → Workers
```

understanding **what problem each component solves**. Then scale your own pipeline:

```text
              ┌→ Worker 1 ─┐
URLs → Queue ─┼→ Worker 2 ─┼→ Database
              ├→ Worker 3 ─┤
              └→ Worker 4 ─┘
```

Add **retries, rate limiting, batching, job status, deduplication and failure handling**.

## Chapter 28. Reliability, Consistency & Fault Tolerance

### 28.1 Distributed Reliability

- **AWS Builders' Library** — retries, timeouts, overload protection, idempotency, distributed reliability: [AWS Builders' Library](https://aws.amazon.com/builders-library/)
- **Google SRE resources** — reliability, availability, monitoring, incident management: [Google SRE](https://sre.google/resources/)
- **Cloudflare Learning Center** — failover, redundancy, distributed infrastructure: [Cloudflare](https://www.cloudflare.com/learning/)

### 28.2 Consistency & Consensus

- **Jepsen** — real-world analysis of distributed databases and consistency failures; "distributed system guarantees" often have subtle trade-offs: [Jepsen](https://jepsen.io/)
- **MIT 6.824** — Raft, replication, fault tolerance, consensus: [MIT 6.824](https://pdos.csail.mit.edu/6.824/)

### 28.3 Practice

Design a payment system, an order processing system, and a distributed notification system. Explicitly reason about:

**retry → timeout → idempotency → duplicate request → partial failure → recovery**

## Chapter 29. Production Architecture, Deployment & Observability

### 29.1 Architecture Patterns

- **AWS Architecture Center** — microservices, event-driven systems, serverless, containers, multi-region: [AWS Architecture Center](https://aws.amazon.com/architecture/)
- **Microsoft Azure Architecture Center** — alternative source for patterns and trade-offs: [Azure Architecture Center](https://learn.microsoft.com/en-us/azure/architecture/)
- **Martin Fowler** — the trade-offs behind microservices, event-driven architecture, CQRS: [Martin Fowler](https://martinfowler.com/)

### 29.2 Observability

- **OpenTelemetry** — logs, metrics, and distributed traces: [OpenTelemetry](https://opentelemetry.io/docs/)
- **Prometheus** — metrics collection and monitoring: [Prometheus](https://prometheus.io/docs/)
- **Grafana** — dashboards and visualization: [Grafana](https://grafana.com/docs/)
- **Google SRE** — monitoring, SLOs, SLIs, error budgets, incident response: [Google SRE](https://sre.google/resources/)

### 29.3 Practice

Design one complete production system (Uber, Netflix, food delivery, ride sharing, or video streaming). For every component, explain:

> **Why does it exist? What problem does it solve? What happens if it fails?**

Then deploy your own pipeline end to end — `Scraper → Queue → Workers → Database → API → Client` — and add:

**Docker → tests → CI/CD → logs → metrics → tracing → health checks → secrets**

(Containers and CI/CD tooling are covered in Chapters 17 and 19.)

## Chapter 30. Large-Scale Systems & Case Studies

### 30.1 Advanced Distributed Systems

- **MIT 6.824** — distributed transactions and implementation-oriented learning: [MIT 6.824](https://pdos.csail.mit.edu/6.824/)
- **Martin Kleppmann** — event sourcing, stream processing, data-intensive architectures
- **Jepsen** — real consistency failures in distributed databases: [Jepsen](https://jepsen.io/)
- **Confluent Developer** — practical Kafka/event-streaming tutorials: [Confluent Developer](https://developer.confluent.io/)

### 30.2 Case Studies

- **ByteByteGo** — large-scale case studies: YouTube, Netflix, WhatsApp, Uber, Twitter, search: [ByteByteGo](https://bytebytego.com/)
- **Hello Interview** — structured walkthroughs and practice: [Hello Interview](https://www.hellointerview.com/)
- **System Design Primer** — a large collection of questions, solutions, and diagrams: [System Design Primer](https://github.com/donnemartin/system-design-primer)
- **Google Cloud Architecture Center** — large-scale data processing patterns: [Google Cloud Architecture](https://cloud.google.com/architecture)

### 30.3 Capacity Planning

Practice estimating:

```text
Users → Requests/second → Bandwidth → Storage
→ Database operations → Cache size → Server capacity
```

Then identify the **first bottleneck** and design around it.

### 30.4 Practice

Scale your data platform toward:

```text
                    ┌→ Worker Cluster
                    │
Sources → Ingestion → Queue → Processing → Storage
                    │                       ↓
                    └→ Retry / DLQ        API
                                            ↓
                                          Client
```

Then introduce: replication, partitioning, sharding, caching, fault tolerance, data consistency, backpressure, capacity planning, disaster recovery, multi-region architecture.

## Chapter 31. AI System Architecture

*Everything from Parts III–VI assembled into system designs you could own in production.*

### 31.1 Core Resources

- **Full Stack Deep Learning** — the reference course for ML-powered product architecture: [Full Stack Deep Learning](https://fullstackdeeplearning.com/)
- **Designing Machine Learning Systems** (Chip Huyen): [DMLS](https://huyenchip.com/books/)
- **Machine Learning System Design Interview** (Ali Aminian & Alex Xu) — the ByteByteGo companion book

### 31.2 Building Blocks

- **Agent / RAG / inference architecture** — [RAG paper](https://arxiv.org/abs/2005.11401), [LangGraph](https://langchain-ai.github.io/langgraph/), *vLLM*
- **Model gateway & routing** — [LiteLLM](https://github.com/BerriAI/litellm)
- **Distributed systems for AI** — [DDIA](https://dataintensive.net/), [Ray](https://docs.ray.io/)
- **Reliability / fault tolerance** — *Kubernetes*, *Ray*, production distributed-systems patterns
- **Observability** — [OpenTelemetry](https://opentelemetry.io/), [OpenLLMetry](https://github.com/traceloop/openllmetry)
- **Evaluation infrastructure** — [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), [SWE-bench](https://www.swebench.com/)
- **Deployment & lifecycle** — [Kubernetes](https://kubernetes.io/docs/), [KServe](https://kserve.github.io/website/)

### 31.3 Architecture Trade-Offs

Every design decision trades between: **latency, cost, throughput, quality, reliability** (resources: *Full Stack Deep Learning*, *vLLM*, *SGLang*, *Kubernetes*).

### 31.4 Practice

Design: **"An AI tutor serving 1 million students."**

```text
Mobile/Web
    ↓
API Gateway
    ↓
Load Balancer
    ↓
Application Servers
    ↓
Agent Orchestrator
    ├── LLM
    ├── Vector DB
    ├── User DB
    └── Tools
           ↓
       External APIs
```

Then answer: How does it scale? How much does it cost? Where is the bottleneck? What happens when the LLM goes down? How do we cache? How do we monitor it? How do we prevent abuse?

---

# Part VIII — Low-Level AI Engineering

## Chapter 32. GPU Programming

### 32.1 CUDA Execution Model

- Topics: CUDA threads, blocks, grids, SMs, warps
- **CUDA C++ Programming Guide**: [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)

### 32.2 Memory Hierarchy

- Topics: registers, shared memory, L1/L2, global memory, memory coalescing
- **CUDA Best Practices Guide**: [CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

### 32.3 Warps & Occupancy

- Topics: warp scheduling, occupancy, register pressure, shared memory, latency hiding

### 32.4 Memory-Bound vs Compute-Bound

- Topics: arithmetic intensity, memory bandwidth, compute throughput, roofline model

### 32.5 Writing Kernels

- Topics: vector operations, matmul, softmax, layer norm, attention, kernel optimization
- **Triton Tutorials**: [Triton](https://triton-lang.org/main/getting-started/tutorials/)

### 32.6 Profiling

- **NVIDIA Nsight Compute**: [Nsight Compute](https://developer.nvidia.com/nsight-compute)
- **NVIDIA Nsight Systems**: [Nsight Systems](https://developer.nvidia.com/nsight-systems)

## Chapter 33. Compilation & Model Optimization

### 33.1 Compiler Stacks

- **MLIR**: [MLIR](https://mlir.llvm.org/) · **OpenXLA**: [OpenXLA](https://openxla.org/) · **Apache TVM**: [TVM](https://tvm.apache.org/) · **TensorRT**: [TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/) · **PyTorch Compiler / TorchInductor**: [PyTorch Compiler](https://pytorch.org/docs/stable/torch.compiler.html)

### 33.2 Graph Lowering

- Topics: graph representation, IR, lowering, optimization passes, code generation (resources: *MLIR*, *OpenXLA*, *TorchInductor*)

### 33.3 Fusion & Memory Optimization

- Topics: operator fusion, kernel fusion, reducing memory movement; tensor layouts, memory access, tiling (resources: [PyTorch Compiler](https://pytorch.org/docs/stable/torch.compiler.html), [Triton](https://triton-lang.org/), *TensorRT*)

### 33.4 Quantization

- Topics: INT8, INT4, FP8, weight-only quantization, activation quantization
- **Hugging Face Quantization overview**: [HF Quantization](https://huggingface.co/docs/transformers/main/en/quantization/overview)
- **GPTQ**: [arXiv 2210.17323](https://arxiv.org/abs/2210.17323) · **AWQ**: [arXiv 2306.00978](https://arxiv.org/abs/2306.00978)

### 33.5 Pruning & Distillation

- **Torch-Pruning**: [Torch-Pruning](https://github.com/VainF/Torch-Pruning)
- **Knowledge Distillation**: [arXiv 1503.02531](https://arxiv.org/abs/1503.02531)

## Chapter 34. Distributed Training

- **Parallelism strategies** — data / tensor / pipeline / expert parallelism: *Megatron Core*
- **FSDP / ZeRO / Megatron** — [PyTorch FSDP](https://pytorch.org/docs/stable/fsdp.html), [DeepSpeed ZeRO](https://www.deepspeed.ai/tutorials/zero/), [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
- **NCCL & collective communication** — all-reduce, all-gather, reduce-scatter, all-to-all: [NVIDIA NCCL](https://docs.nvidia.com/deeplearning/nccl/)
- **Communication–computation overlap** — *Megatron Core*, *NCCL*
- **Scaling & fault tolerance** — *Megatron Core*, *DeepSpeed*, *PyTorch Distributed*

## Chapter 35. Inference System Internals

- **Prefill / decode** — [vLLM](https://docs.vllm.ai/), [SGLang](https://docs.sglang.io/)
- **KV-cache management & paged attention** — [PagedAttention paper](https://arxiv.org/abs/2309.06180)
- **Continuous batching** — [Orca](https://www.usenix.org/conference/osdi22/presentation/yu), *vLLM*
- **Speculative decoding** — [Speculative Decoding paper](https://arxiv.org/abs/2211.17192)
- **Serving engines** — [vLLM](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang), [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)
- **Serving & GPU scheduling** — *Kubernetes*, *NVIDIA GPU Operator*, *vLLM*, *Ray*
- **gLLM** — *kalosm-community/gllm*

## Chapter 36. Framework Internals

- **PyTorch dispatcher** — *PyTorch source*
- **Autograd** — [PyTorch Autograd](https://pytorch.org/docs/stable/autograd.html)
- **TorchDynamo / AOTAutograd / Inductor** — [PyTorch Compiler](https://pytorch.org/docs/stable/torch.compiler.html)
- **Custom operators** — [PyTorch Custom Operators](https://pytorch.org/tutorials/advanced/python_custom_ops.html)
- **CUDA / Triton integration** — [PyTorch CUDA](https://pytorch.org/docs/stable/cuda.html), [Triton](https://triton-lang.org/)

---

# Part IX — Research & Frontier Topics

## Chapter 37. Research Skills & Reading Papers

*The skill that separates "AI engineer who knows frameworks" from someone genuinely strong technically.*

### 37.1 How to Read a Paper

```text
Abstract → Problem → Prior work → Method
→ Experiments → Ablations → Limitations
```

### 37.2 A Starting Reading List

- Attention Is All You Need · BERT · the GPT papers · ResNet · LoRA · DPO · the RAG papers · Mixture of Experts · Diffusion

You don't need to memorize papers. The goal is:

> **Can I understand why this architecture exists and what problem it solves?**

### 37.3 Research Practice

- Topics: reproducing papers, ablation studies, benchmarking, experiment design

## Chapter 38. Reinforcement Learning & Alignment

*Not needed immediately, but eventually essential for understanding how modern models are aligned.*

### 38.1 The RL Loop

```text
Agent → Environment → Action → Reward → Policy
```

### 38.2 Topics

- MDPs, states, actions, rewards, policies, value functions
- Q-learning, policy gradients, actor-critic, PPO

### 38.3 Connection to LLMs

Understand how RL relates to: **RLHF, RLAIF, preference optimization, agent training** (this closes the loop with Chapter 8).

---

# Part X — Capstone Project

## Chapter 39. Building a Production AI Platform

*Rather than fifty disconnected exercises, build one progressively more sophisticated AI system — for example, a production-grade AI tutor or AI search system. By the final version, you will have built a miniature of a real production AI architecture.*

### Version 1 — A Simple Application

```text
Python → LLM API → Simple application
```

### Version 2 — Add Retrieval

```text
LLM + RAG + Vector DB
```

### Version 3 — Add Agency

```text
RAG + Agent + Tools
```

### Version 4 — Ship It

```text
Docker → CI/CD → Cloud Run
```

### Version 5 — Scale It

```text
Kubernetes → GKE → GPU inference
```

### Version 6 — Close the Data Loop

```text
BigQuery + Data pipeline + Evaluation + Monitoring
```

### Version 7 — The Full Platform

```text
Users
 ↓
Load Balancer
 ↓
API
 ↓
Agent
 ├── LLM
 ├── RAG
 ├── Tools
 └── Memory
       ↓
Data layer
 ├── PostgreSQL
 ├── Vector DB
 └── BigQuery

Infrastructure
 ├── GKE
 ├── GPU
 ├── CI/CD
 └── Monitoring
```

---

# Part XI — The Rust Language (Supplementary Track)

*A standalone systems-programming track, independent of the AI curriculum.*

## Chapter 40. Rust Fundamentals & Tooling

### 40.1 Syntax & Basics

- **Rust by Example** — concise, code-first introduction: [Rust by Example](https://doc.rust-lang.org/rust-by-example/)
- **Rustlings** — small exercises where you fix broken Rust code; use alongside learning: [Rustlings](https://rustlings.rust-lang.org/)
- **Let's Get Rusty** — beginner-friendly video explanations following the Rust learning progression: [Let's Get Rusty Learning Guide](https://learn.letsgetrusty.com/)

### 40.2 Cargo & Toolchain

- **Cargo Book** — projects, dependencies, packages, builds, workspaces: [Cargo Documentation](https://doc.rust-lang.org/cargo/)
- **Rustup** — installation and toolchain management: [Rustup](https://rust-lang.github.io/rustup/)

## Chapter 41. Ownership & Data Structures

### 41.1 Ownership & Borrowing

- **Rust by Example — Ownership & Borrowing** — ownership, references, lifetimes, slices: [Rust by Example](https://doc.rust-lang.org/rust-by-example/scope.html)
- **Let's Get Rusty — Ownership/Borrowing videos** — visual explanation of Rust's most difficult beginner concepts: [Let's Get Rusty](https://learn.letsgetrusty.com/)
- **RustViz** — interactive visualization of ownership and borrowing; useful when the compiler's behavior feels unintuitive

### 41.2 Structs, Enums & Collections

- **Rust by Example** — structs, enums, pattern matching, `Vec`, `HashMap`, `String`, `Option`, `Result`: [Rust by Example](https://doc.rust-lang.org/rust-by-example/)
- **Rust Standard Library docs** — the actual APIs you'll use in projects: [Rust std Documentation](https://doc.rust-lang.org/std/)

## Chapter 42. The Type System & Functional Rust

### 42.1 Generics, Traits & Lifetimes

- **Let's Get Rusty Learning Guide** — dedicated sections for generics, traits, lifetimes, trait objects: [Let's Get Rusty](https://learn.letsgetrusty.com/)
- **Rust Reference** — precise explanations of type-system behavior: [Rust Reference](https://doc.rust-lang.org/reference/)

### 42.2 Closures, Iterators & Functional Patterns

- **Rust by Example — Functional features** — closures, iterators, higher-order functions: [Rust by Example](https://doc.rust-lang.org/rust-by-example/fn/closures.html)
- **Jon Gjengset / Crust of Rust** — deeper technical videos on *why* Rust APIs are designed the way they are

## Chapter 43. Idiomatic Rust & Testing

### 43.1 Idiomatic Rust

- **Clippy** — lints and recommendations for idiomatic Rust: [Clippy](https://doc.rust-lang.org/clippy/)
- **Rust API Guidelines** — conventions for designing Rust libraries and APIs: [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/)
- **Let's Get Rusty** — common Rust patterns and mistakes: [Let's Get Rusty](https://learn.letsgetrusty.com/)

### 43.2 Testing & Project Quality

- **Rust by Example — Testing** — unit and integration testing: [Rust by Example Testing](https://doc.rust-lang.org/rust-by-example/testing.html)
- **Rustlings** — reinforce compiler-driven development: [Rustlings](https://rustlings.rust-lang.org/)

## Chapter 44. Concurrency & Async Rust

### 44.1 Threads & Concurrency

- **Let's Get Rusty — Concurrency** — threads, channels, `Arc`, `Mutex`, `Send`, `Sync`: [Let's Get Rusty](https://learn.letsgetrusty.com/)
- **Rust by Example — Concurrency** — compact examples of concurrency primitives: [Rust by Example Concurrency](https://doc.rust-lang.org/rust-by-example/std_misc/threads.html)

### 44.2 Async Rust & Tokio

- **Tokio Tutorial** — tasks, channels, networking, I/O, synchronization: [Tokio Tutorial](https://tokio.rs/tokio/tutorial)
- **Tokio Mini-Redis** — practical project for learning async Rust through a real application: [Mini-Redis Tutorial](https://tokio.rs/tokio/tutorial/setup)
- **Jon Gjengset** — deep technical streams on async Rust, Tokio, and ecosystem internals: Jon Gjengset on YouTube

## Chapter 45. Backend Development in Rust

### 45.1 HTTP & Backend

- **Axum** — routing, extractors, state, middleware, handlers: [Axum](https://docs.rs/axum/latest/axum/)
- **Jeremy Chone** — practical Rust backend/API videos for production-style applications
- **Let's Get Rusty — API & Microservices projects** — project-oriented backend practice: [Let's Get Rusty Projects](https://learn.letsgetrusty.com/)

### 45.2 Serde, SQLx & PostgreSQL

- **Serde** — serialization/deserialization and JSON: [Serde](https://serde.rs/)
- **SQLx** — async SQL and compile-time checked queries: [SQLx](https://docs.rs/sqlx/latest/sqlx/)
- **Rust backend examples** — study real implementations rather than only tutorials

## Chapter 46. Advanced Rust & Performance

### 46.1 Unsafe Rust, Macros & Low-Level Programming

- **The Rustonomicon** — unsafe Rust, raw pointers, FFI, memory layout: [The Rustonomicon](https://doc.rust-lang.org/nomicon/)
- **Let's Get Rusty — Unsafe Rust & FFI** — raw pointers, unsafe functions, FFI: [Unsafe Rust & FFI](https://learn.letsgetrusty.com/)
- **Rust Reference — Macros & language semantics**: [Rust Reference](https://doc.rust-lang.org/reference/)

### 46.2 Performance & Systems

- **Jon Gjengset — Crust of Rust** — from "I can use Rust" to understanding how real Rust libraries work
- **fasterthanlime** — strong Rust systems content and deep technical articles: [fasterthanlime](https://fasterthanli.me/)
- **Criterion.rs** — practical benchmarking: [Criterion.rs](https://bheisler.github.io/criterion.rs/book/)

---

# Appendix A — The Topic Study Template

For **every single topic** in this curriculum, create a note with these sections:

```text
# Topic: <name>

## 1. Definition          — What is it?
## 2. Problem             — Why does it exist?
## 3. Mental Model        — How should I think about it?
## 4. Architecture        — What components are involved?
## 5. Use Cases           — When should I use it?
## 6. Trade-offs          — When should I NOT use it?
## 7. Mathematics         — Is there mathematical theory behind it?
## 8. Implementation      — Build a minimal version.
## 9. Production Implementation — How is it actually used?
## 10. Failure Modes      — What can go wrong?
## 11. Cost               — What does it cost?
## 12. Alternatives       — What else could solve this?
## 13. Documentation      — Official documentation.
## 14. Sources            — Courses / papers / articles.
## 15. What I Built       — GitHub repository / experiment.
## 16. Questions          — Things I still don't understand.
```

The last section is particularly valuable.

# Appendix B — Suggested Study Plan

Do **not** study in the order MLOps → LLM → fundamentals. Instead:

| Stage | Focus | Duration | Chapters |
| --- | --- | --- | --- |
| 0 | Engineering foundation: Linux, Git, Python, NumPy, PyTorch basics, Docker, SQL | 2–3 weeks | 1, 17 |
| 1 | Mathematics + classical ML: linear algebra, calculus, probability, statistics, optimization, evaluation | 4–6 weeks | 2–3 |
| 2 | Deep learning: neural networks, backprop, CNN, RNN, LSTM, attention, Transformers, GNN, generative models — use **Karpathy + MIT 6.S191 + D2L** as the core combination | 6–8 weeks | 4–6 |
| 3 | NLP + LLM: tokenization, embeddings, BERT/GPT, prompting, RAG, fine-tuning, LoRA, quantization, serving | 4–6 weeks | 7–11 |
| 4 | Agent engineering: tool calling, structured outputs, memory, planning, ReAct, LangChain/LangGraph, MCP, multi-agent, evaluation, observability — use **HF Agents Course + LangChain Academy** | 3–4 weeks | 12–15 |
| 5 | MLOps / cloud: Docker, Kubernetes, GCP, GKE, BigQuery, Pub/Sub, IAM, CI/CD, MLflow, registry, pipelines, monitoring, GPU infrastructure — anchored by the **Google Cloud MLOps specialization** | 6–8 weeks | 17–22 |
| 6 | AI system design: distributed systems, databases, caching, queues, scalability, reliability, security, observability, cost, AI architecture | 4–6 weeks | 16, 23–31 |

Parts VIII–X (low-level engineering, research, capstone) and the Rust track run alongside or after these stages as depth allows. When seeking feedback from a senior architect, don't ask *"am I learning the right things?"* — prepare a concrete architecture and ask: *"If I had to own this system in production, what concepts am I currently missing?"*

# Appendix C — The Anchor Resource Stack

Don't take thirty courses. Choose a small number of **anchor courses** and use documentation and papers around them.

| Area | Main resource | Why |
| --- | --- | --- |
| Math + DL | [Dive into Deep Learning](https://d2l.ai) | Math + concepts + executable code |
| Neural networks | [Karpathy — Zero to Hero](https://karpathy.ai/zero-to-hero.html) | Extremely good from-scratch understanding |
| Deep learning | [MIT 6.S191](http://introtodeeplearning.com) | Strong overall DL foundation |
| Computer vision | [Stanford CS231n](https://cs231n.stanford.edu) | Theory + implementation |
| NLP | [Stanford CS224N](http://web.stanford.edu/class/cs224n/) | NLP + attention + Transformers |
| LLM internals | [Stanford CS336](https://cs336.stanford.edu/) | Language modeling from scratch |
| MLOps | [Google Cloud MLOps](https://www.coursera.org/specializations/machine-learning-operations-mlops-on-google-cloud) | Directly relevant to GCP |
| Agents | [Hugging Face Agents Course](https://huggingface.co/learn/agents-course) | Fundamentals + frameworks |
| Agent engineering | [LangChain Academy](https://academy.langchain.com/) | Production agents + evals |
| GCP | [Google Cloud Skills Boost](https://www.cloudskillsboost.google/) | Hands-on cloud labs |
| Kubernetes | [Kubernetes docs/tutorials](https://kubernetes.io/docs/tutorials/) | Best source for actual Kubernetes |
| LLM ecosystem | [Hugging Face Learn](https://huggingface.co/learn) | Transformers, models, fine-tuning |
| LLMOps & focused topics | [DeepLearning.AI Courses](https://www.deeplearning.ai/courses/) | Large library of focused LLM/MLOps courses — a supplementary library, not something to follow linearly |
| System design | [ByteByteGo](https://bytebytego.com/) + [System Design Primer](https://github.com/donnemartin/system-design-primer) | Visual explanations + free comprehensive reference |
