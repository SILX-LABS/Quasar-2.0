# Quasar SN24 — Distillation Protocol

Knowledge transfer from a centralized teacher model to the distributed Quasar network via miner-executed training steps.

---

## Overview

The SN24 distillation protocol defines how a frozen teacher model (GLM, QWEN) transfers learned probability distributions to the student model (Quasar), executed across decentralized miners. Rather than transmitting full softmax distributions — which would impose prohibitive bandwidth costs across a vocabulary of tens to hundreds of thousands of tokens — the protocol uses top-k logit compression, retaining only the most informative probability mass per token position.

The protocol is designed around three core constraints:

- Computational efficiency — miners train on compressed targets; validators replay without teacher re-inference
- Verification feasibility — all computations are deterministic and reproducible within hardware tolerance bounds
- Training effectiveness — top-k compression captures most useful teacher signal (empirically validated at k = 16–128)

In practice, the real challenge is not just distilling a teacher into a student. The harder problem is making that transfer work across decentralized miners where bandwidth is limited, step times are uneven, and validators still need to verify the result without repeating the full teacher workload.

SN24 is built to solve that systems problem directly: compress the teacher signal enough to transmit efficiently, preserve enough structure to train effectively, and make every miner step deterministic enough that validators can replay it with bounded cost.

---

## Batch Preparation

The coordinator prepares training batches by sampling sequences from the pretraining corpus according to the current curriculum strategy. The batch preparation pipeline tokenizes raw text using the designated tokenizer version, applies sequence packing or padding, then assigns a unique batch identifier and computes a cryptographic hash of the token tensor.

Batch identifiers follow a sequential numbering scheme that prevents reuse and allows validators to detect missing or duplicate batches. The cryptographic hash uses a collision-resistant function applied to the concatenation of all token indices. Any modification to the token sequence, even a single token, produces a different hash and invalidates the receipt signature.

Receipts include tokenizer and dataset version numbers so validators can verify miners used the correct configuration. Mismatches trigger automatic rejection.

---

## Teacher Inference

After batch preparation, the teacher model performs forward inference on the token batch to generate probability distributions over the vocabulary for each token position. The teacher model architecture and parameters are frozen during distillation. Updating teacher parameters mid-training would invalidate previous outputs and make historical validation impossible.

Teacher inference is deterministic given the same input batch and model checkpoint, but numerical precision differences between hardware configurations may produce small variations in logit values. The protocol accounts for this by specifying a canonical inference configuration including floating-point precision, attention implementation, and optimization flags. Validators replicate this configuration during verification.

---

## Top-k Compression

Raw logits from the teacher forward pass contain the full vocabulary distribution. Transmitting full distributions creates prohibitive bandwidth and storage costs. The top-k compression strategy retains only the k highest-probability tokens and their associated log-probabilities for each position.

The compression process:

1. Apply softmax to convert unnormalized logits into probabilities
2. Sort the vocabulary by probability for each position
3. Select the top k tokens with highest probability
4. Store selected token indices and their log-probabilities

The remaining vocabulary mass is implicitly assigned to a background distribution that receives no explicit gradient signal during distillation.

Empirical analysis suggests that k values between 16 and 128 capture most of the useful teacher information for language modeling tasks, with diminishing returns for larger k. The receipt includes the k value used for each batch so miners and validators can correctly reconstruct the teacher distribution.

### Temperature Scaling

The teacher distribution can be sharpened or softened using a temperature parameter applied before top-k selection. Temperature scaling divides the teacher logits by a temperature value before applying softmax. Lower temperatures emphasize the teacher's top predictions; higher temperatures provide more signal about the relative ranking of lower-probability tokens. Temperature settings appear in the receipt so miners and validators apply identical scaling.

---

## Miner Training Procedure

Miners receive the token batch, top-k teacher targets, and signed receipt from the coordinator. The miner loads the Quasar model checkpoint specified in the receipt, positions the token batch in GPU memory, then performs a forward pass to generate student logits for each token position.

The distillation loss reconstructs a sparse probability distribution from the top-k targets. For each token position, the miner creates a target distribution that assigns the teacher's probabilities to the top-k tokens and zero probability to all other tokens. The student logits are converted to log-probabilities via log-softmax, then the Kullback-Leibler divergence between the student log-distribution and the teacher target distribution is computed.

For a token position with teacher top-k tokens T and teacher probabilities P, the distillation loss is:

```
L_distill = Σ_{t ∈ T} P(t) · [log P(t) − log Q(t)]
```

Tokens outside T contribute zero to the loss since their teacher probability is zero in the compressed distribution.

The miner may also compute a standard next-token prediction loss on the same batch if the protocol specifies mixed-objective training. The relative weighting between distillation and next-token loss is a hyperparameter specified in the training configuration.

After computing the forward pass and loss, the miner executes the backward pass to compute gradients, then applies the optimizer step to update model parameters. The protocol specifies the optimizer type, learning rate schedule, and any other hyperparameters necessary to reproduce the training step during validation.

### Gradient Accumulation

For large batches that exceed miner GPU memory capacity, the protocol supports gradient accumulation over multiple micro-batches. The miner splits the full batch into smaller chunks, performs forward and backward passes on each chunk while accumulating gradients, then applies the optimizer step using the accumulated gradients.

Validators verify gradient accumulation by replaying the same micro-batch splitting strategy. The receipt specifies the accumulation steps or micro-batch size so validators can reproduce the exact computation.

---

## MoE Distillation Protocol

### Problem

Standard decentralized MoE training is constrained less by raw compute than by distributed systems overhead. Each token activates a different subset of experts, so performance depends on cross-host routing, all-to-all transfers, expert hot spots, and the slowest miner participating in the step. In heterogeneous or unstable environments, network jitter, retries, and load imbalance can dominate wall-clock time and introduce gradient instability.

Quasar focuses on reducing sensitivity to these bottlenecks. The goal is not to anchor MoE distillation to a fixed step time, but to make training more predictable, more gradient stable, and easier to verify across miners with uneven latency and throughput.

```mermaid
flowchart LR
    subgraph Standard ["Standard MoE Decentralized Training"]
        direction TB
        S1[Cross-host Expert Routing] --> S2[Stragglers & Load Imbalance]
        S1 --> S3[Network Jitter, Retries & Step Slowdowns]
    end

    subgraph Quasar ["Quasar MoE Distillation"]
        direction TB
        Q1[Cached Routing, Adaptive Top-k & Deterministic Replay] --> Q2[More Stable Gradients]
        Q1 --> Q3[Lower Step-Time Variance]
    end
    
    Standard ==>|SN24 Protocol Evolution| Quasar
```

Quasar SN24 targets MoE distillation steps that are bounded more by useful compute and less by cross-host coordination overhead.

At a high level, success means four things: lower step-time variance across miners, less bandwidth wasted on router and teacher replay work, more stable gradients under uneven hosting conditions, and validation that remains practical at network scale.

### What We Solve

**Expert routing overhead.** In a standard MoE forward pass, the router assigns each token to one or more experts, but the teacher must evaluate all expert candidates before routing decisions are finalized. SN24 precomputes and caches routing decisions at the coordinator during teacher inference, transmitting expert assignments alongside top-k targets. Miners replay the same routing paths rather than recomputing them, eliminating router evaluation cost from the miner-side training step.

**Sparse distribution compression.** MoE teacher distributions are often more multimodal than dense model distributions — probability mass spreads across tokens associated with different expert specializations. A fixed k value may undersample this structure. SN24 applies per-position adaptive k selection during MoE teacher inference, allocating higher k to positions with high teacher entropy (where expert disagreement is high) and lower k elsewhere. This keeps total transmission cost bounded while preserving more of the informative signal from sparse expert mixtures.

**Validation replay cost.** Validators cannot afford to run the full MoE teacher forward pass during verification. Because routing assignments are transmitted in the signed receipt, validators replay miner computations using the precomputed routing paths rather than re-running the router. Combined with top-k targets, this makes validator replay cost equivalent to a dense model of the same active parameter count per token, not the full MoE parameter count.

### Operational Targets

| Concern | Standard decentralized MoE | SN24 objective |
|------|----------|-------------|
| Primary bottleneck | Slowest expert host, routing imbalance, and cross-host communication | Bound coordination overhead and reduce sensitivity to stragglers |
| Routing | Dynamic routing work repeated during training and validation | Cached routing paths transmitted in the receipt |
| Validation | Expensive replay if the router must be re-executed | Deterministic replay without teacher re-inference |

These gains come from cached routing, adaptive k compression, and validator-side replay using transmitted routing paths rather than teacher re-inference.

---

## Quasar Preview

This is the model we will be training: a **3B parameter model** with **1B active parameters**.

Our architecture utilizes **Quasar Attention**, which consists of a powerful hybrid of **Linear Attention** alongside **Latent Memory** to efficiently process sequence data at scale.

This protocol matters especially for this model shape: a sparse architecture with large context and routed experts benefits disproportionately from reducing coordination overhead, preserving sparse teacher signal, and keeping validator replay tractable.

**Configuration Detail:** The model is pretrained on a massive **5M context window**.

### Model Configuration (`moe-3b`)

```json
{
  "vocab_size": 248320,
  "d_model": 1536,
  "n_layers": 24,
  "n_heads": 12,
  "d_ff": 4096,
  "dropout": 0.0,
  "num_shared_experts": 1,
  "num_routed_experts": 64,
  "top_k": 4,
  "shared_expert_size": 3072,
  "routed_expert_size": 256,
  "dense_input_layers": 4,
  "sharded_save": true,
  "quasar_layers": 4,
  "gated_layers": 2
}
```

---

## Verification and Determinism

The distillation protocol is designed to make validator verification feasible within reasonable computational budgets. Validators retrieve the same top-k targets that miners received, load the same model checkpoint, and execute identical forward and backward passes to reproduce the training step.

Any source of randomness in the training procedure must be controlled through seeding specified in the receipt. Dropout must operate with a fixed random seed so that miner and validator dropout masks match. Without determinism, validators cannot expect to reproduce miner results and verification becomes impossible.

The tolerance bounds for validation account for numerical differences that arise from hardware and software variations despite deterministic seeding. Validator-computed losses must match miner-reported losses within a relative error of 0.1% to 1%, tight enough to catch fraudulent behavior but loose enough to accommodate legitimate numerical variation.

---

## Loss Reporting and Metrics

After completing the training step, the miner reports the following metrics for validator verification:

- Batch-averaged distillation loss (mean KL divergence across all token positions)
- Per-sample losses for each sequence in the batch
- Average student entropy
- Average teacher entropy of the top-k distribution
- Gradient L2 norm
- Maximum absolute gradient value
- Forward pass duration, backward pass duration, optimizer step duration
- Total wall-clock time and tokens-per-second throughput

---

## Protocol Evolution

Protocol updates are versioned and announced in advance. The receipt version field allows the network to support multiple protocol versions simultaneously during transition periods.

Planned enhancements include adaptive k selection based on teacher entropy, mixed-precision training with specific precision requirements for verification, expert-specific distillation targets for MoE architectures, and multi-teacher distillation where miners train against multiple teacher models simultaneously.

---

*Quasar SN24 — Internal Technical Reference*
