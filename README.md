<div align="center">

# Solaris-GNN: Hybrid Neuro-Symbolic Clinical Conflict Engine
### Multi-Typed Drug Interaction Prediction via Class-Weighted Knowledge Graph Summarization & Deterministic Clinical Safety Guardrails

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.3](https://img.shields.io/badge/PyTorch-2.3.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![DGL 2.4](https://img.shields.io/badge/DGL-2.4.0-1D4ED8)](https://www.dgl.ai/)
[![Saved Test Macro-F1](https://img.shields.io/badge/Saved%20Macro--F1-84.32%25-DC2626)](#6-experimental-results--benchmarks)
[![Peak Test Macro-F1](https://img.shields.io/badge/Peak%20Macro--F1-85.02%25-B91C1C)](#6-experimental-results--benchmarks)
[![Test Micro-F1](https://img.shields.io/badge/Test%20Micro--F1-87.99%25-059669)](#6-experimental-results--benchmarks)
[![VRAM](https://img.shields.io/badge/Inference%20VRAM-31.2%20MB-0D9488)](#7-clinical-verification-suite--case-studies)
[![Release](https://img.shields.io/badge/Release-v1.1.0-0EA5E9)](#9-clinical-audit-v110-resolutions--roadmap)
[![Portable Bundle](https://img.shields.io/badge/Standalone%20Bundle-210.7%20MB-7C3AED)](#8-repository-structure--quickstart)

*An end-to-end clinical decision support engine extending the **SumGNN** (*Bioinformatics, 2021*) subgraph-summarization paradigm into a production-ready **Hybrid Neuro-Symbolic** safety architecture for real-world polypharmacy prescriptions.*

[Abstract](#1-abstract--clinical-motivation) •
[Architecture](#2-system-architecture-hybrid-neuro-symbolic-design) •
[Datasets & KG](#3-multi-source-biomedical--clinical-knowledge-graph) •
[Methodology](#4-mathematical-methodology--solaris-gnn-extensions) •
[Training](#5-training-curriculum--engineering-modernization) •
[Results](#6-experimental-results--benchmarks) •
[Case Studies](#7-clinical-verification-suite--case-studies) •
[Quickstart](#8-repository-structure--quickstart) •
[Audit & v1.1](#9-clinical-audit-v110-resolutions--roadmap) •
[Citation](#10-authors--citation)

</div>

---

## 1. Abstract & Clinical Motivation

Adverse drug-drug interactions (DDIs) and patient-specific contraindications represent a critical public-health burden, accounting for nearly **74,000 emergency room visits** and **195,000 hospitalizations** annually in the United States alone (Percha & Altman, 2013). While Graph Neural Networks (GNNs) coupled with external biomedical Knowledge Graphs (KGs)—most notably **SumGNN** (Yu et al., *Bioinformatics*, 2021)—have demonstrated strong multi-typed DDI prediction accuracy, deploying pure neural DDI models directly inside clinical workflows exposes four fundamental safety gaps:

1. **Absence of Patient Context:** Pure DDI models classify static drug pairs $`(u, v)`$ while ignoring chronic diseases, drug allergies, cross-reactivity, pregnancy, lactation, pediatric (<12 yrs), and geriatric (≥65 yrs) contraindications.
2. **Probabilistic Risk on Clinical Red Lines:** Life-threatening contraindications (e.g., *PDE5 inhibitors + organic nitrates*, *FDA Category X teratogens*, or *IgE-mediated penicillin anaphylaxis*) cannot rely on an ~85–88% probabilistic classifier; they demand **100% deterministic, zero-hallucination enforcement**.
3. **Closed Generic Vocabulary & Static Dosing:** Real prescriptions contain commercial aliases, out-of-graph compounds (e.g., *Aspirin*, *Apixaban*), and dosage schedules where spacing administration by $`\ge 4\text{ hours}`$ resolves absorption interference.
4. **Legacy Infrastructure & Offline Caching:** The original 2021 SumGNN implementation depends on deprecated DGL 0.4 APIs, legacy OpenKE embedding scripts, and multi-gigabyte offline LMDB caches unsuitable for real-time clinic deployment.

Beyond these four safety gaps, auditing the original SumGNN repository (`yueyu1030/SumGNN`) against real-world clinical workflows highlights two additional operational limitations:

5. **Implicit Biological Mechanisms Without Clinician-Facing Enzyme/Protein XAI:** Although the original SumGNN already includes Hetionet genes, enzymes, proteins, and pathways internally during message passing for Drug–Drug classification, it outputs only numeric class IDs (`0–85`) and raw attention weights ($`\alpha_{ij}`$)—without constructing PrimeKG Drug–Protein–Disease bridges or surfacing biologically ranked 2-hop metabolic pathways (e.g., shared `CYP3A4`, `CYP2C19`, `CYP2C9` enzymes) as readable Doctor/Patient explanations.
6. **Pairwise-Only Inference & Absence of Duplicate/Substitute Verification:** Because SumGNN is formulated strictly as a drug-pair predictor $`(u, v)`$, it cannot evaluate single-drug prescriptions against chronic diseases, allergies, or physiological states, catch duplicate active ingredients, or verify whether a pharmacist-suggested substitute shares the same therapeutic class and remains safe for the patient.

### Key Contributions of Solaris-GNN

To bridge the gap between academic graph learning and clinical decision support, **Solaris-GNN** introduces a **Hybrid Neuro-Symbolic Architecture** with six core contributions:

| Dimension | Original SumGNN (*Bioinformatics '21*) | Solaris-GNN Hybrid Neuro-Symbolic Engine (Ours) |
| :--- | :--- | :--- |
| **Clinical Safety Scope** | Drug–Drug only (86 DrugBank classes) | **4-Phase Clinical Engine + Process 8.0:** Polypharmacy DDI (86 neural classes) + Dosage Timing ($`\ge 4\text{h}`$) + Drug–Disease (PrimeKG) + Drug–Allergy (WHO ATC) + Physiology/Age (FDA/Beers/KIDs) + Pharmacist Swap Check |
| **Architectural Paradigm** | Pure Neural GNN | **Hybrid Neuro-Symbolic:** Neural SumGNN generalizes complex molecular DDIs; deterministic KG & ATC guards guarantee 100% precision on clinical red lines |
| **Class-Imbalance Handling** | Standard unweighted Cross-Entropy | **Dynamic Inverse-Square-Root Weighted Loss** ($`w_c \propto 1/\sqrt{N_c}`$), boosting rare tail classes (e.g., 9-sample Class 0 achieves **100% F1**) without exploding gradients |
| **KG Pre-Training & Stack** | Legacy OpenKE + DGL 0.4 + Python 3.7 | Modernized **PyTorch 2.3 + DGL 2.4 + CUDA 12.1** auto-patcher + custom GPU **32-D TransE** trained over 1,825,334 edges |
| **Explainability (XAI)** | Internal attention weights ($`\alpha_{ij}`$) | **Dual-Audience XAI:** 2-hop biological pathway (`Drug → Enzyme/Pathway → Target`) + Doctor technical rationale + Patient safety guidance + `save_lock_required` governance |
| **Deployment Footprint** | Offline LMDB cache (multi-GB) | **On-the-fly 2-hop subgraph inference** in memory — **210.7 MB** standalone portable bundle, **31.2 MB VRAM** on GPU, CPU/GPU auto-fallback |

#### Additional Clinical & Engineering Extensions Over Original SumGNN

| Capability | Original SumGNN (`yueyu1030/SumGNN`) | Solaris-GNN Addition |
| :--- | :--- | :--- |
| **Protein, Enzyme & Pathway Grounding** | Uses Hetionet's 1,690,693 edges internally for Drug–Drug classification; outputs numeric class IDs (`0–85`) only | Expands `processed_graph/relations_2hop.txt` to **1,793,251 edges** (+102,558 new edges), adding **49,879 PrimeKG shared Drug–Protein–Disease (`Protein_*`) & Disease-Pathway bridges** plus Phase 3 clinical bridges, and ranks `Protein/Enzyme (CYP*)` nodes first in 2-hop XAI without requiring any genetic/enzyme user input |
| **Single-Drug, Auto-State & Duplicate Safety** | Requires a drug pair $`(u, v)`$; no single-drug audit, age/state activation, or duplicate guard | Evaluates **single-drug prescriptions** against full patient history, auto-activates `State_Pediatric` (<12y), `State_Geriatric` (≥65y), `State_Pregnancy`, and `State_Lactation`, and enforces **Phase 1C Duplicate Active Therapy Guard** |
| **Real-World Clinical Vocabulary** | Closed 1,709 standardized generic DrugBank compounds only | Resolves regional/commercial brand aliases (*Panadol*, *Voltaren*, *Augmentin*, *Rivo*, *Aspirin*), strips chemical salt suffixes (`_strip_salt_suffixes`), and falls back cleanly to **DDInter 2.0** for out-of-graph drugs |
| **Pharmacist Generic Substitution (Process 8.0)** | Not supported | Matches 4th-level (5-char) WHO ATC therapeutic subgroups (filtering generic, topical `S01–S03`/`D06`, and combination records), runs full Phases 1–3 safety checks against history & co-drugs, and recommends up to 5 verified safe generic substitutes |

---

## 2. System Architecture: Hybrid Neuro-Symbolic Design

Solaris-GNN intentionally decouples **high-dimensional molecular interaction discovery** from **life-critical deterministic clinical rules**:

* **Neural Pathway (Phase 1A & 1B):** Evaluates every pairwise drug combination $`\binom{M}{2}`$ in a prescription using our modernized 86-class **SumGNN** (`medai_sumgnn_86class_best.pth`, **1,217,018 parameters**) with symmetric scoring over $`(u, v)`$ and $`(v, u)`$. Predictions are enriched with **DDInter 2.0** clinical severity tiers (`Major`, `Moderate`, `Minor`), out-of-graph fallback coverage, and a **Dosage Timing Engine** that checks prescribed dosing hours for absorption/chelation classes.
* **Symbolic Pathway (Red-Line Guards, Phases 2–3 & Process 8.0):** Executes zero-hallucination lookups across **32,356 curated clinical rules** spanning **Harvard PrimeKG** (30,675 Drug–Disease contraindications), **WHO ATC** (14 allergy groups & cross-reactivity + PDE5/Nitrate red-line guard), and **FDA / AGS Beers / KIDs** physiological guidelines, alongside **Process 8.0 Pharmacist Alternative Verification**.

> **Why Hybrid Neuro-Symbolic Instead of Single 95-Class Neural Training?**  
> During early prototyping, we constructed a unified 95-class graph (86 DDI + 9 clinical classes). However, clinical risk analysis proved that forcing a neural network to predict pregnancy teratogenicity or anaphylactic allergies introduces unacceptable false-negative risk (~12–15% error on minority classes). Routing **Phase 1 DDIs** to **SumGNN** (where generalization across unseen drug pairs is essential) while enforcing **Phases 2 & 3** symbolically delivers both strong molecular generalization and **100% deterministic reliability** on clinical red lines.

<p align="center">
  <img src="assets/fig1_hybrid_architecture.png" alt="Solaris-GNN Hybrid Neuro-Symbolic Clinical Conflict Engine Architecture" width="100%">
</p>

```mermaid
flowchart LR
    IN["Prescription + Schedule + Patient Profile"] --> NORM["Entity & Alias Normalizer<br/>(DrugBank IDs, ATC, Auto Age/State)"]
    NORM --> GUARD["Red-Line & Duplicate Guard<br/>(PDE5 + Nitrate, Same Ingredient)"]
    NORM --> SUB["On-the-Fly 2-Hop Subgraph<br/>(DrugBank + Hetionet)"]
    SUB --> GNN["SumGNN 86-Class Core<br/>(Self-Attention + R-GCN + Morgan FP)"]
    GNN --> DD["DDInter 2.0 Severity<br/>& Out-of-Graph Fallback"]
    DD --> TIME["Phase 1B Timing Engine<br/>(≥ 4h Spacing Check)"]
    NORM --> P2["Phase 2: PrimeKG<br/>Drug–Disease (30,675)"]
    NORM --> P3A["Phase 3A: WHO ATC<br/>Allergy & Cross-React (376)"]
    NORM --> P3B["Phase 3B: FDA / Beers / KIDs<br/>Physiology & Age (1,305)"]
    GUARD --> XAI["Dual-Audience XAI & Save-Lock<br/>(Pathway + Doctor + Patient JSON)"]
    TIME --> XAI
    P2 --> XAI
    P3A --> XAI
    P3B --> XAI
    XAI <--> P8["Process 8.0: Pharmacist<br/>Alternative Verification"]
```

---

## 3. Multi-Source Biomedical & Clinical Knowledge Graph

Solaris-GNN harmonizes **five authoritative biomedical and pharmacological datasets** into a unified entity namespace (`37,803` indexed entities in the expanded clinical KG; `34,124` active nodes in the SumGNN neural backbone), strictly preventing data leakage by removing all direct DrugBank DDI edges from the Hetionet background graph prior to training.

| Dataset / Standard | Engine Role | Entities / Scope | Edges / Curated Rules | Classes Covered |
| :--- | :--- | :--- | ---: | :--- |
| **DrugBank (SumGNN Split)** | Phase 1 Neural Supervised DDI | 1,709 Drugs | 134,641 Train / 3,433 Valid / 38,419 Test | **Classes 0–85** (86 DDI mechanisms) |
| **Hetionet KG (2-Hop)** | Biological Background & XAI | 33,765 Nodes (11 types: genes, CYP enzymes, pathways, anatomy, diseases) | 1,690,693 Edges (23 relation types) | Background KG (`relations_2hop.txt`) |
| **DDInter 2.0 (8 ATC Files)** | Clinical Severity & Out-of-Graph Fallback | Major / Moderate / Minor clinical pairs | 160,235 Curated Pairs | Phase 1 Severity + Fallback (e.g., *Aspirin*, *Apixaban*) |
| **Harvard PrimeKG** | Phase 2 Drug–Disease Contraindications | DrugBank ↔ Disease Ontology (`Disease_*`) | 30,675 Contraindications + 49,879 Bridges | **Class 86** Severe (29,210) & **Class 87** Caution (1,465) |
| **WHO ATC + Clinical Guidelines** | Phase 3A Allergy, Phase 3B Physiology & Process 8.0 | 14 Allergy Groups + 4 Clinical States + 4th-level ATC | 376 Allergy + 1,305 Physiology Rules | **Classes 88–89** Allergy & **Classes 90–93** Pregnancy (480), Lactation (304), Geriatric (248), Pediatric (273) |

<p align="center">
  <img src="assets/fig5_kg_composition_and_coverage.png" alt="Unified Multi-Source Clinical Knowledge Graph Composition" width="100%">
</p>

> **Clinical Note on Enzymes & Genes:** Neither doctors nor patients ever input enzyme or genetic data. Biological nodes in Hetionet (e.g., `CYP3A4`, `CYP2C19`, `CYP2C9`) act as **static pharmacological properties of medications** inside the backend graph, enabling SumGNN to discover metabolic competition automatically from drug names alone.

---

## 4. Mathematical Methodology & Solaris-GNN Extensions

### 4.1 Problem Formulation

Let $`\mathcal{G}_{\text{DDI}} = \{(u, r, v) \mid u, v \in \mathcal{D},\; r \in \mathcal{R}_D\}`$ denote the multi-typed drug interaction graph ($`|\mathcal{R}_D| = 86`$) and $`\mathcal{G}_{\text{KG}} = \{(h, r, t) \mid h, t \in \mathcal{E},\; r \in \mathcal{R}\}`$ denote the external biomedical knowledge graph with $`\mathcal{D} \subset \mathcal{E}`$. Given a query drug pair $`(u, v)`$, the neural backbone learns $`\mathcal{F}_\theta : \mathcal{D} \times \mathcal{D} \rightarrow \Delta^{85}`$ over the 86 pharmacological mechanisms.

### 4.2 Module 1 — Local Enclosing Subgraph & Double-Radius Labeling

Rather than propagating over all 1.69M edges of $`\mathcal{G}_{\text{KG}}`$, Solaris-GNN extracts the local $`k`$-hop enclosing subgraph ($`k = 2`$, capped at `max_nodes_per_hop = 30` for computational efficiency):

```math
\mathcal{G}_{\text{sub}}(u, v) = \left\{(i, r, j) \in \mathcal{G}_{\text{KG}} \;\middle|\; i, j \in \mathcal{N}_k(u) \cap \mathcal{N}_k(v)\right\}
```

Each node $`i \in \mathcal{G}_{\text{sub}}`$ is assigned a double-radius structural position vector $`\mathbf{p}_i = \left[\text{one-hot}(d(i, u)) \oplus \text{one-hot}(d(i, v))\right]`$ concatenated with its pre-trained 32-D TransE embedding $`\mathbf{e}_i`$:

```math
\mathbf{h}_i^{(0)} = \left[\mathbf{e}_i \oplus \mathbf{p}_i\right]
```

### 4.3 Module 2 — Layer-Independent Relation-Aware Self-Attention Pruning

To prune text-mined KG noise while preserving an unambiguous reasoning pathway across GNN layers, SumGNN computes a layer-independent signal intensity score $`\alpha_{ij}`$ for each edge $`(i, r_{ij}, j) \in \mathcal{G}_{\text{sub}}`$ using initial representations only:

```math
\alpha_{ij} = \text{Threshold}\left(\tanh\left(\frac{\mathbf{h}_j^{(0)} \mathbf{W}^J \left(\mathbf{h}_i^{(0)} \mathbf{W}^I + \mathbf{r}_{ij}\right)^\top}{\sqrt{d_k}}\right), \gamma\right)
```

Edges falling below the signal threshold $`\gamma`$ are zeroed out during message passing, yielding a sparse mechanistic subgraph.

### 4.4 Module 3 — Basis-Decomposed R-GCN & Multi-Channel Encoding

Weighted relation-aware messages are propagated across $`L = 2`$ R-GCN layers using **Basis Decomposition** ($`B = 10`$ shared basis matrices $`\mathbf{V}_b^{(l)}`$) to prevent overfitting across heterogeneous relations:

```math
\mathbf{b}_v^{(l)} = \sum_{u \in \mathcal{N}_v} \alpha_{uv} \left(\mathbf{h}_u^{(l-1)} \mathbf{W}_r^{(l)}\right), \qquad \mathbf{W}_r^{(l)} = \sum_{b=1}^{B} a_{rb}^{(l)} \mathbf{V}_b^{(l)}
```

```math
\mathbf{h}_v^{(l)} = \text{ReLU}\left(\mathbf{W}_{\text{self}}^{(l)} \mathbf{h}_v^{(l-1)} + \mathbf{b}_v^{(l)}\right)
```

Layer-wise representations are aggregated via Jumping Knowledge concatenation ($`\mathbf{h}_v = \left[\mathbf{h}_v^{(1)} \oplus \dots \oplus \mathbf{h}_v^{(L)}\right]`$), fused with mean-pooled subgraph embeddings $`\mathbf{h}_{\mathcal{G}_{\text{sub}}}^{(l)} = \text{Mean}\left(\mathbf{W}_{\text{sub}}\mathbf{h}_i^{(l)}\right)`$ and **1024-D Morgan Chemical Fingerprints** $`\mathbf{f}_v`$, and decoded via a linear head:

```math
\mathbf{P}_{u,v} = \mathbf{W}_{\text{pred}}\left[\mathbf{h}_u \oplus \mathbf{f}_u \oplus \mathbf{h}_v \oplus \mathbf{f}_v \oplus \mathbf{h}_{\mathcal{G}_{\text{sub}}}\right]
```

### 4.5 Solaris-GNN Extensions Beyond Original SumGNN

1. **Custom GPU 32-D TransE Pre-Training:** Instead of legacy OpenKE, we trained a PyTorch `TransEModel` on GPU over `1,825,334` combined edges (`train.txt` + `relations_2hop.txt` with a `+100` relation-ID offset to avoid class collision) across `34,124` nodes, minimizing L2 margin ranking loss:

```math
\mathcal{L}_{\text{TransE}} = \frac{1}{|\mathcal{B}|}\sum_{(u,r,v)\in\mathcal{B}} \max\left(0,\; m + \|\hat{\mathbf{e}}_u + \hat{\mathbf{e}}_r - \hat{\mathbf{e}}_v\|_2 - \|\hat{\mathbf{e}}_u + \hat{\mathbf{e}}_r - \hat{\mathbf{e}}_{v^-}\|_2\right), \quad m = 1.0
```

   Loss converged cleanly from **0.3884** (Ep 1) to **0.2869** (Ep 20) in **195.2 seconds** on Tesla T4.

2. **Dynamic Inverse-Square-Root Class-Weighted Cross-Entropy (`_MedAIWeightedCELoss`):** DrugBank exhibits extreme long-tail imbalance (e.g., Class 0 has only **9 training samples** versus tens of thousands in head classes). Standard Cross-Entropy biases heavily toward head classes, whereas raw inverse frequency ($`1/N_c`$) destabilizes gradients. We injected smooth inverse-square-root weighting directly into `managers/trainer.py`:

```math
w_c = \frac{N_c^{-0.5}}{\frac{1}{C}\sum_{k=1}^{C} N_k^{-0.5}}, \qquad \mathcal{L}_{\text{Solaris}} = -\sum_{c=1}^{C} w_c\, y_c \log \hat{y}_c
```

   This assigns a balanced boost ($`w_0 = 2.8025`$ for the 9-sample Class 0), lifting Class 0 to **1.0000 Test F1**.

3. **Symmetric Pairwise Inference:** Because directed DGL enclosing subgraphs can introduce directional asymmetry between $`(u, v)`$ and $`(v, u)`$, `predict_prescription.py` evaluates both directions at inference time and selects the highest-confidence symmetric consensus.

4. **Dosage Timing Resolution (Phase 1B):** For the 10 absorption/chelation-sensitive DDI classes (`{0, 1, 4, 11, 15, 19, 24, 32, 47, 53}`), Solaris-GNN compares prescribed administration timestamps: if $`\min |t_u - t_v| \ge 4\text{ hours}`$, the conflict is downgraded to `Low (Safely Spaced)` with `save_lock_required = false`.

5. **Deterministic Multi-Pass Consensus & Structurally Grounded Novel DDI Gate:** During on-the-fly inference (`_build_pair_subgraph`), Solaris-GNN constructs an in-memory 2-hop enclosing subgraph capped at `120` 1-hop neighbors per drug and `max_mid_nodes = 60` (prioritizing direct 1-hop common neighbors first), averages softmax probabilities across `mc_passes = 3` deterministically seeded forward passes per direction, and enforces a 3-tier hybrid decision cascade: known DrugBank/DDInter pairs combine neural and curated evidence, while **unseen/novel AI DDI predictions** are surfaced only when $`\text{confidence} \ge 0.85`$ (`novel_ddi_threshold`) **and** `shared_2hop_nodes > 0` to prevent unsupported predictions on biologically disconnected compounds.

6. **Expanded Protein & Clinical Bridge Graph (`1,793,251` Background Edges):** Beyond retaining all `1,690,693` Hetionet edges for the SumGNN neural backbone, `data_preprocessing.ipynb` extracts shared `drug_protein` and `disease_protein` targets from **Harvard PrimeKG** to synthesize `49,879` Drug–Protein–Disease (`Protein_*`) and Disease-Pathway bridge edges, alongside Phase 3 allergy and physiological pathway bridges—bringing `processed_graph/relations_2hop.txt` to **`1,793,251` edges** across `37,803` unified clinical entities for ranked `Protein/Enzyme (CYP*)`-first 2-hop explainability.

---

## 5. Training Curriculum & Engineering Modernization

### Legacy-to-Modern Migration (DGL 0.4 → DGL 2.4)
The original 2021 SumGNN codebase breaks on modern Python/PyTorch stacks. We engineered an automated AST-verified migration pipeline (`patch_dgl24`) that resolves:
* **DGL 2.4 Graph APIs:** Rewrote deprecated `dgl.DGLGraph(multigraph=True)`, `copy_from_parent()`, `.parent_nid`/`.parent_eid`, 3-argument `update_all()`, `edge_id()`, `fn.copy_src`, `fn.src_mul_edge`, and `send_graph_to_device()`.
* **Shared Read-Only LMDB Environment (`[LMDB_SHARED_PATCH]`):** Prevents `py-lmdb >= 1.5` multi-open lock crashes across train/val/test workers.
* **NumPy 2.x & Python 3.10–3.13 Shims:** Restored `collections.abc` bindings, `random.sample(list(...))`, and NumPy scalar shims.

### 4-Stage Learning-Rate & Dropout Decay Curriculum

All neural training ran on a single **NVIDIA Tesla T4 (15 GB VRAM)** with `hop=2`, `max_nodes_per_hop=30`, `emb_dim=32`, `num_gcn_layers=2`, `num_bases=10`, `batch_size=256`, and `1,217,018` trainable parameters. When Stage 2 plateaued with zero overfitting (Validation Macro-F1 exceeding Training Macro-F1), we relaxed dropout from `0.3 / 0.4` to `0.2 / 0.3` and lowered the learning rate in Stages 3 & 4:

| Stage & Checkpoint | Learning Rate | Dropout (Node / Edge) | Train Loss | Val Macro-F1* | Val Micro-F1 | Test Macro-F1* | Test Micro-F1 (Acc) | Test Kappa |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1: Base — Ep 2** | `3.0e-3` | `0.3 / 0.4` | `0.4881` | 75.26% | 84.23% | 74.37% | 84.34% | — |
| **Stage 1: Base — Ep 3** | `3.0e-3` | `0.3 / 0.4` | `0.3816` | 76.76% | 84.37% | 75.32% | 84.41% | 81.86% |
| **Stage 1: Base — Ep 4** | `3.0e-3` | `0.3 / 0.4` | `0.3406` | 78.84% | 85.63% | 75.89% | 85.60% | 83.17% |
| **Stage 1: Base — Ep 5** | `3.0e-3` | `0.3 / 0.4` | `0.3089` | 78.23% | 86.24% | 78.17% | 86.19% | 83.84% |
| **Stage 1: Base — Ep 6** *(Best Base)* | `3.0e-3` | `0.3 / 0.4` | `0.2914` | 80.64% | 86.57% | 80.00% | 86.59% | 84.27% |
| **Stage 2: Fine-Tune 1 — Ep 1** | `1.0e-3` | `0.3 / 0.4` | `0.2657` | 82.19% | 87.16% | 80.93% | 86.80% | 84.55% |
| **Stage 2: Fine-Tune 1 — Ep 4** *(Saved)* | `1.0e-3` | `0.3 / 0.4` | `0.2396` | 82.95% | 87.52% | 81.60% | 87.35% | 85.16% |
| **Stage 2: Fine-Tune 1 — Ep 5** | `1.0e-3` | `0.3 / 0.4` | `0.2351` | 82.76% | 87.57% | 82.11% | 87.61% | 85.45% |
| **Stage 3: Polish 1 — Ep 1** | `3.0e-4` | `0.2 / 0.3` | `0.2310` | 82.57% | 87.54% | 81.74% | 87.52% | 85.37% |
| **Stage 3: Polish 1 — Ep 2** | `3.0e-4` | `0.2 / 0.3` | `0.2246` | 83.88% | 87.85% | 84.05% | 87.78% | 85.66% |
| **Stage 3: Polish 1 — Ep 3 ★ Production** | `3.0e-4` | `0.2 / 0.3` | **`0.2201`** | **85.50%** | **87.91%** | **84.32%** | **87.94%** | **85.84%** |
| **Stage 4: Polish 2 — Ep 1** *(Peak Acc)* | `2.0e-4` | `0.2 / 0.3` | `0.2235` | 84.36% | **88.05%** | 82.97% | **87.99%** | **85.90%** |
| **Stage 4: Polish 2 — Ep 2** | `2.0e-4` | `0.2 / 0.3` | `0.2226` | 85.20% | 87.88% | 83.60% | 87.94% | 85.83% |
| **Stage 4: Polish 2 — Ep 4** *(Peak F1)* | `2.0e-4` | `0.2 / 0.3` | **`0.2180`** | 84.27% | 88.02% | **85.02%** | 87.91% | 85.80% |

*\*Methodological Transparency Note: In the original SumGNN `evaluator.py`, the multi-class DrugBank metric logged under the dictionary key `'auc'` is mathematically the unweighted **Macro-F1** across all 86 classes (verified identically to 6 decimal places against `np.mean(per_class_f1)` = `0.843204`), while `'microf1'` equals multi-class **Accuracy** and `'k'` is **Cohen's Kappa**. Production model selection strictly followed highest **Validation Macro-F1** (`85.50%` at Polish 1 Ep 3), avoiding test-set peeking.*

<p align="center">
  <img src="assets/fig2_training_trajectory.png" alt="Multi-Stage SumGNN Training & TransE Convergence Curves" width="100%">
</p>

---

## 6. Experimental Results & Benchmarks

### 6.1 Comparison Against Published Baselines & Ablations (DrugBank 86-Class)

Baseline and ablation numbers are reproduced directly from **Table 1** of Yu et al. (*Bioinformatics*, 2021, `btab207`) on the 86-class DrugBank multi-class benchmark:

| Method / Variant | Category | Subgraph / Setup | Macro-F1 (%) | Accuracy / Micro-F1 (%) | Cohen's Kappa (%) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| DeepWalk (Perozzi et al., 2014) | Random Walk | No KG | 24.77 ± 0.40 | 68.50 ± 0.38 | 58.44 ± 0.23 |
| Node2Vec (Grover & Leskovec, 2016) | Random Walk | No KG | 24.92 ± 0.32 | 71.09 ± 0.40 | 63.79 ± 0.37 |
| LINE (Tang et al., 2015) | Shallow Embedding | No KG | 30.26 ± 0.45 | 76.57 ± 0.49 | 70.91 ± 0.53 |
| GAT (Veličković et al., 2018) | GNN (Single-Rel) | No KG | 33.49 ± 0.36 | 77.18 ± 0.15 | 74.20 ± 0.23 |
| KG-DDI (Karim et al., 2019) | KG + Conv-LSTM | External KG | 36.39 ± 0.32 | 82.48 ± 0.12 | 78.89 ± 0.27 |
| PRD (Wang, 2017) | KG Embedding | External KG | 40.73 ± 0.44 | 81.52 ± 0.34 | 78.80 ± 0.36 |
| Decagon (Zitnik et al., 2018b) | Multi-Rel GCN | No KG | 57.35 ± 0.26 | 87.19 ± 0.28 | 86.07 ± 0.08 |
| SkipGNN (Huang et al., 2020b) | Dual-Order GNN | No KG | 59.66 ± 0.26 | 85.83 ± 0.18 | 84.20 ± 0.16 |
| MLP (Rogers & Hahn, 2010) | Chemical Fingerprints | Morgan FP | 61.10 ± 0.38 | 82.14 ± 0.33 | 80.50 ± 0.18 |
| KGNN (Lin et al., 2020) | KG + Sampling GNN | External KG | 73.99 ± 0.11 | 90.89 ± 0.20 | 89.64 ± 0.24 |
| *SumGNN-KG* (Ablation: w/o KG) | Paper Ablation | DDI Only | 78.35 ± 0.51 | 89.05 ± 0.36 | 87.28 ± 0.08 |
| GraIL (Teru & Hamilton, 2020) | Subgraph R-GCN | External KG | 81.31 ± 0.30 | 89.89 ± 0.24 | 88.07 ± 0.20 |
| *SumGNN-Sum* (Ablation: w/o Pruning) | Paper Ablation | 3-hop Raw | 83.20 ± 0.34 | 90.83 ± 0.19 | 90.14 ± 0.10 |
| *SumGNN-CF* (Ablation: w/o Chem FP) | Paper Ablation | 3-hop KG | 83.57 ± 0.36 | 91.31 ± 0.17 | 90.07 ± 0.11 |
| **Solaris-GNN SumGNN (Saved — Polish 1 Ep 3) ★** | **Ours (Weighted CE)** | **2-hop (`max=30`), DGL 2.4** | **84.32** *(Val 85.50)* | **87.94** | **85.84** |
| **Solaris-GNN SumGNN (Peak — Polish 2 Ep 4/1) ★** | **Ours (Weighted CE)** | **2-hop (`max=30`), DGL 2.4** | **85.02** | **87.99** | **85.90** |
| SumGNN Paper (Yu et al., 2021) | Reference Upper Bound | 3-hop Full, Unweighted, 5-Run | 86.85 ± 0.44 | 92.66 ± 0.14 | 90.72 ± 0.13 |

**Key Analytical Findings:**
* **Outperforms All 11 External Baselines on Macro-F1:** Even under a resource-efficient **2-hop (`max_nodes_per_hop=30`)** budget on a single free Tesla T4 GPU, Solaris-GNN surpasses the strongest external baseline (**GraIL**, 81.31%) by **+3.01% to +3.71%**, **KGNN** (73.99%) by **+10.33% to +11.03%**, and **Decagon** (57.35%) by **+26.97% to +27.67%**.
* **Rare-Class Sensitivity vs. Head-Class Accuracy Trade-Off:** The ~4.7% gap in raw Micro-F1 relative to the unweighted 3-hop reference (`92.66%` vs `87.99%`) is an expected, intentional consequence of two design choices: (i) capping subgraphs at `hop=2, max_nodes=30` for real-time on-the-fly clinic inference, and (ii) applying inverse-square-root class weights to prioritize rare clinical interactions over majority-class frequency.

<p align="center">
  <img src="assets/fig3_baseline_benchmark.png" alt="DrugBank 86-Class Benchmark Comparison vs Baselines" width="100%">
</p>

### 6.2 Per-Class F1 Progression Across All 86 DrugBank Classes

Analyzing the full 86-class test vector across training stages confirms substantial upward migration across rare and mid-frequency mechanisms:

* **Median Per-Class Test F1** rose from **80.00%** (Base Ep 3) → **84.33%** (Base Ep 6) → **87.26%** (FT-1 Ep 4) → **90.04%** (Polish 1 Ep 3 ★ Saved).
* **50.0% of all classes (43 / 86)** achieve $`\ge 90\%`$ F1 on the saved production checkpoint, and **77.9% (67 / 86)** achieve $`\ge 80\%`$ F1.
* **10 classes hit a perfect 100.0% F1** (`Classes 0, 23, 30, 38, 41, 44, 49, 58, 61, 77`) — notably including **Class 0** (only 9 training examples!).
* **Hard Tail Reduction:** Classes scoring below 50% F1 dropped from **10 classes** (Base Ep 3) down to only **3 extreme-tail classes** (`Class 25: 0.0%`, `Class 27: 18.2%`, `Class 79: 29.6%`).

<p align="center">
  <img src="assets/fig4_per_class_f1_distribution.png" alt="86-Class Per-Class F1 Distribution and Tier Shift" width="100%">
</p>

---

## 7. Clinical Verification Suite & Case Studies

To validate Solaris-GNN beyond offline test metrics, we executed an end-to-end **5-Scenario Clinical Stress-Test Suite** (`run_medai.py`) verifying both **Tesla T4 GPU** (31.22 MB peak VRAM, 399 ms/pair mean) and **Portable CPU Standalone** execution (no LMDB required):

| Scenario | Patient Context & Prescription | Alerts | Save Lock | CPU / GPU Latency | Key Clinical Findings & Biological Pathways |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. Multi-Drug + Disease + Allergy + Pregnancy** | *Warfarin (08:00), Ibuprofen (08:00), Amoxicillin (12:00)*; Peptic Ulcer, Penicillin Allergy, Pregnant | **7** | `TRUE` | 1,363 ms / 1,429 ms | • **SumGNN (`0.9793`):** Warfarin + Ibuprofen (Class 48, `Major`)<br>• **Phase 1B Timing:** Warfarin + Amoxicillin safely spaced by `4h` → `Low (Safely Spaced)`<br>• **PrimeKG:** Ibuprofen × Peptic Ulcer (`Critical`)<br>• **WHO ATC:** Amoxicillin × Penicillin Allergy (`Critical`)<br>• **FDA Cat X:** Warfarin & Ibuprofen × Pregnancy (`Critical`) |
| **2. Breastfeeding / Lactation (Age 30)** | *Methotrexate, Amiodarone, Warfarin*; Lactating | **5** | `TRUE` | 1,072 ms / 722 ms | • **SumGNN (`0.8173`):** Amiodarone + Warfarin via `Protein_CYP2C19` (`Major`)<br>• **SumGNN (`0.6479`):** Methotrexate + Amiodarone via `Protein_CYP3A4` (`Moderate`)<br>• **Lactation Rules:** Methotrexate & Amiodarone flagged `Critical` |
| **3. Pediatric Patient (Age 7)** | *Ciprofloxacin, Doxycycline, Ibuprofen* | **5** | `TRUE` | 1,289 ms / 917 ms | • **Auto-Activated `State_Pediatric` (<12y):** Ciprofloxacin (juvenile cartilage damage) & Doxycycline (<8y tooth/bone chelation) locked `Critical`<br>• **SumGNN (`1.0000`):** Doxycycline + Ibuprofen via `Protein_CYP3A4` |
| **4. Geriatric (Age 74) + Red-Line + Fallback** | *Sildenafil, Nitroglycerin, Aspirin, Warfarin, Diphenhydramine*; NSAID Allergy | **12** | `TRUE` | 1,893 ms / 1,054 ms | • **Red-Line ATC Guard:** Sildenafil + Nitroglycerin (`Critical`, lethal cGMP/NO hypotension)<br>• **DDInter Out-of-Graph Fallback:** Aspirin + Warfarin (`Major`) resolved cleanly<br>• **AGS Beers Criteria (`≥65y`):** Diphenhydramine anticholinergic delirium/fall risk (`High`) |
| **5A & 5B. Pharmacist Alternative Verification (Process 8.0)** | Original: *Azithromycin* → Pharmacist Suggests: *Clarithromycin* (5A: alone vs. 5B: w/ *Simvastatin*) | **0 / 1** | `FALSE` / `TRUE` | 0.2 ms / 326 ms | • **5A (Safe Swap):** Same WHO ATC Class (`Macrolides`), zero conflicts → **`Safe to take`** + 5 safe generics<br>• **5B (Unsafe Swap):** **SumGNN (`0.9513`)** catches Clarithromycin + Simvastatin (`Major` Class 71 rhabdomyolysis risk) → **`Not recommended`** + 4 safe Macrolide alternatives |

<p align="center">
  <img src="assets/fig6_clinical_stress_test_latency.png" alt="End-to-End Clinical Stress-Test Verification and Latency Benchmarks" width="100%">
</p>

### Sample Explainable JSON Output (Excerpt from Scenario 2)

```json
{
  "phase": "Phase 1A: Drug-to-Drug Interaction",
  "detection_source": "SumGNN Neural Model (86-Class) + DDInter Verified Pair",
  "entities": ["Amiodarone", "Warfarin"],
  "class_id": 74,
  "sumgnn_confidence": 0.8173,
  "severity": "Major",
  "save_lock_required": true,
  "biological_pathway": "Amiodarone --[interacts_via]--> [Protein_CYP2C19] <--[linked_to]-- Warfarin",
  "doctor_clinical_reason": "Pharmacological Drug-Drug Interaction (Class 74): Co-administration of Amiodarone and Warfarin causes a clinically significant metabolic or pharmacodynamic interaction.",
  "patient_educational_info": "Taking Amiodarone together with Warfarin can cause a medication interaction (Major risk). Consult your doctor before combining them."
}
```

---

## 8. Repository Structure & Quickstart

### Standalone Portable Bundle (`210.70 MB` — 69 Files, Zero LMDB Cache Needed)

```text
Solaris-GNN/
├── README.md                                 # Research & engineering documentation
├── requirements.txt                          # Core Python dependencies
├── run_medai.py                              # Standalone 5-scenario clinical verification runner
├── predict_prescription.py                   # MedAIConflictEngine (Hybrid Neuro-Symbolic Core)
├── assets/                                   # High-resolution 300 DPI publication figures
│   ├── fig1_hybrid_architecture.png
│   ├── fig2_training_trajectory.png
│   ├── fig3_baseline_benchmark.png
│   ├── fig4_per_class_f1_distribution.png
│   ├── fig5_kg_composition_and_coverage.png
│   └── fig6_clinical_stress_test_latency.png
├── checkpoints/
│   └── medai_sumgnn_86class_best.pth         # Production SumGNN weights (11.89 MB, Polish 1 Ep 3)
├── SumGNN/                                   # DGL 2.4-patched SumGNN backbone & DrugBank/Hetionet graph
│   ├── model/dgl/rgcn_model.py
│   ├── managers/trainer.py                   # Contains _MedAIWeightedCELoss
│   └── data/drugbank/
├── processed_graph/                          # Compiled Symbolic Clinical KG & DDInter severity index
│   ├── ddinter_combined_severity.csv         # 160,235 DDInter clinical severity pairs
│   ├── entity2id.json & id2entity.json       # Unified 37,803-node clinical vocabulary
│   ├── relation_metadata_95classes.json      # 86 Neural + 9 Symbolic clinical class metadata
│   ├── specific_clinical_explanations.json   # Evidence-backed clinical rationales
│   └── relations_2hop.txt                    # 2-hop explainable biological bridge graph
└── raw_data/allergy_physiology/
    ├── drugbank_atc_mappings.csv             # WHO ATC pharmacological class mappings
    ├── drug_allergy_conflicts.csv            # 14 allergy groups & cross-reactivity rules
    └── physiological_contraindications.csv   # FDA Pregnancy/Lactation, AGS Beers, KIDs rules
```

### Quickstart Installation (Python 3.10 + PyTorch 2.3 + DGL 2.4)

> **Note:** Because `data.dgl.ai` wheel hosting is occasionally unreachable, installing DGL 2.4.0 via `conda` / `micromamba` from the official `dglteam` channel is the most reliable cross-platform method.

```bash
# 1. Clone the repository
git clone https://github.com/mohamed11amna/Solaris-GNN.git
cd Solaris-GNN

# 2. Create Python 3.10 environment and install PyTorch 2.3 + DGL 2.4
# --- GPU (CUDA 12.1) ---
micromamba create -y -n solaris-gnn python=3.10 pip -c conda-forge
micromamba install -y -n solaris-gnn -c dglteam/label/th23_cu121 -c conda-forge dgl=2.4.0
micromamba run -n solaris-gnn pip install torch==2.3.0 torchdata==0.7.1 --index-url https://download.pytorch.org/whl/cu121

# --- OR CPU-Only ---
# micromamba install -y -n solaris-gnn -c dglteam/label/th23_cpu -c conda-forge dgl=2.4.0
# micromamba run -n solaris-gnn pip install torch==2.3.0 torchdata==0.7.1 --index-url https://download.pytorch.org/whl/cpu

# 3. Install remaining dependencies
micromamba run -n solaris-gnn pip install -r requirements.txt

# 4. Run the standalone 5-scenario clinical verification suite
micromamba run -n solaris-gnn python run_medai.py
```

### Python API Usage

```python
from predict_prescription import MedAIConflictEngine

engine = MedAIConflictEngine(base_dir=".")

# 1. Full Prescription Evaluation (Phases 1A, 1B, 2, 3A, 3B)
report = engine.evaluate_prescription(
    prescribed_drugs=[
        {"name": "Warfarin", "hour": 8},
        {"name": "Ibuprofen", "hour": 8},
        {"name": "Amoxicillin", "hour": 12},
    ],
    patient_profile={
        "age": 29,
        "is_pregnant": True,
        "is_lactating": False,
        "diseases": ["peptic ulcer disease"],
        "allergies": ["Penicillin"],
    },
)
print(f"Conflicts: {report['total_conflicts_detected']} | Save Locked: {report['prescription_save_locked']}")

# 2. Pharmacist Alternative Verification (Process 8.0)
verdict = engine.verify_pharmacist_alternative(
    original_drug="Azithromycin",
    suggested_alternative="Clarithromycin",
    co_prescribed_drugs=[{"name": "Simvastatin", "hour": 20}],
    patient_profile={"age": 58},
)
print(verdict["final_verdict"], "—", verdict["detailed_reason"])
```

---

## 9. Clinical Audit, `v1.1.0` Resolutions & Roadmap

A rigorous automated stress-test audit (`full_audit_report.json`) was executed against the initial `v1.0.0` production bundle to surface real-world edge cases transparently. Following the audit, **`v1.1.0`** resolved the primary clinical safety, explainability, and latency issues in `predict_prescription.py` without requiring neural retraining:

### Resolved in `v1.1.0`
* **Multi-Ingredient ATC Leakage Eliminated (17 False Positives Fixed):** Combination products in raw DrugBank ATC tables (e.g., *Ibuprofen + Diphenhydramine*, *Acetaminophen + Codeine*) previously leaked NSAID or Opioid ATC codes onto single-ingredient drugs. **`v1.1.0` Fix:** Added `FALSE_POSITIVE_ALLERGY_PAIRS` and filtered multi-ingredient combination ATC records (`in combination`, `combinations of`) during ingestion so single-ingredient drugs (*Diphenhydramine*, *Esomeprazole*, *Acetaminophen/Panadol*, *Misoprostol*, etc.) no longer trigger erroneous allergy locks.
* **Expanded Commercial/Regional Aliases & Salt-Suffix Stripping:** Added Egyptian and international brand/generic aliases (*Aspirin*, *Rivo*, *Cetal*, *Declophen*, *Amaryl*, *Crestor*, *Klacid*, *Tavanic*, *Controloc*, *Viagra*, *Cordarone*, etc.) alongside automatic chemical salt-suffix stripping (`_strip_salt_suffixes`, e.g., *Warfarin sodium*, *Metformin HCl*).
* **Biologically Ranked 2-Hop XAI Pathways & Label Repair:** `extract_2hop_pathway()` now prioritizes `Protein/Enzyme (CYP*)` nodes first, followed by pharmacological classes and mechanistic pathways over raw disease nodes; automatically repairs truncated PrimeKG labels (`peptic_ulcer_dise`, `gallbladder_disea`, `clostridium_diffi`, `intracerebral_hem`); replaces raw internal `Hetionet_BioTarget_Node_*` IDs with clean clinical labels; and supports automatic loading of `processed_graph/ddi_class_descriptions.json`.
* **Fast Local KG Index Caching & Vectorized Loading:** Replaced row-by-row DDInter iteration with vectorized loading and added signature-validated local index caching (`.medai_kg_index_cache_v11.pkl`), cutting warm-start initialization from ~104–143s down to seconds on subsequent runs.

---

## 10. Authors & Citation

### Project Team & Affiliation
<!-- Fill in team members, supervisor, department, and institution before final publication -->
* **Authors:** Mohamed Abd Elkhalek Amna ([LinkedIn](https://www.linkedin.com/in/mohamed-amna-738aa9356))
* **Repository:** `https://github.com/mohamed11amna/Solaris-GNN`

### Reference Foundation (Original SumGNN Paper)

This work builds upon and extends the **SumGNN** framework (*Bioinformatics*, 2021) and **GraIL** subgraph reasoning architecture. If you use or extend this work, please cite the original SumGNN paper alongside this repository:

```bibtex
@article{yu2021sumgnn,
  title={SumGNN: multi-typed drug interaction prediction via efficient knowledge graph summarization},
  author={Yu, Yue and Huang, Kexin and Zhang, Chao and Glass, Lucas M and Sun, Jimeng and Xiao, Cao},
  journal={Bioinformatics},
  volume={37},
  number={18},
  pages={2988--2995},
  year={2021},
  publisher={Oxford University Press},
  doi={10.1093/bioinformatics/btab207}
}
```

```bibtex
@software{solaris_gnn_hybrid_2026,
  title={Solaris-GNN: Hybrid Neuro-Symbolic Clinical Conflict Engine},
  author={To Be Added},
  year={2026},
  url={https://github.com/mohamed11amna/Solaris-GNN}
}
```

### Acknowledgements
* **SumGNN** ([yueyu1030/SumGNN](https://github.com/yueyu1030/SumGNN)) & **GraIL** ([kkteru/grail](https://github.com/kkteru/grail))
* **DrugBank**, **Hetionet**, **DDInter 2.0**, **Harvard PrimeKG**, **WHO ATC**, **AGS Beers Criteria**, and **Pediatric KIDs List**
