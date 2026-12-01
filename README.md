# IndianMatter (IndianMaterialsAI)

<p align="center">
  <a href="https://github.com/khub-crystalparadigm/indianmatter"><img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub Repo" /></a>
  <a href="https://huggingface.co/SaiSubodh/indianmatter-models"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-29%20Models%20Hub-yellow?style=for-the-badge" alt="Hugging Face Models" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.2+" /></a>
  <a href="https://docs.docker.com/"><img src="https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker Compose Ready" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge" alt="License: MIT" /></a>
</p>

> **High-Throughput Materials Discovery, Generative Crystallography, & Quantum Property Screening Platform**  
> Accelerated computational synthesis, graph neural network property prediction, ionic transport screening, and thermodynamic stability verification for solid-state battery electrolytes and functional inorganic crystals.

---

### Official Repositories & Model Hub
- **GitHub Source Code:** [https://github.com/khub-crystalparadigm/indianmatter](https://github.com/khub-crystalparadigm/indianmatter)
- **Hugging Face Model Hub:** [https://huggingface.co/SaiSubodh/indianmatter-models](https://huggingface.co/SaiSubodh/indianmatter-models) (Hosts all **29 pre-trained checkpoints, GNNs, universal potentials, and ensembles** cleanly decoupled from Git)

---

## Table of Contents

1. [Executive Overview](#1-executive-overview)
2. [How Models Are Hosted & Loaded (Hugging Face Hub)](#2-how-models-are-hosted--loaded-hugging-face-hub)
3. [End-to-End System Architecture](#3-end-to-end-system-architecture)
4. [Quick Start on Any New Device (Docker — Recommended)](#4-quick-start-on-any-new-device-docker--recommended)
5. [Bare-Metal Setup on Any New Device (Windows / macOS / Linux)](#5-bare-metal-setup-on-any-new-device-windows--macos--linux)
6. [Complete Tech Stack](#6-complete-tech-stack)
7. [Project Directory Layout](#7-project-directory-layout)
8. [Core Functional Modules](#8-core-functional-modules)
9. [Physics-Informed Property Taxonomy](#9-physics-informed-property-taxonomy)
10. [REST API Route Reference](#10-rest-api-route-reference)
11. [Environment Variables Reference](#11-environment-variables-reference)
12. [Verification, Diagnostics & Troubleshooting](#12-verification-diagnostics--troubleshooting)
13. [Operational Standards & Contact](#13-operational-standards--contact)

---

## 1. Executive Overview

**IndianMatter** bridges the gap between expensive *ab initio* Density Functional Theory (DFT) simulations and high-throughput solid-state materials discovery. Instead of waiting weeks per crystal candidate, the platform provides sub-second surrogate predictions, generative CIF structure synthesis, and thermodynamic hull verification across decoupled microservices.

### Core Capabilities
- **Generative CIF Synthesis (`CrystaLLM` + `MACE-MP-0`):** Generate valid crystallographic information files (`.cif`) from plain chemical formulas (e.g., `Li7La3Zr2O12`, `Li3PS4`, Al-doped variants), enforce space-group symmetries, and perform float64 lattice relaxation.
- **Multi-Property Neural Surrogates (`CrystalFormer` + `CHGNet` + `M3GNet` + `BFSY`):** Predict bulk modulus ($K$), shear modulus ($G$), formation energy ($E_f$), electronic band gap ($E_g$), Young's modulus ($E$), fracture toughness ($K_{Ic}$), Poisson's ratio, and thermal conductivity.
- **Fast-Ion Conductivity Screening (`IonCast v5/v6`):** Stacking ensemble (LightGBM, XGBoost, CatBoost, HistGradientBoosting, ExtraTrees, PyTorch MLPs + Ridge meta-learner + residual corrector) predicting activation energy ($E_a$), Arrhenius prefactor ($\log_{10} A$), and temperature-dependent ionic conductivity ($\sigma_i$).
- **Thermodynamic Stability Grounding ($E_{\text{hull}}$):** Computes energy above the convex hull against Materials Project phase diagrams (`mp_cache/`) using `pymatgen`.
- **High-Throughput Batch Pipeline:** Asynchronous job queue supporting bulk `.cif` / `.zip` screening with live status polling and CSV/ZIP report export.
- **Federated Materials Catalog & Literature Search:** Unified exploration across Materials Project, AFLOW, OQMD, JARVIS-DFT, and the internal IndianMatter database in MongoDB, alongside scientific literature indexed via Supabase.

---

## 2. How Models Are Hosted & Loaded (Hugging Face Hub)

To keep the Git repository lightweight and portable across devices, **heavy binary weights (`.pt`, `.pth.tar`, `.model`, `.pkl`, and `MACE`/`CrystaLLM` checkpoints) are NOT stored in Git history**. Instead, all **29 verified model artifacts (~781.8 MB total)** are hosted publicly on Hugging Face Hub:

**Repository:** [https://huggingface.co/SaiSubodh/indianmatter-models](https://huggingface.co/SaiSubodh/indianmatter-models)

### Model Inventory on Hugging Face

| Model Family | Files on Hugging Face (`SaiSubodh/indianmatter-models`) | Framework / Engine | Target Physical Property |
|---|---|---|---|
| **CrystaLLM** | `crystallm/crystallm_v1_small/ckpt.pt` | PyTorch / nanoGPT | Autoregressive CIF generation from chemical formulas & space groups |
| **CrystalFormer (MP)** | `crystalformer/mp_e_form.ckpt`, `crystalformer/mp_bandgap.ckpt`, `crystalformer/mp_bulk_modulus.ckpt`, `crystalformer/mp_shear_modulus.ckpt` | PyTorch Lightning / PyG | Formation energy, band gap, bulk modulus, shear modulus |
| **CrystalFormer (JARVIS)** | `crystalformer/jarvis_ehull.ckpt`, `crystalformer/jarvis_formation_energy.ckpt`, `crystalformer/jarvis_mbj_bandgap.ckpt`, `crystalformer/jarvis_opt_bandgap.ckpt`, `crystalformer/jarvis_total_energy.ckpt` | PyTorch Lightning / PyG | JARVIS 3D-DFT $E_{\text{hull}}$, $E_f$, MBJ/OPT band gaps, total energy |
| **IonCast v5/v6 Stack** | `ioncast/v5_base_models.pkl`, `ioncast/v5_mlp_models.pkl`, `ioncast/v5_meta_model.pkl`, `ioncast/v5_model2_A.pkl`, `ioncast/v6_corrector_model.pkl`, `ioncast/v5_quantile_transformer.pkl`, `ioncast/base_cols.pkl`, `ioncast/a_cols.pkl` | Scikit-learn / LightGBM / XGBoost / CatBoost / PyTorch | Activation energy ($E_a$), Arrhenius prefactor ($\log_{10} A$), ionic conductivity ($\sigma_i$) |
| **CHGNet** | `chgnet/chgnet_model.pt`, `chgnet/chgnet_0.3.0_e29f68s314m37.pth.tar` | PyTorch / CHGNet | Universal interatomic energy, forces, stress tensor, magmom, fallback GNN |
| **M3GNet** | `m3gnet/model.json`, `m3gnet/model.pt`, `m3gnet/state.pt`, `m3gnet/matpes_2025_2/model.json`, `m3gnet/matpes_2025_2/model.pt`, `m3gnet/matpes_2025_2/state.pt` | MatGL 2.x & MatGL 4.x | PES relaxation & finite-difference elastic moduli (`MP-2021.2.8` & `MatPES-PBE-2025.2`) |
| **MACE-MP-0** | `mace/20231203mace128L1_epoch199model`, `mace/2023-12-10-mace-128-L0_energy_epoch-249.model` | MACE-Torch | Equivariant medium potential (CIF float64 relaxation) & small potential (fast screening) |
| **BFSY Pipeline** | `prediction/bfsy_pipeline.pkl` | Scikit-learn / LightGBM | Unified 21-feature CHGNet-derived Bulk/Shear/Young's/$E_f$ pipeline |

### Three Ways Models Load on a New Device

1. **Automatic On-Demand Streaming & Caching (Zero Manual Setup):**
   All Python loaders check local paths first (`/models/*`, `property_prediction_models/pretrained_models/`, `property_prediction_models/hf_weights/*`, etc.). If a checkpoint is missing on a fresh machine, the loader automatically calls `huggingface_hub.hf_hub_download()` against `HF_MODEL_REPO_ID` (`SaiSubodh/indianmatter-models` by default) and caches it under `property_prediction_models/`:
   - **IonCast Ensemble:** [`backend/model_paths.py`](backend/model_paths.py) automatically downloads all 8 IonCast `.pkl` files to `property_prediction_models/ioncast/`.
   - **CrystalFormer Checkpoints:** [`property_prediction_models/CrystalFormer/crystalformer_service.py`](property_prediction_models/CrystalFormer/crystalformer_service.py) automatically downloads the 4 MP checkpoints (`mp_e_form.ckpt`, `mp_bandgap.ckpt`, `mp_bulk_modulus.ckpt`, `mp_shear_modulus.ckpt`) to `property_prediction_models/CrystalFormer/crystalformer/` (or falls back smoothly to CHGNet neural inference on CPU machines without custom CUDA kernels).
   - **CrystaLLM & MACE-MP-0:** [`cif_generator/cif_pipeline/config.py`](cif_generator/cif_pipeline/config.py) automatically downloads `crystallm/crystallm_v1_small/ckpt.pt` and `mace/20231203mace128L1_epoch199model` into `property_prediction_models/`.

2. **One-Command Pre-Download (Recommended Before Running Offline or Benchmarking):**
   Pull the entire 29-model snapshot in one command into `property_prediction_models/hf_weights/`:
   ```bash
   pip install huggingface_hub
   python scripts/download_models_from_hf.py
   ```
   Optional flags:
   ```bash
   python scripts/download_models_from_hf.py --repo-id SaiSubodh/indianmatter-models --target-dir property_prediction_models/hf_weights
   ```

3. **Immutable Docker Model-Store Container (Zero Dependency Conflicts):**
   Use [`docker-compose.models.yml`](docker-compose.models.yml) with `FETCH_FROM_HF=true` to pull all 29 weights from Hugging Face into the `indianmatter-model-store` image and mount `/models:ro` across isolated Python runtime containers.

*(Maintainers syncing new local weights back to Hugging Face can run `python scripts/push_to_huggingface.py --only-new` with `HF_TOKEN` configured.)*

---

## 3. End-to-End System Architecture

IndianMatter separates the API gateway from heavy ML execution and UI rendering:

```mermaid
flowchart TB
    subgraph CLIENT["Frontend Client (Port 5173 — frontend/)"]
        UI["React 18 + TypeScript + Tailwind UI"]
        WEBGL["Three.js / 3Dmol Crystal Viewer"]
        SUPABASE_CLI["Research Papers Client (Supabase)"]
    end

    subgraph GATEWAY["Main API Gateway (Port 8000 — backend/)"]
        API_GW["FastAPI Gateway (backend/main.py)"]
        AUTH["JWT & OAuth2 (Google / GitHub)"]
        DB_ROUTES["Federated DBs (MP, OQMD, AFLOW, JARVIS, IndianMatter)"]
        MONGO[("MongoDB 7 (Port 27017)")]
    end

    subgraph INFERENCE["Standalone Inference Engine (Port 8001 — inference_service/)"]
        INF_API["Internal Inference API (/internal/v1/*)"]
        CF["CrystalFormer & CHGNet Pipeline"]
        ION["IonCast v5/v6 Arrhenius Stack"]
        CIF_GEN["CIF Generator (CrystaLLM + MACE-MP-0)"]
        EHULL["EHull Phase Diagram Service + mp_cache/"]
    end

    subgraph HF["Hugging Face Hub"]
        HF_REPO["SaiSubodh/indianmatter-models (29 Artifacts)"]
    end

    UI -->|REST JSON| API_GW
    UI -->|Read-only| SUPABASE_CLI
    API_GW -->|User/Catalog Data| MONGO
    API_GW -->|X-Internal-Service-Key| INF_API
    INF_API --> CF
    INF_API --> ION
    INF_API --> CIF_GEN
    CF --> EHULL
    HF_REPO -.->|Auto-stream / snapshot_download| INFERENCE
```

In addition, [`docker-compose.models.yml`](docker-compose.models.yml) provides **version-isolated inference containers** (`cif-generator` on `:8002`, `crystalformer` on `:8003`, `atomistic-surrogate` on `:8001`, backed by `model-store`) for environments where `numpy==1.26.4` (`CrystalFormer`/`CrystaLLM`) and `torch==2.5.1`/`matgl` (`CHGNet`/`M3GNet`) must remain isolated.

---

## 4. Quick Start on Any New Device (Docker — Recommended)

Docker is the fastest way to run IndianMatter on a fresh **Windows**, **macOS**, or **Linux** machine without manually managing Python 3.11 / C++ build tools / conflicting ML wheel versions.

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (with Docker Compose v2)
- [Git](https://git-scm.com/)
- A free [Materials Project API Key](https://next-gen.materialsproject.org/api) (`MP_API_KEY`) for live phase diagram / $E_{\text{hull}}$ lookups

### Step 1: Clone the Repository
```bash
git clone https://github.com/khub-crystalparadigm/indianmatter.git
cd indianmatter
```

### Step 2: Configure Environment Variables
```bash
# Linux / macOS
cp .env.example .env

# Windows PowerShell
Copy-Item .env.example .env
```
Edit `.env` and set at least:
- `MP_API_KEY=<your_materials_project_key>`
- `SESSION_SECRET=<any_random_string>`
- `N8N_ENCRYPTION_KEY=<32_char_hex_string>` (e.g. from `openssl rand -hex 16`)
- `HF_TOKEN=<optional_token>` (not required for public pulls from `SaiSubodh/indianmatter-models`, recommended to avoid anonymous rate limits)

### Step 3: Start the Core Stack (MongoDB, Inference Service, Backend Gateway, Frontend, n8n)
```bash
docker compose up -d --build
```
Check service health:
```bash
docker compose ps
```

### Step 4 (Optional): Build Version-Isolated Model Containers Directly from Hugging Face
If you do not have local model weights and want the isolated model containers (`model-store`, `cif-generator`, `crystalformer`, `atomistic-surrogate`) populated automatically from Hugging Face:
```bash
# Linux / macOS
FETCH_FROM_HF=true docker compose -f docker-compose.models.yml up -d --build

# Windows PowerShell
$env:FETCH_FROM_HF="true"; docker compose -f docker-compose.models.yml up -d --build
```
Or, if you already downloaded models locally via `python scripts/download_models_from_hf.py` or have local weights:
```bash
python scripts/stage_docker_models.py
docker compose -f docker-compose.models.yml up -d --build
```

### Step 5: Access the Platform
- **Web Application:** `http://localhost:5173`
- **Backend API Docs (Swagger):** `http://localhost:8000/docs`
- **Inference Service Docs:** `http://localhost:8001/docs`
- **n8n Workflow UI:** `http://localhost:5678`

---

## 5. Bare-Metal Setup on Any New Device (Windows / macOS / Linux)

Follow these steps to develop or run directly on host OS hardware (including **NVIDIA CUDA GPUs**, **Apple Silicon M1–M4**, or **CPU workstations**).

### Prerequisites
- **Python:** **Python 3.11.x** (Strictly recommended; avoids binary incompatibility with PyG / CatBoost / MatGL / CuPy on 3.12+).
- **Node.js:** Node.js **18.x** or **20.x** with `npm`.
- **MongoDB:** MongoDB Community Server 7.0+ running locally on `mongodb://localhost:27017/` (or MongoDB Atlas URI).
- **Build Tools (Windows only):** Visual Studio C++ Build Tools if compiling `chgnet` / `spglib` extensions from source when wheels are unavailable.

### Step 1: Clone Repository
```bash
git clone https://github.com/khub-crystalparadigm/indianmatter.git
cd indianmatter
```

### Step 2: Create Python 3.11 Environment & Install PyTorch
Using **Conda** (cross-platform) or **`venv`**:

<details open>
<summary><b>Option A: Conda (Recommended — Windows / macOS / Linux)</b></summary>

```bash
conda create -n indianmatter python=3.11 -y
conda activate indianmatter
```
</details>

<details>
<summary><b>Option B: Standard venv</b></summary>

```bash
# Linux / macOS
python3.11 -m venv .venv
source .venv/bin/activate

# Windows PowerShell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```
</details>

Install PyTorch for your device hardware:
```bash
# NVIDIA GPU (Linux / Windows with CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# macOS (Apple Silicon MPS / Intel) or CPU-only Linux / Windows
pip install torch torchvision
```

### Step 3: Install Python Backend & Inference Dependencies
```bash
pip install --upgrade pip
pip install -r backend/requirements.txt
pip install huggingface_hub
```
*(Optional for minimal inference-only installs: use `pip install -r inference_service/requirements.txt` and `pip install -r backend/requirements_main.txt`.)*

Install **CrystaLLM** (required only if generating novel CIFs via the CrystaLLM transformer):
```bash
pip install git+https://github.com/lantunes/CrystaLLM.git
```

### Step 4: Download Pre-Trained Models from Hugging Face Hub
Download all 29 checkpoints (~781.8 MB) into `property_prediction_models/hf_weights/` in one shot:
```bash
python scripts/download_models_from_hf.py
```
*(You can skip this step if you prefer on-demand automatic downloading the first time a model endpoint is triggered.)*

Verify environment, GPU, and model readiness:
```bash
python scripts/check_dependencies.py
python scripts/check_gpu.py
python scripts/check_models.py
```

### Step 5: Configure Environment Files
1. **Backend (`backend/.env`):**
   ```bash
   # Linux / macOS
   cp backend/.env.example backend/.env
   # Windows PowerShell
   Copy-Item backend\.env.example backend\.env
   ```
   Edit `backend/.env` and configure `MP_API_KEY`, `SESSION_SECRET`, `MONGO_URL` (defaults to `mongodb://localhost:27017/IndianMaterialsAI`), `INFERENCE_BASE_URL=http://127.0.0.1:8001`, and optional OAuth/HF keys.

2. **Frontend (`frontend/.env.local`):**
   ```bash
   # Linux / macOS
   cp frontend/.env.example frontend/.env.local
   # Windows PowerShell
   Copy-Item frontend\.env.example frontend\.env.local
   ```
   Ensure `VITE_API_BASE_URL=http://localhost:8000`.

### Step 6: Seed MongoDB Databases (First-Time Setup on New Device)
Ensure MongoDB is running locally, then populate the federated catalog (`Materials Project`, `OQMD`, `AFLOW`, `JARVIS`, `IndianMatter`):
```bash
python scripts/populate_all_databases_mongodb.py
```

### Step 7: Install Frontend Dependencies & Launch All 3 Services
Open **three terminal windows** in the repository root (`indianmatter/`):

**Terminal 1 — Standalone Inference Service (Port 8001):**
```bash
python -m uvicorn inference_service.main:app --host 0.0.0.0 --port 8001
```

**Terminal 2 — Main API Gateway (Port 8000):**
```bash
cd backend
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

**Terminal 3 — Frontend React App (Port 5173):**
```bash
cd frontend
npm install
npm run dev
```

Open **`http://localhost:5173`** in your browser!

---

## 6. Complete Tech Stack

### Frontend (`frontend/`)
| Layer | Technology | Purpose |
|---|---|---|
| **Framework** | React 18 + TypeScript 5 | Component-driven scientific web interface |
| **Build & Bundling** | Vite 4 | Fast HMR & production ESM bundle |
| **Styling & Motion** | Tailwind CSS 3 + Framer Motion 12 | Restrained neutral design tokens & accessible animations |
| **3D Crystallography** | Three.js + 3Dmol | Interactive WebGL unit-cell & polyhedral renderer |
| **Auth & Data** | `@react-oauth/google`, `@supabase/supabase-js` | OAuth SSO + read-only literature database client |

### Backend Gateway (`backend/`) & Inference Service (`inference_service/`)
| Layer | Technology | Purpose |
|---|---|---|
| **Web / ASGI** | FastAPI + Uvicorn + Pydantic v2 + HTTPX | API gateway (:8000) & internal ML runtime (:8001) |
| **Databases** | MongoDB (`pymongo`), PostgreSQL/SQLite (`SQLAlchemy`) | User profiles, calculation history, federated catalog |
| **Deep Learning** | PyTorch, PyTorch Lightning, `torch-geometric` | Geometric transformers (`CrystalFormer`, `CrystaLLM`) |
| **Atomistic ML** | `chgnet`, `matgl` (M3GNet), `mace-torch` (MACE-MP-0) | Interatomic potentials & float64 structure relaxation |
| **Tabular Ensembles** | LightGBM, XGBoost, CatBoost, Scikit-Learn | `IonCast v5/v6` conductivity stack & `BFSY` surrogates |
| **Crystallography** | `pymatgen`, `spglib`, `ase`, `matminer`, `mp-api`, `smact` | Symmetry, Magpie featurization, convex hull phase diagrams |

---

## 7. Project Directory Layout

```text
indianmatter/
├── frontend/                              # React 18 + Vite + Three.js Web UI (Port 5173)
│   ├── package.json                       # Frontend dependencies & Vite scripts
│   ├── Dockerfile                         # Nginx production SPA image
│   └── src/                               # Pages, components, periodic table, 3D viewer, API clients
├── backend/                               # Main FastAPI Gateway (Port 8000)
│   ├── main.py                            # App entry point, routers, lifespan health checks
│   ├── model_paths.py                     # Resolves local / Docker / Hugging Face IonCast paths
│   ├── model_service.py                   # IonCast v5/v6 loading & Magpie/CIF featurization
│   ├── predict_ionic_conductivity.py      # Unified Arrhenius evaluation runner
│   ├── api/calculator_router.py           # Unified prediction, batch job, & metric endpoints
│   ├── core/inference_client.py           # Async/sync HTTPX client calling inference_service (:8001)
│   └── routes/                            # Auth, user history, MP, OQMD, AFLOW, JARVIS, IndianMatter DB
├── inference_service/                     # Standalone ML Runtime Service (Port 8001)
│   ├── main.py                            # Uvicorn entry point & model warmup
│   ├── model_manager.py                   # Singleton lifecycle manager (CrystalFormer, IonCast, Registry)
│   ├── routers/                           # /health, /ready, and /internal/v1/* endpoints
│   └── Dockerfile                         # Standalone inference image
├── cif_generator/                         # Formula -> 3D CIF Synthesis & Relaxation Package
│   ├── cif_pipeline/                      # Orchestrator, doping, symmetry, CrystaLLM & MACE relax
│   │   └── config.py                      # Resolves CrystaLLM/MACE checkpoints & HF auto-download
│   └── webapp.py                          # Mountable FastAPI/CIF endpoints
├── property_prediction_models/            # Model Services, Adapters & Cached Weights
│   ├── CrystalFormer/                     # Space-group transformer service + derived mechanics
│   ├── prediction/                        # BFSY pipeline & EHull phase diagram service
│   ├── prediction_models/                 # Unified ModelRegistry (CHGNet, M3GNet, MACE adapters)
│   ├── Surrogative_models/                # Calibration & validation helpers
│   └── hf_weights/                        # Auto-created local cache directory for Hugging Face weights
├── docker/                                # Version-isolated model containers & model-store
├── scripts/                               # CLI tools: HF download/upload, DB seeding, health checks
├── docker-compose.yml                     # Full 5-service stack (mongo, inference, backend, frontend, n8n)
├── docker-compose.models.yml              # Version-isolated containers (:8001, :8002, :8003, model-store)
├── .env.example                           # Master environment template
└── package.json                           # Root convenience wrapper for frontend scripts
```

---

## 8. Core Functional Modules

1. **Unified Property Prediction (`/app/predict`):** Accepts either a chemical formula (auto-generating a CIF first via `cif_generator`) or a direct `.cif` file upload. Evaluates quantum, mechanical, thermodynamic, and transport descriptors with temperature-dependent Arrhenius extrapolation ($250\text{ K} - 1000\text{ K}$).
2. **High-Throughput Batch Screening (`/app/batch`):** Queues multiple `.cif` structures or `.zip` archives into background workers, tracks real-time progress, and exports consolidated CSV/ZIP packages.
3. **CIF Synthesis & Doping Studio (`/app/cif-gen`):** Builds crystal structures from stoichiometry and fractional dopant specifications with symmetry analysis and MACE relaxation.
4. **3D Crystallographic Viewer (`/app/structures`):** Interactive 3D lattice and coordination visualization.
5. **Federated Materials Explorer (`/app/materials`):** Element-filtered periodic table queries across Materials Project, AFLOW, OQMD, JARVIS, and IndianMatter DB.
6. **Literature Explorer (`/app/literature` & `/research-papers`):** Search indexed solid-state electrolyte literature backed by Supabase.

---

## 9. Physics-Informed Property Taxonomy

| Physical Class | Property | Engine | Mathematical Formulation / Notes |
|---|---|---|---|
| **Core Quantum** | Bulk Modulus ($K$) | CrystalFormer / CHGNet / M3GNet | $\log_{10} K \rightarrow \text{GPa}$ |
| **Core Quantum** | Shear Modulus ($G$) | CrystalFormer / CHGNet / M3GNet | $\log_{10} G \rightarrow \text{GPa}$ |
| **Core Quantum** | Formation Energy ($E_f$) | CrystalFormer / CHGNet | Ground-state enthalpy per atom ($\text{eV/atom}$) |
| **Core Quantum** | Band Gap ($E_g$) | CrystalFormer / CHGNet | Electronic insulator target: $E_g > 2.5\text{ eV}$ |
| **Derived Mechanics** | Young's Modulus ($E$) | Continuum Mechanics | $E = \frac{9KG}{3K + G}$ |
| **Derived Mechanics** | Fracture Toughness ($K_{Ic}$) | Mazhnik-Oganov | $K_{Ic} = \alpha \cdot V_0^{1/6} \cdot G \cdot \sqrt{K/G}$ |
| **Derived Mechanics** | Poisson's Ratio ($\nu$), Pugh Ratio ($K/G$) | Elasticity Tensor | $\nu = \frac{3K - 2G}{2(3K + G)}$ ($\nu > 0.26$, $K/G > 1.75$ ductile) |
| **Derived Transport** | Electronic Conductivity ($\sigma_e$) | Intrinsic Arrhenius | $\sigma_e = \sigma_0 \exp(-E_g / 2k_B T)$ (target $< 10^{-10}\text{ S/cm}$) |
| **Thermodynamics** | Energy Above Hull ($E_{\text{hull}}$) | `EHullService` + Pymatgen | Stable / synthesizable criterion: $E_{\text{hull}} \le 25\text{ meV/atom}$ |
| **Fast-Ion Transport** | Ionic Conductivity ($\sigma_i$), Activation Energy ($E_a$) | IonCast v5/v6 Stack | $\sigma_i(T) = \frac{A}{T} \exp(-E_a / k_B T)$ |

---

## 10. REST API Route Reference

### Health & Authentication
- `GET /health` — Backend gateway health check (:8000) and Inference readiness (:8001/ready).
- `POST /api/auth/register` & `POST /api/auth/login` — User registration and JWT auth.
- `GET /api/auth/google/login` & `GET /api/auth/github/login` — OAuth2 login flows.
- `GET /api/users/profile` & `POST /api/users/save-material` — User profile and saved materials.

### Property Calculations & Inference
- `POST /api/calculations/predict-properties` — Unified single-structure prediction (delegated to `inference_service` on `:8001`).
- `POST /api/calculations/crystalformer/predict` — CrystalFormer + derived mechanics inference.
- `POST /api/calculations/analyze-mechanical` / `analyze-electrical` / `analyze-thermal` — Specialized domain analyzers.
- `POST /api/calculations/ionic-conductivity` — IonCast activation energy and Arrhenius conductivity.
- `POST /api/calculations/batch-predict` / `status/{job_id}` / `results/{job_id}` / `download/{job_id}` — Async batch execution.

### CIF Synthesis & Federated Databases
- `POST /cif/api/generate` & `POST /cif/api/doped-cif` — Formula/dopant to CIF synthesis.
- `GET /api/materials/explore` — Materials Project explorer.
- `GET /api/aflow/explore`, `/api/oqmd/explore`, `/api/jarvis/explore`, `/api/indianmatter/explore` — Federated repository queries.
- `GET /api/literature/...` — Literature search and metadata endpoints.

---

## 11. Environment Variables Reference

| Variable | Scope | Required | Description |
|---|---|---|---|
| `HF_MODEL_REPO_ID` | Backend / Inference | No (default: `SaiSubodh/indianmatter-models`) | Hugging Face repository hosting all 29 checkpoints |
| `HF_TOKEN` / `HUGGINGFACE_HUB_TOKEN` | Backend / Scripts | Optional | Hugging Face token (prevents Hub rate limits & needed for pushes) |
| `MP_API_KEY` | Backend / Inference | Yes (for live $E_{\text{hull}}$ & MP) | Materials Project Next-Gen API key |
| `MONGO_URL` | Backend | Yes | MongoDB connection string (e.g. `mongodb://localhost:27017/IndianMaterialsAI`) |
| `INFERENCE_BASE_URL` | Backend | Yes | Standalone inference URL (`http://127.0.0.1:8001` locally, `http://inference:8001` in Docker) |
| `INTERNAL_SERVICE_SECRET` | Backend / Inference | Yes | Shared `X-Internal-Service-Key` secret between `:8000` and `:8001` |
| `SESSION_SECRET` | Backend | Yes | Random secret key for OAuth/session cookies |
| `CRYSTALLM_CHECKPOINT_PATH` | CIF Generator | Optional | Override path to `crystallm_v1_small` directory |
| `MACE_MODEL` / `MACE_DEVICE` | CIF Generator | Optional | Override path to MACE model file and device (`cpu` or `cuda`) |
| `VITE_API_BASE_URL` | Frontend (`.env.local`) | Yes | FastAPI gateway URL (`http://localhost:8000`) |
| `VITE_SUPABASE_URL` / `VITE_SUPABASE_ANON_KEY` | Frontend (`.env.local`) | Optional | Public Supabase configuration for research papers |

---

## 12. Verification, Diagnostics & Troubleshooting

### Endpoint Verification Suite
Once both servers (`:8001` inference and `:8000` backend) are running:
```bash
python scripts/verify_all_endpoints.py
```

### Common Issues on New Devices
- **CrystalFormer says "Native CUDA attention kernels unavailable":** This is expected on CPU-only machines, macOS, or Windows without compiled `torch_scatter` + `cupy`. The platform automatically falls back to the in-memory `CHGNet` neural predictor cleanly with zero crash. For full CUDA CrystalFormer kernels, use `docker-compose.models.yml`.
- **CrystaLLM package import error during CIF generation:** Install the CrystaLLM Python package inside your environment via `pip install git+https://github.com/lantunes/CrystaLLM.git`.
- **Sklearn unpickling warning across versions:** Keep Python `3.11.x` and packages from `backend/requirements.txt`. `backend/model_service.py` includes cross-version `_loss` module compatibility shims for Scikit-Learn pipelines.
- **Materials Project rate limit / timeouts:** Ensure `MP_API_KEY` is valid in `.env`. Keep the `mp_cache/` folder intact to reuse local phase diagrams.
- **Frontend `npm run dev` fails from repo root if dependencies weren't installed in `frontend/`:** Run `cd frontend && npm install` before running `npm run dev`.

---

## 13. Operational Standards & Contact

- **Zero-Mock Policy:** Endpoints never return fabricated numbers; unavailable physical parameters return explicit status flags (`warning` / `unavailable`).
- **Thermodynamic Stability Criterion:** $E_{\text{hull}} \le 25\text{ meV/atom}$ ($0.025\text{ eV/atom}$) marks `is_stable = True`.
- **Lead Developer:** Sai Subodh
- **Contact:** [`indianmatter.team@gmail.com`](mailto:indianmatter.team@gmail.com)
- **Issues:** [https://github.com/khub-crystalparadigm/indianmatter/issues](https://github.com/khub-crystalparadigm/indianmatter/issues)
- **License:** MIT License (see [LICENSE](LICENSE)).
