# DeepShield 🛡️ — AI-Powered Deepfake Detection System

> Ensemble classification with optional explanations and a reproducible image evaluation workflow.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-red?logo=pytorch)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-orange)](https://huggingface.co)
[![Groq](https://img.shields.io/badge/Groq-LLaMA%203.3%2070B-green)](https://groq.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-Vite-purple?logo=react)](https://react.dev)


---

## 🎯 What is DeepShield?

**DeepShield** is a research prototype. Image scores describe model outputs. They cannot establish authenticity or localize a forgery on their own.

See the [experimental frequency detector](FREQUENCY_WORKFLOW.md) and its [held-out results](FREQUENCY_RESULTS.md). The default model is unchanged.

See the [image workflow](IMAGE_WORKFLOW.md) for source records, independent splits, offline evaluation and limitations. Demographic performance remains unverified.

---

## 🔥 Key Features

| Feature | Description |
|---------|-------------|
| **Multi-Modal Detection** | Analyze images and videos (frame-by-frame) — all from one interface |
| **Ensemble Architecture** | Two neural networks (ViT + SigLIP) target different manipulation types simultaneously |
| **Image evaluation** | Paired comparisons, coverage, calibration diagnostics and reviewed subgroup annotations |
| **Two-pass face detection** | Retry on a contrast-enhanced image when the first pass finds no face |
| **Explanation** | Optional generated summary of model scores |
| **Visual Forensic Breakdown** | Full ensemble confidence breakdown showing each model's individual prediction |
| **Glassmorphic UI** | Premium dark-themed React frontend with drag-and-drop, ambient particles, and micro-animations |

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Frontend (React + Vite)                   │
│   Drag-and-drop upload → Live analysis → Forensic report        │
└───────────────────────────┬─────────────────────────────────────┘
                            │ HTTP (FastAPI)
┌───────────────────────────▼─────────────────────────────────────┐
│                     Backend (FastAPI + Uvicorn)                   │
│                                                                  │
│  /detect/image ──► Image Pipeline                                │
│  /detect/video ──► Frame Extraction → Image Pipeline × 15        │
│  /detect/explain → Groq API → LLaMA 3.3 70B                     │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│               Image Detection Pipeline (v2.0)                    │
│                                                                  │
│  Input Image                                                     │
│      │                                                           │
│      ▼                                                           │
│  RetinaFace (WIDER FACE, 32k+ diverse faces)                     │
│  + Two-pass: retry with CLAHE boost if first pass fails          │
│      │                                                           │
│      ├──► CLAHE Preprocessed Face ──► ViT (local or fallback) │
│      │                                                           │
│      └──► Original Full Image ──► SigLIP (scene artifacts)       │
│                                                                  │
│  Smart Ensemble (face-detection-aware, recalibrated thresholds)  │
│      │                                                           │
│      ▼                                                           │
│  Verdict: FAKE / REAL / UNCERTAIN + confidence + breakdown       │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🧠 AI Models

| Model | Role | Architecture | Training Data |
|-------|------|-------------|---------------|
| **ViT** | Primary face classifier | Vision transformer | Checkpoint-dependent, see the image workflow |
| **SigLIP** | Scene forensics — detects fully synthetic images (Midjourney, DALL-E) | `prithivMLmods/deepfake-detector-model-v1` | HuggingFace pretrained |
| **InsightFace** | Primary face detection with a contrast retry | buffalo_sc | See model provider for usage conditions |
| **LLaMA 3.3 70B** | Explainable AI — generates forensic reports | Via Groq API (LPU inference) | Meta's training corpus |

---

## 🌍 Diversity & Bias Mitigation (v2.0)

The face crop uses illumination-dependent enhancement. No demographic attributes are estimated. Use separate, reviewed annotations for a bias audit.

### Historical prototype results

The original project reported the following figures. The precise checkpoint, test manifest and predictions are missing. These figures are unverified and do not establish performance of the current pipeline.

| Metric | Value |
|--------|-------|
| **False Positive Rate** | **3.27%** (real faces wrongly called fake) |
| **Fake Precision** | **94.36%** (when it says fake, it's right) |
| **Overall Accuracy** | **77.22%** |
| **Training Time** | 13 minutes on RTX 3050 (4GB VRAM) |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- Node.js 18+
- NVIDIA GPU (recommended) or CPU
- Groq API key ([get one free](https://console.groq.com))

### 1. Clone the Repository
```bash
git clone https://github.com/atharv-lalage/DeepShield.git
cd DeepShield
```

### 2. Backend Setup
```bash
cd backend
python -m venv venv

# Activate venv:
# On macOS / Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

pip install -r requirements.txt
pip install insightface onnxruntime   # For RetinaFace face detection
```

Create a `.env` file in the project root:
```env
GROQ_API_KEY="your_groq_api_key_here"
```

Start the server:
```bash
python main.py
```

### 3. Frontend Setup
```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173/` — drag and drop media files to analyze!

### 4. Image evaluation and optional training

Follow [IMAGE_WORKFLOW.md](IMAGE_WORKFLOW.md). Training requires a reviewed manifest and saves a separate candidate.

---

## 📂 Project Structure

```
DeepShield/
├── frontend/                    # React + Vite UI
│   └── src/
│       ├── components/          # DetectPanel, HeroSection, Navbar, etc.
│       ├── effects/             # Particles, Grain (ambient visuals)
│       ├── context/             # ThemeProvider (dark/light mode)
│       └── services/            # API client
│
├── backend/                     # FastAPI server
│   ├── main.py                  # Entrypoint — loads all models at startup
│   └── app/api/routes.py        # /detect/image, /detect/video, /detect/explain
│
├── models/
│   ├── image/
│   │   ├── ensemble.py          # Smart ensemble (v2.0 — diversity-aware)
│   │   ├── vit_detector.py      # ViT classifier (auto-loads finetuned weights)
│   │   ├── siglip_detector.py   # SigLIP scene-level classifier
│   │   ├── face_detector.py     # RetinaFace with MTCNN fallback
│   │   └── preprocessing.py     # CLAHE, white balance, adaptive sharpening
│   ├── video/
│   │   ├── frame_extractor.py   # Extract 15 key frames from video
│   │   └── video_utils.py       # Aggregate frame results
│   └── weights/
│       └── finetuned-vit/       # Optional local ViT checkpoint
│
├── ai_service/
│   ├── groq_service.py          # Groq API client (LLaMA 3.3 70B)
│   └── prompts.py               # Prompt templates for XAI explanations
│
├── scripts/
│   ├── download_datasets.py     # Automated dataset download from HuggingFace
│   ├── finetune.py              # Diversity-aware ViT finetuning pipeline
│   └── eval_diversity.py        # Per-ethnicity evaluation metrics
│
└── data/                        # Training datasets (gitignored)
    ├── raw/fairface/            # 86k diverse faces with ethnicity labels
    └── raw/fake140k/            # Real vs fake face images
```

---

## 👨‍💻 Project Team

Developed as a **Final Year Engineering Project** by:

| Name | Role | Responsibilities |
|------|------|------------------|
| **Atharv Lalage** | Tech Lead & AI/ML Engineer | System Architecture, Model Training & Finetuning, AI Detection Pipeline, FastAPI Backend |
| **Swayam Korde** | Frontend Developer | React.js Dashboard, UI/UX Engineering, Interactive Visual Forensics |
| **Harshal Kale** | Data & Documentation Lead | Dataset Curation & Preprocessing, Benchmark Evaluations, Project Documentation |

---

*Built with ❤️ for the future of digital trust and media authenticity.*
