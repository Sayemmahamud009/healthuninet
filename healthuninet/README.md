# HealthUniNet

Unified Explainable Multi-Organ Ultrasound Diagnosis with Closed-Loop Report Verification.

## Project structure

- `data/` — datasets and metadata (BUSI, Fatty Liver, DDTI, Open Kidney, Bangladeshi paired US + reports)
- `src/` — training and pipeline code (preprocessing, model, losses, XAI, report engine, verifier)
- `models/` — trained model checkpoints
- `app/` — Streamlit app (upload ultrasound image → organ/disease detection → highlight → verified report → PDF)
- `results/` — metrics tables, confusion matrices, ablation results, figures
- `docs/` — thesis report, paper draft, presentation, notes

## Goal

Upload an ultrasound image; the system identifies the organ (breast / liver / thyroid / kidney), detects disease, highlights the lesion with size estimation, generates a structured report, and verifies the report against the image findings. Confidence below 0.65 is flagged for manual review.
