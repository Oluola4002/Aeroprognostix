# Aeroprognostix

Multimodal AI/ML and Computer Vision framework for aerospace predictive maintenance, structural defect inspection, and Remaining Useful Life (RUL) estimation across propulsion and airframe/spacecraft systems.

---

## Modules

| Module | Domain | Status | Description |
|---|---|---|---|
| [`aero-defect-cv/`](aero-defect-cv/README.md) | Computer Vision | Active (Setup & Data Audit) | Structural surface defect detection & segmentation pipeline (cracks, dents, and planned 6-class aerospace taxonomy) using Ultralytics YOLO and PyTorch. |
| `rul-estimation/` | Prognostics / Time-Series | Planned | Remaining Useful Life (RUL) modeling for propulsion and airframe components. |

---

## Repository Structure

```text
Aeroprognostix/
├── aero-defect-cv/
│   ├── configs/
│   │   ├── defect_starter.yaml   # 2-class starter dataset config (crack, dent)
│   │   └── defect.yaml           # Target 6-class defect taxonomy
│   ├── notebooks/                # Exploratory & evaluation notebooks
│   ├── scripts/
│   │   └── check_dataset.py      # Dataset integrity, format, and split-leakage audit
│   ├── .gitignore
│   └── requirements.txt
├── .gitignore
└── README.md
```

---

## Quickstart (`aero-defect-cv`)

```powershell
cd aero-defect-cv
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
python scripts/check_dataset.py --config configs/defect_starter.yaml
```

See [`aero-defect-cv/README.md`](aero-defect-cv/README.md) for dataset setup, audit details, and the research baseline roadmap.
