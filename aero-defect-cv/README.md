# AeroPrognostix — Aircraft Structural Defect Detection (`aero-defect-cv`)

A reproducible computer vision pipeline for automated detection and segmentation of aircraft structural surface defects (cracks, dents, and planned multi-class aerospace defects) supporting predictive maintenance research under **AeroPrognostix**.

---

## Repository Structure

```text
aero-defect-cv/
├── configs/
│   ├── defect_starter.yaml   # Active 2-class starter dataset config (crack, dent)
│   └── defect.yaml           # Target 6-class AeroPrognostix taxonomy
├── data/                     # Local dataset directory (gitignored)
│   ├── images/{train,val,test}/
│   ├── labels/{train,val,test}/
│   └── raw_meta/             # Original Roboflow export YAML & attribution notes
├── notebooks/                # Exploratory & evaluation notebooks
├── runs/                     # Training & evaluation outputs (gitignored)
├── scripts/
│   └── check_dataset.py      # Dataset integrity, format, and leakage audit
├── .gitignore
└── requirements.txt
```

---

## Dataset Summary (Starter Baseline)

- **Source:** Roboflow Universe (`aircraft-dent-crack` v5, Public Domain)
- **Images:** 228 total (`198` train / `18` val / `12` test), preprocessed to `416x416`
- **Classes (`configs/defect_starter.yaml`):** `0: crack` (371 instances), `1: dent` (165 instances)
- **Annotation Notes:**
  - Zero source-image leakage across `train` (66 unique sources × 3 augmentations), `val` (18 unique), and `test` (12 unique).
  - Annotations are predominantly YOLO polygon contours (`533` polygon instances), with `3` bounding-box instances (`dent-2-752x501_jpg.*`) and `3` empty background label files (`cd_2608_10_jpg.*`) in `train`.

> Large dataset files (`data/`), model weights (`*.pt`, `*.onnx`), virtual environments (`venv/`), and training outputs (`runs/`) are excluded via `.gitignore`.

---

## Quickstart (Windows PowerShell)

1. **Create and activate a virtual environment, then install dependencies:**

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. **Place the dataset under `data/`:**

   ```text
   data/images/{train,val,test}
   data/labels/{train,val,test}
   ```

3. **Run the dataset integrity & leakage audit:**

   ```powershell
   python scripts/check_dataset.py --config configs/defect_starter.yaml
   ```

---

## Research Roadmap

- [x] Organize reproducible repository layout and `.gitignore` hygiene
- [x] Implement automated dataset audit (`scripts/check_dataset.py`: counts, format check, class balance, split leakage)
- [ ] Verify `torch`, `ultralytics`, and `opencv-python` runtime in `venv`
- [ ] Standardize mixed bbox/polygon annotations for chosen baseline task (detection vs. segmentation)
- [ ] Train reproducible `imgsz=416` baseline model and evaluate on held-out `test` split (mAP50, mAP50-95, confusion matrix, failure analysis)
- [ ] Scale pipeline to the 6-class taxonomy in `configs/defect.yaml` (`crack`, `dent`, `scratch`, `corrosion`, `paint-peel`, `missing-fastener`)
