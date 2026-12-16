# FUNDUS AI: 5-Class Diabetic Retinopathy Screening Research Platform

**FUNDUS AI** is a full-stack research and educational platform designed for 5-class Diabetic Retinopathy (DR) classification from retinal fundus photographs. The platform uses a PyTorch EfficientNet-B3 model, gives a screening referral recommendation, and provides qualitative visual explanations via Grad-CAM++.

---

## ⚠️ Mandatory Research & Educational Disclaimer

> **IMPORTANT:**
> This AI result is for research and educational purposes only and is not a clinical diagnosis. Please consult a qualified eye-care professional for medical evaluation.
>
> Grad-CAM++ highlights image regions that contributed most strongly to the model's prediction. It provides qualitative interpretability and does not constitute lesion-level detection or clinical validation.

---

## 1. Project Overview & Clinical Stages

Diabetic Retinopathy (DR) is graded across five clinical severity levels:

| Class Index | Clinical Severity | Description |
| :---: | :--- | :--- |
| **0** | **No DR** | No apparent retinal abnormalities or microvascular lesions. |
| **1** | **Mild DR** | Presence of microaneurysms only. |
| **2** | **Moderate DR** | Microaneurysms, dot-and-blot hemorrhages, hard exudates, or cotton wool spots exceeding mild criteria but less than severe NPDR. |
| **3** | **Severe DR** | Severe non-proliferative retinopathy (4-2-1 rule: &gt;20 intraretinal hemorrhages in all 4 quadrants, venous beading in &ge;2 quadrants, or prominent IRMA in &ge;1 quadrant). |
| **4** | **Proliferative DR** | Neovascularization (NVD/NVE), preretinal/vitreous hemorrhages, or tractional retinal detachment. |

---

## 2. Model Architecture

The system uses a single **EfficientNet-B3**, ImageNet-pretrained and fine-tuned in PyTorch at **300 × 300** on APTOS 2019, supplemented with DDR Severe/PDR images. Training used class-balanced cross-entropy and two-stage fine-tuning (classifier head, then the last backbone blocks).

For serving, the trained model is exported to **ONNX** (`backend/export_onnx.py`) and run with **ONNX Runtime**: identical predictions to PyTorch, but about 300 MB of memory instead of about 1.2 GB, so it runs on free 512 MB servers.

### Inference pipeline
```
Retinal fundus image (any size, JPG/PNG)
        │
        ▼  Stage 1 — Notebook 01 (same as aptos2019/processed images)
   crop black border → pad to square → CLAHE (LAB lightness, clip 2.0, 8×8)
   → resize 300×300 (OpenCV INTER_AREA)
        │     (an upload that is already 300×300 is treated as processed and skips Stage 1)
        ▼  Stage 2 — Notebook 02 training cache + eval transform
   crop to fundus → pad to square → resize 345 px → Ben Graham filter
   → resize 300 px → ImageNet normalisation
        │
        ▼
   EfficientNet-B3 → softmax over 5 grades
        │
        ├── Predicted grade      = argmax(probabilities)
        ├── Screening referral   = expected grade with validation-tuned thresholds ≥ Moderate DR
        └── Grad-CAM++ heatmap   on the last conv block (1536 × 10 × 10)
```

> The preprocessing must stay identical to training. The backend was verified against the Notebook 01 code and the Notebook 02 cache pipeline: for both raw photos and processed files, the model input differs from training by exactly 0.0.

### APTOS 2019 test-set performance (366 images, research reference)
| Metric | Value |
| :--- | :--- |
| Accuracy | `83.06%` |
| Quadratic Weighted Kappa (QWK) | `0.9116` |
| Macro F1 / Weighted F1 | `0.6617` / `0.832` |
| Referable DR sensitivity / specificity (≥ Moderate, tuned thresholds) | `93.4%` / `91.7%` |
| Validation accuracy / QWK | `78.96%` / `0.8808` |

*(Benchmark results on the APTOS test split; not clinical efficacy.)*

### Grad-CAM++ interpretability
- **Target layer:** `model.features[-1]` (1536 × 10 × 10 for a 300 px input).
- The map is upsampled to 300 px, masked to the fundus and blended so colour strength follows attention.
- Qualitative only: a 10 × 10 grid shows regions, not individual microaneurysms.

---

## 3. Directory Structure

```
FUNDUS AI/
├── backend/
│   ├── main.py                     # FastAPI server, endpoints (/health, /predict)
│   ├── inference.py                # ONNX Runtime engine, training-identical preprocessing, referral
│   ├── gradcam.py                  # Grad-CAM++ heatmap and overlay rendering
│   ├── export_onnx.py              # One-time conversion: PyTorch .pth -> .onnx + .json
│   ├── preprocessing.py            # Upload validation and safe image decoding
│   ├── requirements.txt            # Python dependencies
│   ├── .env.example                # Backend environment template
│   ├── .env                        # Local backend environment configuration
│   ├── models/
│   │   ├── README.md               # Model placement guide
│   │   ├── .gitkeep
│   │   ├── dr_classifier_b3.onnx   # Model used by the app (committed)
│   │   └── dr_classifier_b3.json   # Thresholds, preprocessing settings, classifier weights
│   └── generated/
│       └── .gitkeep
├── frontend/
│   ├── index.html                  # HTML entry with Plus Jakarta Sans & JetBrains Mono
│   ├── package.json                # React 18, Vite, Lucide React
│   ├── vite.config.js              # Vite bundler configuration
│   ├── .env.example                # Frontend environment template
│   ├── .env                        # Local frontend environment configuration
│   └── src/
│       ├── main.jsx                # React root mount
│       ├── App.jsx                 # Dashboard orchestration, state, and layouts
│       ├── styles/
│       │   └── index.css           # Premium medical navy design system (Vanilla CSS)
│       ├── services/
│       │   └── api.js              # Fetch client for /health and /predict
│       └── components/
│           ├── Header.jsx          # Top navigation, status indicator
│           ├── Hero.jsx            # Research hero section
│           ├── MetricsBar.jsx      # Model benchmark metric chips
│           ├── MissingModelBanner.jsx # Helpful alert if model weights are pending
│           ├── UploadCard.jsx      # Drag-and-drop file upload & preview
│           ├── ResultCard.jsx      # AI Prediction, Confidence, Severity Stepper
│           ├── ProbabilityChart.jsx# Horizontal animated bar chart (5 classes)
│           ├── GradCamViewer.jsx   # Side-by-side / overlay interpretability viewer
│           ├── DisclaimerBanner.jsx# Standard research disclaimer
│           └── AboutModal.jsx      # Architecture & clinical grading guide
├── .gitignore                      # Git ignore rules
└── README.md                       # Complete documentation
```

---

## 4. Model Files

The app needs two files in `backend/models/`, created once from the trained PyTorch checkpoint:

```powershell
copy "D:\ML TRAINING\models\final\dr_classifier_efficientnet_b3_300_FINAL.pth" backend\models\
cd backend
pip install onnx onnxruntime onnxscript
python export_onnx.py
```

This writes `dr_classifier_b3.onnx` and `dr_classifier_b3.json` and checks that ONNX Runtime reproduces the PyTorch outputs. Both files are committed to git so deployments get them automatically; the `.pth` stays out of git.

> **Note:** If the server starts before the files exist, it runs in **`degraded`** mode: `/health` reports `"models_loaded": false` and the dashboard shows what is missing. Once the files are in place, the model loads on the next request without a restart.

---

## 5. Backend Setup & Startup

### Step 1: Navigate to the backend directory
```powershell
cd "d:\FUNDUS AI\backend"
```

### Step 2: Create a Python virtual environment
```powershell
python -m venv venv
```

### Step 3: Activate the virtual environment
**On Windows (PowerShell):**
```powershell
venv\Scripts\activate
```
*(If PowerShell displays an ExecutionPolicy error, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` or activate using Command Prompt: `venv\Scripts\activate.bat`)*

### Step 4: Install dependencies
```powershell
pip install -r requirements.txt
```
*(PyTorch is not needed to run the app; it is only used once by `export_onnx.py`.)*

### Step 5: Start the FastAPI backend
```powershell
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

The backend API will be accessible at:
- **API URL:** `http://127.0.0.1:8000`
- **Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`

---

## 6. Frontend Setup & Startup

### Step 1: Open a new terminal and navigate to frontend
```powershell
cd "d:\FUNDUS AI\frontend"
```

### Step 2: Install dependencies
```powershell
npm.cmd install
```
*(Use `npm install` on Command Prompt/Bash or `npm.cmd install` on Windows PowerShell)*

### Step 3: Start Vite development server
```powershell
npm.cmd run dev
```

The frontend dashboard will be accessible at:
- **Frontend Dashboard:** `http://localhost:5173`

---

## 7. Deployment (Render, free)

The `Dockerfile` builds the React frontend and serves it from FastAPI, so the whole app runs at **one URL** (no CORS setup). `render.yaml` describes the service for Render.

1. Make sure `backend/models/dr_classifier_b3.onnx` and `.json` are committed and pushed to GitHub.
2. Sign in at https://render.com with GitHub.
3. **New → Blueprint**, pick this repository, and click **Apply**. Render reads `render.yaml` (Docker, free plan, Singapore region, health check `/health`).
4. The first build takes about 5–10 minutes. Open the service URL (for example `https://fundus-ai.onrender.com`) and check `/health`.

Every push to `main` redeploys automatically. Free services sleep after 15 minutes without visitors; the first request afterwards takes about a minute to wake up. On the free CPU an analysis takes a few seconds.

**Run the production container locally** (needs Docker):
```powershell
docker build -t fundus-ai .
docker run -p 7860:7860 fundus-ai
```
Then open http://localhost:7860.

---

## 8. API Endpoints

### `GET /health`
Returns server status, whether the model is loaded, and the model's benchmark metrics.

**Response when models are loaded:**
```json
{
  "status": "ok",
  "service": "FUNDUS AI",
  "models_loaded": true,
  "model": { "name": "EfficientNet-B3, 300x300, APTOS 2019 + DDR Severe/PDR", "test_accuracy": 0.8306, "test_qwk": 0.9116 }
}
```

**Response when models are pending in `backend/models/`:**
```json
{
  "status": "degraded",
  "service": "FUNDUS AI",
  "models_loaded": false,
  "message": "Missing model file(s) in backend/models/: dr_classifier_b3.onnx, dr_classifier_b3.json..."
}
```

**cURL Test:**
```bash
curl http://127.0.0.1:8000/health
```

---

### `POST /predict`
Performs 5-class diabetic retinopathy classification, a screening referral decision and Grad-CAM++ generation from an uploaded image.

- **Content-Type:** `multipart/form-data`
- **Parameter:** `file` (JPG, JPEG, PNG, max 10MB)

**Response:**
```json
{
  "predicted_class": 2,
  "grade": "Moderate DR",
  "confidence": 0.73,
  "class_probabilities": {
    "No DR": 0.04,
    "Mild DR": 0.08,
    "Moderate DR": 0.73,
    "Severe DR": 0.10,
    "Proliferative DR": 0.05
  },
  "screening": {
    "refer": true,
    "screening_grade": 2,
    "screening_grade_name": "Moderate DR",
    "expected_grade": 2.14,
    "rule": "Refer if screening grade >= Moderate DR (expected grade with validation-tuned ordinal thresholds)"
  },
  "gradcam": "data:image/png;base64,iVBORw0KGgo...",
  "model": "EfficientNet-B3, 300x300, APTOS 2019 + DDR Severe/PDR",
  "disclaimer": "This AI result is for research and educational purposes only and is not a clinical diagnosis. Please consult a qualified eye-care professional for medical evaluation."
}
```

**cURL Test:**
```bash
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@path_to_fundus_image.jpg"
```

---

## 9. Troubleshooting

### Issue 1: PowerShell Script Execution Policy (`npm.ps1 cannot be loaded`)
**Cause:** Windows disables running scripts by default in PowerShell.  
**Resolution:**
Use `npm.cmd` instead of `npm`, or run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Issue 2: Model Not Loaded (`503 Service Unavailable`)
**Cause:** `dr_classifier_b3.onnx` or `dr_classifier_b3.json` is missing from `backend/models/`.  
**Resolution:** Run `python export_onnx.py` (see section 4) and check `/health` for `models_loaded: true`. If the message says `No module named 'onnxruntime'`, run `pip install -r requirements.txt`.

### Issue 3: CORS Errors in Browser
**Cause:** Frontend dev server running on a non-standard port or hostname.  
**Resolution:** Check `backend/.env` and ensure `FRONTEND_ORIGINS` includes your frontend origin (e.g., `http://localhost:5173,http://127.0.0.1:5173`).

---

## 10. Security & Validation Practices
- In-memory image processing using Pillow (`io.BytesIO`) without persisting uploaded medical data to disk.
- Strict MIME and extension validation rejecting unsupported or corrupted payloads.
- Upload file size limit enforced (configurable via `MAX_FILE_SIZE_MB`, defaults to 10MB).
- Sanitized exception handling preventing internal Python stack traces from leaking to client responses.
