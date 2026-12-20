# Smart Recycling — AI Waste Classification System

An AI-powered waste classification application using computer vision and
EfficientNet-B0 transfer learning.

The approved **EfficientNet-B0 Transfer V1** model is used for inference.
The backend uses ONNX Runtime on CPU.

## Supported Classes

- Plastic
- Paper
- Metal
- Glass
- Organic

## Technology Stack

### Machine Learning

- Python
- EfficientNet-B0 transfer learning
- PyTorch for model development and offline export
- ONNX opset 18 for deployment
- ONNX Runtime CPU execution

### Backend

- FastAPI
- ONNX Runtime
- Neon PostgreSQL for Vercel API prediction history
- SQLite for local development when PostgreSQL is not configured

### Frontend

- React
- Vite
- Motion
- Recharts
- Lucide React

## Model and Inference

The application uses **EfficientNet-B0 Transfer V1** with the canonical class
order:

1. Plastic
2. Paper
3. Metal
4. Glass
5. Organic

The ONNX deployment model uses:

- ONNX opset 18
- Input tensor: `images`, shape `[1, 3, 224, 224]`
- Output tensor: `logits`, shape `[1, 5]`
- CPU inference through `CPUExecutionProvider`
- An external ONNX weight-data sidecar stored alongside the graph

The backend preserves the original image preprocessing:

- Resize to a 256-pixel shorter edge using bicubic interpolation.
- Center crop to 224 × 224.
- RGB conversion.
- Tensor conversion.
- ImageNet normalization.

This is a closed-set classifier. Unsupported materials may still receive one
of the five known class predictions.

## Project Structure

```text
Smart_Recycling/
├── index.py
├── requirements.txt
├── .python-version
├── vercel.json
├── application/
│   ├── backend/
│   │   ├── app/
│   │   │   ├── main.py
│   │   │   ├── model.py
│   │   │   ├── onnx_classifier.py
│   │   │   ├── database.py
│   │   │   └── analytics.py
│   │   └── requirements.txt
│   └── frontend/
│       ├── src/
│       ├── package.json
│       └── vite.config.js
└── models/
    ├── efficientnet_b0_transfer_v1_opset18.onnx
    └── efficientnet_b0_transfer_v1_opset18.onnx.data
```

## Deployment Architecture

- Frontend: GitHub Pages using GitHub Actions.
- Backend: FastAPI on the Vercel Python runtime.
- Python runtime: Python 3.12.
- Model: EfficientNet-B0 Transfer V1 exported to ONNX.
- Inference: ONNX Runtime using CPUExecutionProvider.
- Model files: ONNX graph and external-data sidecar are included in the
  backend function bundle.
- PyTorch checkpoints are excluded from the inference bundle.

The root `requirements.txt` contains runtime-only packages. PyTorch,
torchvision, and ONNX export tooling are not required by the deployed API.

## Analytics and Storage

The frontend maintains browser-local prediction history.

The API also exposes prediction-history endpoints. On Vercel, prediction
records are stored in Neon PostgreSQL through the Vercel-managed integration
using the deployment's `DATABASE_URL`.

Preview deployments use isolated Neon branches when Preview Branching is
enabled. The production deployment uses the configured production branch.

Local development retains SQLite when neither `DATABASE_URL` nor
`POSTGRES_URL` is configured. The Vercel entrypoint requires PostgreSQL and
refuses to fall back to instance-local SQLite if the database URL is missing.

## Connect GitHub Pages to the API

After deploying the backend, configure the GitHub Actions repository variable
`VITE_API_BASE_URL` with the Vercel deployment origin, without a trailing slash.
Then rerun the GitHub Pages workflow.

## Upload and Classification Scope

The backend accepts JPEG, PNG and WEBP images, and validates the decoded image
format rather than trusting the MIME header alone.

The application is a five-class closed-set classifier; it does not claim
unknown-material detection.

## Deployment Notes

- The Vercel project uses the repository root as its project root.
- `index.py`, `requirements.txt`, `.python-version`, and `vercel.json`
  configure the FastAPI deployment.
- The ONNX graph and external weights must be included together.
- The original `.pt` checkpoint remains a model-development artifact and is
  not required by the ONNX inference runtime.
- The Vercel entrypoint requires the Neon PostgreSQL connection URL and fails closed rather than using temporary instance-local SQLite.
- The frontend compresses uploaded images before sending them to the API to
  remain within platform request-body constraints.

This deployment is intended for a personal, non-commercial academic project.
