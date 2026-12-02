# Smart Recycling — AI Waste Classification System

An AI-powered waste classification application using computer vision
and a custom Convolutional Neural Network.

## Supported Classes

- Plastic
- Paper
- Metal
- Glass
- Organic

## Technology Stack

### Machine Learning
- Python
- PyTorch
- Custom CNN — Augmentation V2

### Backend
- FastAPI
- SQLite
- REST API

### Frontend
- React
- Vite
- Motion
- Recharts
- Lucide React

## Project Structure

```text
Smart_Recycling/
├── application/
│   ├── backend/
│   │   ├── app/
│   │   │   ├── main.py
│   │   │   ├── model.py
│   │   │   ├── database.py
│   │   │   └── analytics.py
│   │   └── requirements.txt
│   └── frontend/
│       ├── src/
│       ├── package.json
│       └── vite.config.js
├── models/
│   ├── selected_validation_candidate_v2.pt
│   ├── class_mapping.json
│   └── cnn_architecture_config.json
└── README.md
```

## Model

The application uses the selected CNN Augmentation V2 checkpoint.
The model predicts one of five supported waste categories.

This is a closed-set classifier. Unsupported materials may still
receive one of the five known class predictions.

## Repository Notes

- The selected CNN V2 checkpoint is included.
- The original training dataset is not included.
- Local SQLite databases are excluded.
- Runtime logs and installed dependencies are excluded.
- Environment variables and secrets must not be committed.

## Deployment

The application uses a zero-cost split deployment for a personal, non-commercial academic project.

## Deployment Architecture

- Frontend: GitHub Pages using GitHub Actions.
- Backend: FastAPI on the Vercel Hobby plan (Python runtime).
- Model: CPU-only PyTorch using the selected CNN Augmentation V2 checkpoint.
- Analytics: prediction history is stored in each visitor's browser local storage.
- The backend's temporary SQLite database under `/tmp` is not permanent storage.

### Vercel Project Configuration

Import this repository into Vercel with the repository root as the project root.
The root `index.py`, `requirements.txt`, `.python-version`, and `vercel.json` configure the FastAPI deployment.
The model checkpoint and class mapping are included in the function bundle.

### Connect GitHub Pages to the API

After deploying the backend, add a GitHub Actions repository variable named `VITE_API_BASE_URL` with the Vercel deployment origin, for example `https://your-project.vercel.app` (no trailing slash). Then rerun the GitHub Pages workflow.

### Free-tier constraints

- Vercel Hobby has monthly function usage limits. If a limit is reached, API requests may be unavailable until the allowance resets.
- The frontend accepts image files up to 10 MB and sends a compressed JPEG copy below 4 MB to fit the Vercel function request-body limit.
- Analytics remain in the current browser and do not synchronize between devices or browsers.
- This deployment is intended for personal, non-commercial academic demonstration.
