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

The React frontend and FastAPI backend are deployed separately.
See the deployment instructions added during the deployment process.

## Deployment Architecture

- Frontend: GitHub Pages using GitHub Actions.
- Backend: FastAPI hosted as a Render Web Service.
- Model: CPU-only PyTorch deployment using the selected CNN V2 checkpoint.
- Database: SQLite stored on a Render persistent disk.

### Required GitHub Actions Repository Variable

Set `VITE_API_BASE_URL` to the public Render API URL,
for example `https://your-service.onrender.com`.

### Required Render Environment Variables

- `DATABASE_PATH=/var/data/smart_recycling.db`
- `FRONTEND_ORIGINS=https://YOUR_USERNAME.github.io`

The Render service must have a persistent disk mounted at `/var/data`.
The frontend and backend are deployed separately.
