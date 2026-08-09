# Attritio — AI Student Dropout Risk Prediction Platform

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.141-green?logo=fastapi)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

**Attritio** is an open-access academic risk analytics platform. Upload your student dataset (CSV or Excel), train a private machine learning model, and instantly get dropout risk predictions with explainability.

---

## ✨ Features
- 📊 **Upload CSV / Excel** datasets — no login required
- 🤖 **Auto-train ML model** (Random Forest) with smart column detection
- 🎯 **Risk Dashboard** — High / Medium / Low risk per student
- 🔍 **What-If Simulator** — change a feature and see risk change
- 📥 **Cohort Batch Evaluation** — score multiple students at once
- 🧠 **Feature Importance** charts & explainability
- 🔒 **Open Access** — no login wall, works instantly

---

## 🗂️ Project Structure

```
Attritio/
├── backend/
│   ├── app.py              # FastAPI backend API
│   └── email_config.json   # Gmail SMTP config (not committed)
├── frontend/
│   └── index.html          # Full single-page app (HTML + CSS + JS)
├── model/
│   └── train_model.py      # ML training logic (Random Forest)
├── sample_student_dataset.csv
├── sample_student_dataset.xlsx
├── requirements.txt
└── render.yaml             # Render deployment config
```

---

## 🚀 Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/Nandhakumar-18/Attrito.git
cd Attrito

# 2. Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start the backend API (port 8000)
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload

# 5. Start the frontend (port 3000)
python -m http.server 3000 --directory frontend
```

Open **http://localhost:3000** in your browser.

---

## 📊 Sample Dataset

Download the sample dataset to test the app:
- [`sample_student_dataset.csv`](sample_student_dataset.csv)
- [`sample_student_dataset.xlsx`](sample_student_dataset.xlsx)

Go to **Dataset Studio** → upload the file → click **Re-Train Model** → view risk predictions!

---

## 🌐 Deployment (Render)

This project is configured for one-click deployment on [Render](https://render.com):

1. Push this repo to GitHub
2. Go to [render.com](https://render.com) → **New Web Service**
3. Connect your `Nandhakumar-18/Attrito` repo
4. Render will auto-detect `render.yaml` and deploy

The frontend is served as static files by FastAPI itself on Render.

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | FastAPI (Python) |
| ML | scikit-learn (Random Forest) |
| Data | pandas, numpy |
| Frontend | Vanilla HTML + CSS + JavaScript |
| Deployment | Render |

---

## 📄 License

MIT © 2026 Nandhakumar-18
