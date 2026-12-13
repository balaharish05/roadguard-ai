# RoadGuard AI

AI-powered pothole reporting and repair-priority system. Citizens upload a photo of a damaged road, a YOLOv8 model detects the potholes, and the road department sees every report on a live map, ranked by what should be repaired first.

![Admin map](docs/admin-map.png)

## Features

**For citizens**
- Upload a pothole photo; the AI detects and measures the potholes
- Location is read automatically from the photo's GPS data, from location text printed by geotag camera apps (OCR in the browser), or typed as an area name or latitude/longitude
- Every upload gets a unique, never-reused complaint number (for example `RG-2026-000012`)
- "My uploads" page to track status (Pending or Repaired)
- Email notification when the complaint is repaired
- Built-in help assistant and a step-by-step guide page

**For the road department (admin)**
- Live Leaflet map with High / Medium / Low markers, plus a Repaired view
- **Priority list** with one entry per location: many complaints at the same spot are merged into one place
- **Emergency alerts** for potholes within 500 m of a hospital (hospital data from OpenStreetMap)
- All reports table with user, time, area and photo
- Mark places as repaired, and download a PDF maintenance report
- Gemini-powered assistant that answers from the real data, with an offline fallback

**Security and reliability**
- Email-verified registration with a 6-digit code
- Forgot password and change password (current password or emailed code)
- Salted PBKDF2 password hashing, signed session cookies
- Rate limits: login attempts, code attempts and resends, upload gap, duplicate-report check
- Uploads limited by size and restricted to the service area

## How the priority logic works

Two separate ideas are kept apart:

1. **Emergency:** the place is within 500 m of a hospital (an ambulance route). Emergency places are always listed first.
2. **Priority (High / Medium / Low):**
   - **High:** reported by two or more different users
   - **Medium:** one user, large pothole
   - **Low:** one user, smaller pothole

Detections are grouped with complete-linkage hierarchical clustering (15 m), so every report in a place is within 15 m of every other one, and a line of potholes along a road is not merged into one big place. Inside each group, places are ordered by number of reporters, pothole size, and finally the AI severity score.

## Screenshots

| Login | Upload |
|---|---|
| ![Login](docs/login.png) | ![Upload](docs/upload.png) |

| Priority list | Emergency view |
|---|---|
| ![Priority list](docs/priority-list.png) | ![Emergency](docs/emergency.png) |

| Repair email |
|---|
| ![Repair email](docs/repair-email.png) |

## Tech stack

| Part | Technology |
|---|---|
| Backend | Python, FastAPI, SQLAlchemy, SQLite |
| Detection | YOLOv8 (Ultralytics) |
| Clustering | SciPy (complete linkage), NumPy |
| Frontend | HTML, CSS, JavaScript, Leaflet |
| OCR | Tesseract.js (runs in the browser) |
| Maps and data | OpenStreetMap (Nominatim for area names, Overpass for hospitals) |
| AI assistant | Google Gemini API |
| Email | SMTP (Gmail App Password) |
| Reports | ReportLab (PDF) |


## Model

- **Dataset:** [pothole (Roboflow Universe)](https://universe.roboflow.com/yeeun-kim-fyvoj/pothole-vhmow) by Yeeun Kim, licensed under CC BY 4.0. One class (`pothole`), 1,302 labelled images.
- **Training:** YOLOv8s fine-tuned from pretrained `yolov8s.pt`, 50 epochs, image size 640, batch size 16, on a free Google Colab T4 GPU.
- **Results on the validation set (273 images, 450 potholes):**

| Metric | Value |
|---|---|
| Precision | 0.872 |
| Recall | 0.799 |
| mAP50 | 0.869 |
| mAP50-95 | 0.488 |
| Inference speed | about 5 ms per image on a T4 |

These are validation-set scores, not a separate test set. Public Roboflow datasets can contain near-duplicate images, so real-world accuracy may be lower.

Place the trained weights at `ml/best.pt`. Without this file the app falls back to the generic `yolov8n.pt` model, which does not know what a pothole is, so results are not reliable.

## Run it locally

Requirements: Python 3.10 or newer.

```bash
# 1. Clone
git clone https://github.com/balaharish05/roadguard-ai.git
cd roadguard-ai

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install packages
pip install -r requirements.txt

# 4. Add your settings
copy .env.example .env         # Windows  (cp .env.example .env on macOS / Linux)
# then open .env and fill in the values

# 5. Add the model weights at ml/best.pt (see the Model section)

# 6. Start the server
uvicorn backend.main:app --reload
```

Open http://127.0.0.1:8000. Log in as `admin` with the `ADMIN_PASSWORD` from your `.env`. If you left it empty, a random password is printed in the terminal on the first run.

Notes:
- The first run needs internet to download the hospital list from OpenStreetMap. It is then saved in `data/`.
- If `SMTP_USER` and `SMTP_PASSWORD` are empty, verification codes are printed in the terminal instead of being emailed.
- If `GEMINI_API_KEY` is empty, the assistant answers from built-in logic.

## Project structure

```
roadguard-ai/
├── backend/
│   ├── main.py         # API routes, auth, upload, clustering, reports
│   ├── database.py     # SQLAlchemy models and small migrations
│   ├── auth.py         # password hashing
│   ├── priority.py     # hospital data and distance helpers
│   ├── severity.py     # AI severity score
│   └── agent.py        # Gemini assistant with offline fallback
├── frontend/           # login, citizen page, admin dashboard, guide
├── docs/               # screenshots
├── .env.example
└── requirements.txt
```

## Limitations and future improvements

This is a prototype built to run on one machine. For real use I would change:

| Today | Production |
|---|---|
| SQLite | PostgreSQL with connection pooling |
| Rate limits kept in server memory | Redis (shared across servers) |
| Photos stored in a local folder | Cloud object storage |
| AI model runs inside the web server | Separate worker with a job queue |
| One server | Several servers behind a load balancer |

Other ideas: show the detection boxes on the photo, let the admin reject duplicate or fake reports, add automated tests, add database migrations with Alembic, and add a Tamil interface.

## Author

Balaharish ([@balaharish05](https://github.com/balaharish05))
