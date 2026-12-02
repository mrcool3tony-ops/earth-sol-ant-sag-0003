import cv2, time, os, base64
from datetime import datetime
from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np

app = FastAPI(title="SANN")
app.mount("/static", StaticFiles(directory="static"), name="static")
os.makedirs("known_faces", exist_ok=True)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
detection_logs = []

def log_event(msg):
    detection_logs.insert(0, f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
    if len(detection_logs) > 30: detection_logs.pop()

def get_hist(gray, box):
    x, y, w, h = box
    roi = cv2.resize(gray[y:y+h, x:x+w], (100, 100))
    hist = cv2.calcHist([roi], [0], None, [64], [0, 256])
    cv2.normalize(hist, hist)
    return hist

def identify(gray, box):
    t_hist = get_hist(gray, box)
    best_name, best_score = "UNKNOWN SUBJECT", 0.0
    for f in os.listdir("known_faces"):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            ref = cv2.imread(os.path.join("known_faces", f), cv2.IMREAD_GRAYSCALE)
            if ref is None: continue
            rf = face_cascade.detectMultiScale(ref, 1.1, 4)
            rb = rf[0] if len(rf) > 0 else (0, 0, ref.shape[1], ref.shape[0])
            s = cv2.compareHist(t_hist, get_hist(ref, rb), cv2.HISTCMP_CORREL)
            if s > best_score:
                best_score = s
                if s >= 0.50: best_name = os.path.splitext(f)[0].replace("_", " ").upper()
    return best_name, round(max(0.0, best_score) * 100, 1)

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    with open("static/index.html", "r", encoding="utf-8") as f: return f.read()

@app.post("/api/register_face")
async def register_face(name: str = Form(...), file: UploadFile = File(...)):
    safe = "".join(c if c.isalnum() or c in (" ", "_") else "" for c in name).strip().replace(" ", "_")
    img = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR)
    cv2.imwrite(f"known_faces/{safe}.jpg", img)
    log_event(f"Registered: {safe.replace('_', ' ').upper()}")
    return {"status": "ok", "registered": safe.replace("_", " ").upper()}

@app.post("/api/scan_photo")
async def scan_photo(file: UploadFile = File(...)):
    img = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.15, 5, minSize=(30, 30))
    matches = []
    for (x, y, w, h) in faces:
        name, conf = identify(gray, (x, y, w, h))
        matches.append(f"{name} ({conf}%)")
        col = (0, 255, 170) if name != "UNKNOWN SUBJECT" else (0, 180, 255)
        cv2.rectangle(img, (x, y), (x+w, y+h), col, 3)
        cv2.putText(img, f"{name} [{conf}%]", (x, max(25, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    log_event(f"Scan: {', '.join(matches) if matches else 'No face detected'}")
    _, buf = cv2.imencode('.jpg', img)
    return {"faces_count": len(faces), "matches": matches, "image": "data:image/jpeg;base64," + base64.b64encode(buf).decode()}

@app.get("/api/logs")
async def get_logs():
    known = [os.path.splitext(f)[0].replace("_", " ").upper() for f in os.listdir("known_faces") if f.endswith((".jpg", ".png", ".jpeg"))]
    return JSONResponse({"logs": detection_logs, "known_faces": known})
