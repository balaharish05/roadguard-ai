import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from backend.database import SessionLocal, Damage

load_dotenv()

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
BACKUP_MODEL = os.getenv("GEMINI_BACKUP_MODEL", "gemini-3.1-flash-lite")
USE_AI = os.getenv("USE_AI", "true").strip().lower() != "false"

SYSTEM = """You are RoadGuard Assistant, helping a road maintenance admin.
Answer ONLY from the DATA given below. Never invent places, numbers or counts.
Every place has two separate things:
1) EMERGENCY: the place is close to a hospital (an ambulance route). Emergency places are always listed first and should be repaired first.
2) Priority (High / Medium / Low): a place reported by several different users is High, a single large pothole is Medium, the rest are Low. This is separate from emergency.
The places are already listed in repair order (#1 first). Do not re-order them.
Reply in short, simple English (3 to 5 lines). Give the coordinates and the complaint numbers when naming a place, and give the hospital name for an emergency place."""


def _summary(all_places) -> dict:
    db = SessionLocal()
    try:
        rows = db.query(Damage).all()
        return {
            "total_potholes": len(rows),
            "pending": sum(1 for r in rows if r.status != "Repaired"),
            "repaired": sum(1 for r in rows if r.status == "Repaired"),
            "photos_reported": len({r.report_id for r in rows}),
            "pending_places": len(all_places),
            "emergency_places": sum(1 for p in all_places if p.get("emergency")),
        }
    finally:
        db.close()


def _complaints(p) -> str:
    return ", ".join(p.get("complaint_nos") or []) or "none"


def _emergency_text(p) -> str:
    if p.get("emergency"):
        return f"EMERGENCY=YES hospital={p.get('hospital')} distance_m={p.get('hospital_distance_m')}"
    return "EMERGENCY=no"


def _places_text(places) -> str:
    if not places:
        return "No pending places."
    return "\n".join(
        f"#{p['rank']} {_emergency_text(p)} priority={p['priority']} users_reported={p['reports']} "
        f"size={p['size']} days_unrepaired={p['days_unrepaired']} "
        f"location=({p['lat']}, {p['lon']}) complaints={_complaints(p)}"
        for p in places
    )


def _fallback(summary: dict, places) -> str:
    """Instant built-in answer, no internet needed."""
    if summary["total_potholes"] == 0:
        return "No pothole reports have been uploaded yet."

    if not places:
        return (
            f"All reported potholes ({summary['repaired']}) are already repaired. "
            "There are no pending places right now."
        )

    top = []
    for p in places[:3]:
        tag = ""
        if p.get("emergency"):
            tag = f"EMERGENCY, {p['hospital_distance_m']} m from {p['hospital']} - "
        top.append(
            f"#{p['rank']} - {tag}{p['priority']} priority at ({p['lat']}, {p['lon']}): "
            f"reported by {p['reports']} user(s), {p['size']} pothole. Complaint: {_complaints(p)}."
        )

    head = f"{summary['pending']} pothole(s) pending, {summary['repaired']} repaired."
    if summary["emergency_places"]:
        head += f" {summary['emergency_places']} emergency place(s) near a hospital."
    return head + "\nTop places to repair:\n" + "\n".join(top)


def run_agent(question: str, compute_priority) -> str:
    # 1. Our server gathers the real data first (fast, no AI needed)
    all_places = compute_priority()
    summary = _summary(all_places)
    places = all_places[:10]

    api_key = os.getenv("GEMINI_API_KEY")
    if not USE_AI or not api_key:
        return _fallback(summary, places)

    # 2. One quick AI call that only has to write the answer
    prompt = (
        f"{SYSTEM}\n\nDATA\nSummary: {summary}\nPlaces in repair order:\n{_places_text(places)}\n\n"
        f"Admin question: {question}"
    )

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=20000),   # 20 seconds per try
    )

    for model_name in (MODEL, BACKUP_MODEL):
        try:
            response = client.models.generate_content(model=model_name, contents=prompt)
            if response.text:
                return response.text
        except Exception as e:
            # errors are shown only in the server terminal, not in the chat
            print(f"AI ERROR ({model_name}):", str(e)[:150])

    # 3. AI unavailable: answer quietly from our own data
    return _fallback(summary, places)