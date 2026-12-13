from datetime import datetime, timedelta
from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, inspect, text, or_
from sqlalchemy.orm import declarative_base, sessionmaker

engine = create_engine("sqlite:///roadguard.db", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    email = Column(String, unique=True, index=True)   # verified at registration, used for password reset
    password_hash = Column(String)
    role = Column(String, default="user")       # "user" or "admin"


class PasswordReset(Base):
    """One pending reset code per user."""
    __tablename__ = "password_resets"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, unique=True, index=True)
    code_hash = Column(String)                  # the code itself is never stored
    expires_at = Column(DateTime)
    attempts = Column(Integer, default=0)      # wrong tries so far
    created_at = Column(DateTime, default=datetime.utcnow)


class SignupCode(Base):
    """One pending registration code per email address."""
    __tablename__ = "signup_codes"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True)
    code_hash = Column(String)                  # the code itself is never stored
    expires_at = Column(DateTime)
    attempts = Column(Integer, default=0)      # wrong tries so far
    created_at = Column(DateTime, default=datetime.utcnow)


class Complaint(Base):
    """
    One row per complaint (one per uploaded photo that contains potholes).
    The id only ever counts up and is never reused, even if reports are deleted,
    so every complaint number is unique forever.
    """
    __tablename__ = "complaints"
    __table_args__ = {"sqlite_autoincrement": True}

    id = Column(Integer, primary_key=True)
    complaint_no = Column(String, unique=True, index=True)   # for example RG-2026-000012
    report_id = Column(String, unique=True, index=True)      # the uploaded photo this complaint belongs to
    user_id = Column(Integer, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    repair_emailed_at = Column(DateTime, nullable=True)      # when the "repaired" email was sent (UTC)


class Damage(Base):
    __tablename__ = "damages"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, index=True)       # who uploaded the photo
    report_id = Column(String, index=True)      # one id per uploaded photo
    complaint_no = Column(String, index=True)   # public complaint number of that upload
    area = Column(String, default="")           # area name typed in the chatbot
    damage_class = Column(String)
    confidence = Column(Float)
    size_ratio = Column(Float, default=0.0)     # pothole area / photo area
    severity_score = Column(Float)
    severity = Column(String)
    lat = Column(Float)
    lon = Column(Float)
    image_path = Column(String)
    status = Column(String, default="Pending")
    detected_at = Column(DateTime, default=datetime.utcnow)
    repaired_at = Column(DateTime, nullable=True)   # when the admin marked it repaired (UTC)


Base.metadata.create_all(bind=engine)


def make_complaint_no(seq, created_utc):
    """RG-<year in Indian time>-<six digit running number>, for example RG-2026-000012."""
    year = (created_utc + timedelta(hours=5, minutes=30)).year
    return f"RG-{year}-{seq:06d}"


def _add_missing_columns():
    """Upgrade an older database without deleting any data."""
    insp = inspect(engine)
    damage_cols = {c["name"] for c in insp.get_columns("damages")}
    user_cols = {c["name"] for c in insp.get_columns("users")}
    complaint_cols = {c["name"] for c in insp.get_columns("complaints")}
    with engine.begin() as conn:
        if "area" not in damage_cols:
            conn.execute(text("ALTER TABLE damages ADD COLUMN area VARCHAR"))
        if "repaired_at" not in damage_cols:
            conn.execute(text("ALTER TABLE damages ADD COLUMN repaired_at DATETIME"))
        if "complaint_no" not in damage_cols:
            conn.execute(text("ALTER TABLE damages ADD COLUMN complaint_no VARCHAR"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_damages_complaint_no ON damages (complaint_no)"))
        if "email" not in user_cols:
            conn.execute(text("ALTER TABLE users ADD COLUMN email VARCHAR"))
            conn.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS ix_users_email ON users (email)"))
        if "repair_emailed_at" not in complaint_cols:
            conn.execute(text("ALTER TABLE complaints ADD COLUMN repair_emailed_at DATETIME"))


def _backfill_complaints():
    """Give a complaint number to every older report that does not have one yet (oldest first)."""
    db = SessionLocal()
    try:
        rows = (
            db.query(Damage)
            .filter(or_(Damage.complaint_no.is_(None), Damage.complaint_no == ""))
            .order_by(Damage.detected_at, Damage.id)
            .all()
        )
        if not rows:
            return
        by_report = {}
        for r in rows:
            by_report.setdefault(r.report_id, []).append(r)

        for report_id, items in by_report.items():
            first = items[0]
            comp = Complaint(report_id=report_id, user_id=first.user_id,
                             created_at=first.detected_at or datetime.utcnow())
            db.add(comp)
            db.flush()                                  # the database gives the next number here
            no = make_complaint_no(comp.id, comp.created_at)
            comp.complaint_no = no
            for r in items:
                r.complaint_no = no
        db.commit()
    finally:
        db.close()


_add_missing_columns()
_backfill_complaints()