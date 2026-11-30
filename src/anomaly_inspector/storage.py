"""Inspection history: database records plus the image files they point to.

Uses SQLAlchemy, so the same code runs on SQLite (default, zero setup) and
PostgreSQL (set DATABASE_URL, as in docker-compose.yml).
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image
from sqlalchemy import (DateTime, Float, Integer, String, Text, create_engine, func,
                        inspect, select, text)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class Inspection(Base):
    __tablename__ = "inspections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)
    category: Mapped[str] = mapped_column(String(64), index=True)
    filename: Mapped[str] = mapped_column(String(255))
    score: Mapped[float] = mapped_column(Float)
    threshold: Mapped[float] = mapped_column(Float)
    verdict: Mapped[str] = mapped_column(String(16), index=True)      # OK / UNSURE / DEFECT
    severity: Mapped[str] = mapped_column(String(16), index=True)
    defect_area_pct: Mapped[float] = mapped_column(Float)
    location: Mapped[str | None] = mapped_column(String(32), nullable=True)
    action: Mapped[str] = mapped_column(String(16))
    advice_json: Mapped[str] = mapped_column(Text)
    image_file: Mapped[str] = mapped_column(String(128))
    overlay_file: Mapped[str] = mapped_column(String(128))
    latency_ms: Mapped[float] = mapped_column(Float)
    # Inspector's decision after review: OK / DEFECT, or None if not reviewed.
    review_label: Mapped[str | None] = mapped_column(String(16), nullable=True, index=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    @property
    def advice(self) -> dict:
        return json.loads(self.advice_json)

    def to_dict(self) -> dict:
        created = self.created_at
        if created.tzinfo is None:  # SQLite drops the timezone
            created = created.replace(tzinfo=timezone.utc)
        return {
            "id": self.id, "created_at": created.isoformat(), "category": self.category,
            "filename": self.filename, "score": self.score, "threshold": self.threshold,
            "verdict": self.verdict, "severity": self.severity,
            "defect_area_pct": self.defect_area_pct, "location": self.location,
            "action": self.action, "advice": self.advice, "latency_ms": self.latency_ms,
            "review_label": self.review_label,
            "reviewed_at": _iso(self.reviewed_at),
        }


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).isoformat()


# Columns added after the first release, created on startup if an older
# database lacks them (create_all only creates missing tables, not columns).
_ADDED_COLUMNS = {"review_label": "VARCHAR(16)", "reviewed_at": "TIMESTAMP WITH TIME ZONE"}


class InspectionStore:
    def __init__(self, database_url: str, files_dir: str | Path):
        self.files_dir = Path(files_dir)
        self.files_dir.mkdir(parents=True, exist_ok=True)
        if database_url.startswith("sqlite:///"):
            Path(database_url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(database_url)
        Base.metadata.create_all(self.engine)
        self._add_missing_columns()
        self._session = sessionmaker(self.engine, expire_on_commit=False)

    def _add_missing_columns(self) -> None:
        existing = {c["name"] for c in inspect(self.engine).get_columns("inspections")}
        with self.engine.begin() as conn:
            for name, sql_type in _ADDED_COLUMNS.items():
                if name not in existing:
                    if self.engine.dialect.name == "sqlite":
                        sql_type = sql_type.replace(" WITH TIME ZONE", "")
                    conn.execute(text(f"ALTER TABLE inspections ADD COLUMN {name} {sql_type}"))

    # ---------------------------------------------------------------- write
    def add(self, *, image: Image.Image, overlay: Image.Image, **fields) -> Inspection:
        key = uuid.uuid4().hex
        image_file, overlay_file = f"{key}.png", f"{key}_overlay.png"
        image.save(self.files_dir / image_file)
        overlay.save(self.files_dir / overlay_file)
        advice = fields.pop("advice")
        record = Inspection(image_file=image_file, overlay_file=overlay_file,
                            advice_json=json.dumps(advice), **fields)
        with self._session() as s:
            s.add(record)
            s.commit()
        return record

    def record_review(self, inspection_id: int, label: str) -> Inspection | None:
        """Store an inspector's decision (OK or DEFECT) for an inspection."""
        with self._session() as s:
            record = s.get(Inspection, inspection_id)
            if record is None:
                return None
            record.review_label = label
            record.reviewed_at = datetime.now(timezone.utc)
            s.commit()
            return record

    def reviews(self, category: str, since: datetime | None = None) -> tuple[list[float], list[int]]:
        """Scores and inspector labels (1 = defect) of reviewed inspections."""
        query = select(Inspection.score, Inspection.review_label).where(
            Inspection.category == category, Inspection.review_label.is_not(None))
        if since is not None:
            query = query.where(Inspection.reviewed_at > since)
        with self._session() as s:
            rows = s.execute(query.order_by(Inspection.reviewed_at)).all()
        return [r[0] for r in rows], [int(r[1] == "DEFECT") for r in rows]

    def delete(self, inspection_id: int) -> bool:
        with self._session() as s:
            record = s.get(Inspection, inspection_id)
            if record is None:
                return False
            for name in (record.image_file, record.overlay_file):
                (self.files_dir / name).unlink(missing_ok=True)
            s.delete(record)
            s.commit()
            return True

    # ----------------------------------------------------------------- read
    def get(self, inspection_id: int) -> Inspection | None:
        with self._session() as s:
            return s.get(Inspection, inspection_id)

    def file_path(self, name: str) -> Path:
        return self.files_dir / name

    def list(self, *, limit: int = 50, offset: int = 0, category: str | None = None,
             verdict: str | None = None, severity: str | None = None,
             needs_review: bool = False) -> tuple[list[Inspection], int]:
        query = select(Inspection)
        if needs_review:
            query = query.where(Inspection.verdict == "UNSURE", Inspection.review_label.is_(None))
        if category:
            query = query.where(Inspection.category == category)
        if verdict:
            query = query.where(Inspection.verdict == verdict)
        if severity:
            query = query.where(Inspection.severity == severity)
        with self._session() as s:
            total = s.scalar(select(func.count()).select_from(query.subquery()))
            rows = s.scalars(query.order_by(Inspection.id.desc()).limit(limit).offset(offset))
            return list(rows), int(total or 0)

    def stats(self, days: int = 14) -> dict:
        with self._session() as s:
            total = s.scalar(select(func.count(Inspection.id))) or 0
            defects = s.scalar(select(func.count(Inspection.id))
                               .where(Inspection.verdict == "DEFECT")) or 0
            unsure = s.scalar(select(func.count(Inspection.id))
                              .where(Inspection.verdict == "UNSURE")) or 0
            avg_latency = s.scalar(select(func.avg(Inspection.latency_ms)))
            reviewed = s.scalar(select(func.count(Inspection.id))
                                .where(Inspection.review_label.is_not(None))) or 0
            awaiting = s.scalar(select(func.count(Inspection.id)).where(
                Inspection.verdict == "UNSURE", Inspection.review_label.is_(None))) or 0
            # Severity breakdown of parts judged defective (not those sent to review).
            by_severity = dict(s.execute(
                select(Inspection.severity, func.count())
                .where(Inspection.verdict == "DEFECT").group_by(Inspection.severity)).all())
            by_category = [
                {"category": c, "total": t, "defects": int(d or 0)}
                for c, t, d in s.execute(
                    select(Inspection.category, func.count(),
                           func.sum((Inspection.verdict == "DEFECT").cast(Integer)))
                    .group_by(Inspection.category).order_by(func.count().desc())).all()
            ]
            since = datetime.now(timezone.utc) - timedelta(days=days - 1)
            recent = s.execute(select(Inspection.created_at, Inspection.verdict)
                               .where(Inspection.created_at >= since.replace(
                                   hour=0, minute=0, second=0, microsecond=0))).all()

        # Group by day in Python: portable across SQLite and PostgreSQL.
        today = datetime.now(timezone.utc).date()
        daily = {today - timedelta(days=i): {"total": 0, "defects": 0, "unsure": 0}
                 for i in range(days)}
        for created, verdict in recent:
            day = created.date()
            if day in daily:
                daily[day]["total"] += 1
                daily[day]["defects"] += verdict == "DEFECT"
                daily[day]["unsure"] += verdict == "UNSURE"
        return {
            "total": total,
            "defects": defects,
            "defect_rate": (defects / total) if total else 0.0,
            "unsure": unsure,
            "reviewed": reviewed,
            "awaiting_review": awaiting,
            "review_rate": (unsure / total) if total else 0.0,
            "avg_latency_ms": float(avg_latency) if avg_latency is not None else None,
            "by_severity": {k: by_severity.get(k, 0) for k in ("none", "low", "medium", "high")},
            "by_category": by_category,
            "daily": [{"date": d.isoformat(), **v} for d, v in sorted(daily.items())],
        }
