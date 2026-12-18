"""用户特征、权限、RFID、开门日志。"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import numpy as np
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    LargeBinary,
    String,
    Text,
    create_engine,
    desc,
)
from sqlalchemy.orm import declarative_base, sessionmaker

from configs.config import DB, FEATURE_DIM

Base = declarative_base()


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(64), nullable=False, unique=True, index=True)
    rfid = Column(String(64), nullable=True, unique=True, index=True)
    role = Column(String(32), default="employee")
    allowed = Column(Boolean, default=True)
    feature = Column(LargeBinary, nullable=False)  # float32 bytes
    created_at = Column(DateTime, default=datetime.utcnow)


class AccessLog(Base):
    __tablename__ = "access_logs"
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, nullable=True)
    name = Column(String(64), nullable=True)
    result = Column(String(32), nullable=False)  # open / deny / stranger
    score = Column(Float, default=0.0)
    method = Column(String(32), default="face")  # face / face+rfid
    detail = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)


def _url() -> str:
    if DB["dialect"] == "mysql":
        return (
            f"mysql+pymysql://{DB['mysql_user']}:{DB['mysql_password']}"
            f"@{DB['mysql_host']}:{DB['mysql_port']}/{DB['mysql_database']}?charset=utf8mb4"
        )
    return f"sqlite:///{DB['sqlite_path']}"


engine = create_engine(_url(), future=True, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def init_db():
    Base.metadata.create_all(bind=engine)


def _feat_to_bytes(feat: np.ndarray) -> bytes:
    arr = np.asarray(feat, dtype=np.float32).reshape(-1)
    if arr.shape[0] != FEATURE_DIM:
        raise ValueError(f"feature dim {arr.shape[0]} != {FEATURE_DIM}")
    return arr.tobytes()


def _bytes_to_feat(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=np.float32).copy()


def upsert_user(name: str, feature: np.ndarray, rfid: str | None = None, role: str = "employee", allowed: bool = True) -> User:
    session = SessionLocal()
    try:
        user = session.query(User).filter(User.name == name).one_or_none()
        blob = _feat_to_bytes(feature)
        if user is None:
            user = User(name=name, feature=blob, rfid=rfid or None, role=role, allowed=allowed)
            session.add(user)
        else:
            user.feature = blob
            if rfid is not None:
                user.rfid = rfid or None
            user.role = role
            user.allowed = allowed
        session.commit()
        session.refresh(user)
        return user
    finally:
        session.close()


def list_users() -> list[User]:
    session = SessionLocal()
    try:
        return session.query(User).order_by(User.id).all()
    finally:
        session.close()


def get_gallery() -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    users = list_users()
    feats, meta = [], []
    for u in users:
        if not u.allowed:
            continue
        feats.append(_bytes_to_feat(u.feature))
        meta.append({"user_id": u.id, "name": u.name, "rfid": u.rfid, "role": u.role})
    return feats, meta


def get_user_by_rfid(rfid: str) -> User | None:
    session = SessionLocal()
    try:
        return session.query(User).filter(User.rfid == rfid).one_or_none()
    finally:
        session.close()


def delete_user(user_id: int) -> bool:
    session = SessionLocal()
    try:
        u = session.get(User, user_id)
        if not u:
            return False
        session.delete(u)
        session.commit()
        return True
    finally:
        session.close()


def add_log(
    result: str,
    user_id: int | None = None,
    name: str | None = None,
    score: float = 0.0,
    method: str = "face",
    detail: dict | None = None,
) -> AccessLog:
    session = SessionLocal()
    try:
        row = AccessLog(
            user_id=user_id,
            name=name,
            result=result,
            score=score,
            method=method,
            detail=json.dumps(detail or {}, ensure_ascii=False),
        )
        session.add(row)
        session.commit()
        session.refresh(row)
        return row
    finally:
        session.close()


def list_logs(limit: int = 50, offset: int = 0):
    session = SessionLocal()
    try:
        q = session.query(AccessLog).order_by(desc(AccessLog.id))
        total = q.count()
        rows = q.offset(offset).limit(limit).all()
        return total, rows
    finally:
        session.close()
