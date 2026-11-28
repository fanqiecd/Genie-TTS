"""Lightweight SQLite-backed persistence, API key governance, rate limiting, and local model discovery for the Genie-TTS Web Gateway."""

from __future__ import annotations

from collections import deque
import hashlib
import hmac
import json
import logging
import math
import os
import secrets
import sqlite3
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

ADMIN_COOKIE_NAME = "genie_admin_session"
KEY_PREFIX_TAG = "sk-genie-"

_REQUIRED_V2_FILES = frozenset(
    {
        "t2s_encoder_fp32.bin",
        "t2s_encoder_fp32.onnx",
        "t2s_first_stage_decoder_fp32.onnx",
        "t2s_shared_fp16.bin",
        "t2s_stage_decoder_fp32.onnx",
        "vits_fp16.bin",
        "vits_fp32.onnx",
    }
)
_REQUIRED_V4V5_FILES = frozenset(
    {
        "t2s_encoder_fp32.bin",
        "t2s_encoder_fp32.onnx",
        "t2s_first_stage_decoder_fp32.onnx",
        "t2s_shared_fp16.bin",
        "t2s_stage_decoder_fp32.onnx",
        "v4_ref_enc_fp32.onnx",
        "v4_ref_enc_fp16.bin",
        "v4_encp_fp32.onnx",
        "v4_encp_fp16.bin",
        "cfm_cond_fp32.onnx",
        "cfm_cond_fp16.bin",
        "cfm_dit_fp32.onnx",
        "cfm_dit_fp16.bin",
        "model_config.json",
    }
)


def _hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def mask_api_key(raw_key: str) -> str:
    """Produce a compact masked representation such as `sk-genie-ab12...ef89`."""
    s = raw_key.strip()
    if len(s) <= 10:
        return s[:2] + "••••" + s[-2:] if len(s) >= 4 else "••••"
    if s.startswith(KEY_PREFIX_TAG) and len(s) >= len(KEY_PREFIX_TAG) + 8:
        body = s[len(KEY_PREFIX_TAG) :]
        return f"{KEY_PREFIX_TAG}{body[:4]}...{body[-4:]}"
    return f"{s[:4]}...{s[-4:]}"


def _resolve_default_db_path() -> str:
    explicit = os.getenv("GENIE_GATEWAY_DB_PATH", "").strip()
    if explicit:
        return os.path.abspath(explicit)
    data_dir = os.getenv("GENIE_DATA_DIR", "").strip()
    if data_dir:
        return os.path.abspath(os.path.join(data_dir, "gateway.db"))
    return os.path.abspath(os.path.join("GenieData", "gateway.db"))


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, min(maximum, int(raw)))
    except ValueError:
        return default


def get_admin_password() -> str:
    """Return configured admin password from `GENIE_ADMIN_PASSWORD` (empty string means local/open mode)."""
    return os.getenv("GENIE_ADMIN_PASSWORD", "").strip()


def is_admin_protected() -> bool:
    """True when `GENIE_ADMIN_PASSWORD` is configured and admin endpoints require unlocking."""
    return bool(get_admin_password())


class GatewayStore:
    """Thread-safe SQLite store for API keys, gateway settings, rate limits, and request logs."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._active_path: Optional[str] = None
        self._has_any_keys_cache: Optional[bool] = None
        self._insert_counter: int = 0
        self._rpm_buckets: Dict[str, Deque[float]] = {}

    def _get_conn(self) -> sqlite3.Connection:
        target_path = _resolve_default_db_path()
        if self._conn is not None and self._active_path == target_path:
            return self._conn

        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
            self._has_any_keys_cache = None

        parent = os.path.dirname(target_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        conn = sqlite3.connect(target_path, check_same_thread=False, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        self._init_schema(conn)
        self._conn = conn
        self._active_path = target_path
        self._has_any_keys_cache = None
        return conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
                self._active_path = None
                self._has_any_keys_cache = None
            self._rpm_buckets.clear()

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS api_keys (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                key_value TEXT NOT NULL,
                key_hash TEXT NOT NULL UNIQUE,
                key_prefix TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                rpm_limit INTEGER NOT NULL DEFAULT 0,
                request_count INTEGER NOT NULL DEFAULT 0,
                char_count INTEGER NOT NULL DEFAULT 0,
                audio_ms INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                last_used_at REAL
            );
            CREATE INDEX IF NOT EXISTS idx_api_keys_hash ON api_keys(key_hash);

            CREATE TABLE IF NOT EXISTS gateway_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS request_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at REAL NOT NULL,
                source TEXT NOT NULL,
                key_id TEXT,
                key_name TEXT,
                client_ip TEXT,
                endpoint TEXT NOT NULL,
                voice_id TEXT,
                response_format TEXT,
                sample_rate INTEGER,
                char_count INTEGER NOT NULL DEFAULT 0,
                audio_ms INTEGER NOT NULL DEFAULT 0,
                latency_ms INTEGER NOT NULL DEFAULT 0,
                status_code INTEGER NOT NULL,
                error_message TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_request_logs_created ON request_logs(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_request_logs_key ON request_logs(key_id);
            """
        )
        conn.commit()

    # ------------------------------------------------------------------
    # Admin session signing & verification
    # ------------------------------------------------------------------

    def _get_session_secret(self) -> str:
        env_secret = os.getenv("GENIE_ADMIN_SECRET", "").strip()
        if env_secret:
            return env_secret
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT value FROM gateway_settings WHERE key = 'session_secret'"
            ).fetchone()
            if row is not None and row["value"]:
                return str(row["value"])
            generated = secrets.token_hex(32)
            conn.execute(
                "INSERT OR REPLACE INTO gateway_settings (key, value) VALUES ('session_secret', ?)",
                (generated,),
            )
            conn.commit()
            return generated

    @staticmethod
    def _password_fingerprint(password: str) -> str:
        return hashlib.sha256(f"genie-admin:{password}".encode("utf-8")).hexdigest()[:16]

    def verify_admin_password(self, candidate: Optional[str]) -> bool:
        expected = get_admin_password()
        if not expected:
            return True
        if not candidate:
            return False
        return hmac.compare_digest(candidate.strip(), expected)

    def create_admin_session_token(self, ttl_seconds: int = 7 * 86400) -> str:
        password = get_admin_password()
        exp = int(time.time()) + max(60, int(ttl_seconds))
        fp = self._password_fingerprint(password)
        payload = f"{exp}.{fp}"
        sig = hmac.new(
            self._get_session_secret().encode("utf-8"),
            payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return f"{payload}.{sig}"

    def verify_admin_session_token(self, token: Optional[str]) -> bool:
        if not is_admin_protected():
            return True
        if not token:
            return False
        parts = token.strip().split(".")
        if len(parts) != 3:
            return False
        exp_str, fp, provided_sig = parts
        try:
            exp = int(exp_str)
        except ValueError:
            return False
        if exp < int(time.time()):
            return False
        expected_fp = self._password_fingerprint(get_admin_password())
        if not hmac.compare_digest(fp, expected_fp):
            return False
        payload = f"{exp_str}.{fp}"
        expected_sig = hmac.new(
            self._get_session_secret().encode("utf-8"),
            payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return hmac.compare_digest(provided_sig, expected_sig)

    # ------------------------------------------------------------------
    # Gateway settings
    # ------------------------------------------------------------------

    def get_settings(self) -> Dict[str, Any]:
        default_allow_guest = _env_bool("GENIE_ALLOW_GUEST_PLAYGROUND", True)
        default_guest_rpm = _env_int("GENIE_GUEST_RPM_LIMIT", 12, 1, 600)
        default_guest_chars = _env_int("GENIE_GUEST_MAX_CHARS", 200, 10, 5000)
        default_log_max = _env_int("GENIE_LOG_MAX_ROWS", 1000, 50, 50000)

        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                "SELECT key, value FROM gateway_settings WHERE key != 'session_secret'"
            ).fetchall()
            stored = {str(r["key"]): str(r["value"]) for r in rows}

        def _parse_bool(key: str, default: bool) -> bool:
            if key not in stored:
                return default
            return stored[key].strip().lower() in {"1", "true", "yes", "on"}

        def _parse_int(key: str, default: int, lo: int, hi: int) -> int:
            if key not in stored:
                return default
            try:
                return max(lo, min(hi, int(stored[key])))
            except ValueError:
                return default

        return {
            "allow_guest_playground": _parse_bool("allow_guest_playground", default_allow_guest),
            "guest_rpm_limit": _parse_int("guest_rpm_limit", default_guest_rpm, 1, 600),
            "guest_max_chars": _parse_int("guest_max_chars", default_guest_chars, 10, 5000),
            "log_max_rows": _parse_int("log_max_rows", default_log_max, 50, 50000),
        }

    def update_settings(
        self,
        *,
        allow_guest_playground: Optional[bool] = None,
        guest_rpm_limit: Optional[int] = None,
        guest_max_chars: Optional[int] = None,
        log_max_rows: Optional[int] = None,
    ) -> Dict[str, Any]:
        updates: Dict[str, str] = {}
        if allow_guest_playground is not None:
            updates["allow_guest_playground"] = "1" if allow_guest_playground else "0"
        if guest_rpm_limit is not None:
            updates["guest_rpm_limit"] = str(max(1, min(600, int(guest_rpm_limit))))
        if guest_max_chars is not None:
            updates["guest_max_chars"] = str(max(10, min(5000, int(guest_max_chars))))
        if log_max_rows is not None:
            updates["log_max_rows"] = str(max(50, min(50000, int(log_max_rows))))

        if updates:
            with self._lock:
                conn = self._get_conn()
                for k, v in updates.items():
                    conn.execute(
                        "INSERT OR REPLACE INTO gateway_settings (key, value) VALUES (?, ?)",
                        (k, v),
                    )
                conn.commit()
                if "log_max_rows" in updates:
                    self._prune_logs_locked(conn, int(updates["log_max_rows"]))
        return self.get_settings()

    # ------------------------------------------------------------------
    # API Key CRUD & fast verification
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_key_dict(row: sqlite3.Row, include_value: bool = True) -> Dict[str, Any]:
        item: Dict[str, Any] = {
            "id": row["id"],
            "name": row["name"],
            "key_prefix": row["key_prefix"],
            "enabled": bool(row["enabled"]),
            "rpm_limit": int(row["rpm_limit"] or 0),
            "request_count": int(row["request_count"] or 0),
            "char_count": int(row["char_count"] or 0),
            "audio_ms": int(row["audio_ms"] or 0),
            "created_at": float(row["created_at"]),
            "last_used_at": float(row["last_used_at"]) if row["last_used_at"] is not None else None,
        }
        if include_value:
            item["key_value"] = row["key_value"]
        return item

    def has_any_keys(self) -> bool:
        with self._lock:
            target_path = _resolve_default_db_path()
            if self._active_path == target_path and self._has_any_keys_cache is not None:
                return self._has_any_keys_cache
            # Avoid creating an empty DB file just to check whether keys exist when none have been created yet.
            if self._conn is None and not os.path.isfile(target_path):
                return False
            conn = self._get_conn()
            row = conn.execute("SELECT 1 FROM api_keys LIMIT 1").fetchone()
            self._has_any_keys_cache = row is not None
            return self._has_any_keys_cache

    def create_key(self, name: str, *, rpm_limit: int = 0) -> Dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Key name cannot be empty.")
        if len(clean_name) > 80:
            raise ValueError("Key name must be 80 characters or fewer.")
        clean_rpm = max(0, min(6000, int(rpm_limit or 0)))

        key_id = f"key_{secrets.token_hex(6)}"
        raw_key = f"{KEY_PREFIX_TAG}{secrets.token_hex(20)}"
        key_hash = _hash_key(raw_key)
        key_prefix = mask_api_key(raw_key)
        now = time.time()

        with self._lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT INTO api_keys (id, name, key_value, key_hash, key_prefix, enabled, rpm_limit, created_at)
                VALUES (?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (key_id, clean_name, raw_key, key_hash, key_prefix, clean_rpm, now),
            )
            conn.commit()
            self._has_any_keys_cache = True
            row = conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()
            assert row is not None
            return self._row_to_key_dict(row, include_value=True)

    def list_keys(self, *, include_value: bool = True) -> List[Dict[str, Any]]:
        with self._lock:
            target_path = _resolve_default_db_path()
            if self._conn is None and not os.path.isfile(target_path):
                return []
            conn = self._get_conn()
            rows = conn.execute(
                "SELECT * FROM api_keys ORDER BY created_at DESC"
            ).fetchall()
            return [self._row_to_key_dict(r, include_value=include_value) for r in rows]

    def update_key(
        self,
        key_id: str,
        *,
        name: Optional[str] = None,
        enabled: Optional[bool] = None,
        rpm_limit: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        fields: List[str] = []
        params: List[Any] = []
        if name is not None:
            clean_name = name.strip()
            if not clean_name:
                raise ValueError("Key name cannot be empty.")
            if len(clean_name) > 80:
                raise ValueError("Key name must be 80 characters or fewer.")
            fields.append("name = ?")
            params.append(clean_name)
        if enabled is not None:
            fields.append("enabled = ?")
            params.append(1 if enabled else 0)
        if rpm_limit is not None:
            fields.append("rpm_limit = ?")
            params.append(max(0, min(6000, int(rpm_limit))))

        with self._lock:
            conn = self._get_conn()
            existing = conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()
            if existing is None:
                return None
            if fields:
                params.append(key_id)
                conn.execute(f"UPDATE api_keys SET {', '.join(fields)} WHERE id = ?", params)
                conn.commit()
            row = conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()
            return self._row_to_key_dict(row, include_value=True) if row is not None else None

    def delete_key(self, key_id: str) -> bool:
        with self._lock:
            conn = self._get_conn()
            cur = conn.execute("DELETE FROM api_keys WHERE id = ?", (key_id,))
            conn.commit()
            if cur.rowcount > 0:
                row = conn.execute("SELECT 1 FROM api_keys LIMIT 1").fetchone()
                self._has_any_keys_cache = row is not None
                self._rpm_buckets.pop(f"key:{key_id}", None)
                return True
            return False

    def verify_db_key(self, candidate: Optional[str]) -> Optional[Dict[str, Any]]:
        if not candidate:
            return None
        key_hash = _hash_key(candidate)
        with self._lock:
            target_path = _resolve_default_db_path()
            if self._conn is None and not os.path.isfile(target_path):
                return None
            conn = self._get_conn()
            row = conn.execute(
                "SELECT id, name, key_value, key_prefix, enabled, rpm_limit FROM api_keys WHERE key_hash = ?",
                (key_hash,),
            ).fetchone()
            if row is None or not bool(row["enabled"]):
                return None
            if not hmac.compare_digest(str(row["key_value"]), candidate):
                return None
            return {
                "id": str(row["id"]),
                "name": str(row["name"]),
                "key_prefix": str(row["key_prefix"]),
                "rpm_limit": int(row["rpm_limit"] or 0),
                "source": "db",
            }

    # ------------------------------------------------------------------
    # Sliding-window RPM rate limiter (per DB key & per guest IP)
    # ------------------------------------------------------------------

    def check_rate_limit(self, bucket: str, rpm_limit: int) -> Tuple[bool, int]:
        """Return `(allowed, retry_after_seconds)` for a 60-second sliding window."""
        if rpm_limit <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            dq = self._rpm_buckets.get(bucket)
            if dq is None:
                dq = deque()
                self._rpm_buckets[bucket] = dq
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= rpm_limit:
                retry_after = max(1, int(math.ceil(60.0 - (now - dq[0]))))
                return False, retry_after
            dq.append(now)
            # Opportunistic cleanup to keep bucket dict bounded under high IP churn
            if len(self._rpm_buckets) > 2048:
                stale = [k for k, v in self._rpm_buckets.items() if not v or v[-1] <= cutoff]
                for k in stale[:512]:
                    self._rpm_buckets.pop(k, None)
            return True, 0

    def reset_rate_limits(self) -> None:
        with self._lock:
            self._rpm_buckets.clear()

    # ------------------------------------------------------------------
    # Request logging & lightweight usage stats
    # ------------------------------------------------------------------

    def _prune_logs_locked(self, conn: sqlite3.Connection, max_rows: int) -> None:
        conn.execute(
            """
            DELETE FROM request_logs
            WHERE id NOT IN (
                SELECT id FROM request_logs ORDER BY id DESC LIMIT ?
            )
            """,
            (max(50, int(max_rows)),),
        )
        conn.commit()

    def record_request(
        self,
        *,
        source: str,
        endpoint: str,
        status_code: int,
        key_id: Optional[str] = None,
        key_name: Optional[str] = None,
        client_ip: Optional[str] = None,
        voice_id: Optional[str] = None,
        response_format: Optional[str] = None,
        sample_rate: Optional[int] = None,
        char_count: int = 0,
        audio_ms: int = 0,
        latency_ms: int = 0,
        error_message: Optional[str] = None,
    ) -> None:
        now = time.time()
        clean_err = error_message[:300] if error_message else None
        try:
            with self._lock:
                conn = self._get_conn()
                conn.execute(
                    """
                    INSERT INTO request_logs (
                        created_at, source, key_id, key_name, client_ip, endpoint,
                        voice_id, response_format, sample_rate, char_count, audio_ms,
                        latency_ms, status_code, error_message
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now,
                        source,
                        key_id,
                        key_name,
                        client_ip,
                        endpoint,
                        voice_id,
                        response_format,
                        int(sample_rate) if sample_rate is not None else None,
                        max(0, int(char_count)),
                        max(0, int(audio_ms)),
                        max(0, int(latency_ms)),
                        int(status_code),
                        clean_err,
                    ),
                )
                if key_id and key_id.startswith("key_") and 200 <= int(status_code) < 400:
                    conn.execute(
                        """
                        UPDATE api_keys
                        SET request_count = request_count + 1,
                            char_count = char_count + ?,
                            audio_ms = audio_ms + ?,
                            last_used_at = ?
                        WHERE id = ?
                        """,
                        (max(0, int(char_count)), max(0, int(audio_ms)), now, key_id),
                    )
                conn.commit()

                self._insert_counter += 1
                if self._insert_counter % 25 == 0:
                    row = conn.execute(
                        "SELECT value FROM gateway_settings WHERE key = 'log_max_rows'"
                    ).fetchone()
                    max_rows = int(row["value"]) if row is not None else _env_int("GENIE_LOG_MAX_ROWS", 1000, 50, 50000)
                    self._prune_logs_locked(conn, max_rows)
        except Exception as exc:
            logger.debug("Failed to record gateway request log: %s", exc)

    def list_logs(
        self,
        *,
        key_id: Optional[str] = None,
        voice_id: Optional[str] = None,
        source: Optional[str] = None,
        status_group: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        safe_limit = max(1, min(200, int(limit)))
        safe_offset = max(0, int(offset))
        where: List[str] = []
        params: List[Any] = []

        if key_id:
            where.append("key_id = ?")
            params.append(key_id.strip())
        if voice_id:
            where.append("LOWER(voice_id) = ?")
            params.append(voice_id.strip().lower())
        if source:
            where.append("source = ?")
            params.append(source.strip().lower())
        if status_group == "2xx":
            where.append("status_code >= 200 AND status_code < 300")
        elif status_group == "4xx":
            where.append("status_code >= 400 AND status_code < 500")
        elif status_group == "5xx":
            where.append("status_code >= 500")
        elif status_group == "error":
            where.append("status_code >= 400")

        clause = f"WHERE {' AND '.join(where)}" if where else ""
        with self._lock:
            target_path = _resolve_default_db_path()
            if self._conn is None and not os.path.isfile(target_path):
                return {"total": 0, "limit": safe_limit, "offset": safe_offset, "logs": []}
            conn = self._get_conn()
            total_row = conn.execute(f"SELECT COUNT(*) AS c FROM request_logs {clause}", params).fetchone()
            total = int(total_row["c"]) if total_row is not None else 0
            rows = conn.execute(
                f"SELECT * FROM request_logs {clause} ORDER BY id DESC LIMIT ? OFFSET ?",
                [*params, safe_limit, safe_offset],
            ).fetchall()

        items = [
            {
                "id": int(r["id"]),
                "created_at": float(r["created_at"]),
                "source": r["source"],
                "key_id": r["key_id"],
                "key_name": r["key_name"],
                "client_ip": r["client_ip"],
                "endpoint": r["endpoint"],
                "voice_id": r["voice_id"],
                "response_format": r["response_format"],
                "sample_rate": r["sample_rate"],
                "char_count": int(r["char_count"] or 0),
                "audio_ms": int(r["audio_ms"] or 0),
                "latency_ms": int(r["latency_ms"] or 0),
                "status_code": int(r["status_code"]),
                "error_message": r["error_message"],
            }
            for r in rows
        ]
        return {"total": total, "limit": safe_limit, "offset": safe_offset, "logs": items}

    def clear_logs(self) -> int:
        with self._lock:
            target_path = _resolve_default_db_path()
            if self._conn is None and not os.path.isfile(target_path):
                return 0
            conn = self._get_conn()
            cur = conn.execute("DELETE FROM request_logs")
            conn.commit()
            return int(cur.rowcount or 0)

    def get_usage_summary(self) -> Dict[str, Any]:
        # Local day start (midnight)
        now = time.time()
        lt = time.localtime(now)
        today_start = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, lt.tm_wday, lt.tm_yday, lt.tm_isdst))

        with self._lock:
            target_path = _resolve_default_db_path()
            if self._conn is None and not os.path.isfile(target_path):
                return {
                    "total_keys": 0,
                    "active_keys": 0,
                    "today_requests": 0,
                    "today_chars": 0,
                    "today_audio_ms": 0,
                    "today_errors": 0,
                    "total_requests": 0,
                    "total_chars": 0,
                    "total_audio_ms": 0,
                    "db_path": target_path,
                }
            conn = self._get_conn()
            k_row = conn.execute(
                "SELECT COUNT(*) AS total_k, COALESCE(SUM(CASE WHEN enabled = 1 THEN 1 ELSE 0 END), 0) AS active_k FROM api_keys"
            ).fetchone()
            all_row = conn.execute(
                "SELECT COUNT(*) AS reqs, COALESCE(SUM(char_count), 0) AS chars, COALESCE(SUM(audio_ms), 0) AS audio_ms FROM request_logs"
            ).fetchone()
            day_row = conn.execute(
                """
                SELECT COUNT(*) AS reqs,
                       COALESCE(SUM(char_count), 0) AS chars,
                       COALESCE(SUM(audio_ms), 0) AS audio_ms,
                       COALESCE(SUM(CASE WHEN status_code >= 400 THEN 1 ELSE 0 END), 0) AS errs
                FROM request_logs
                WHERE created_at >= ?
                """,
                (today_start,),
            ).fetchone()

        return {
            "total_keys": int(k_row["total_k"]) if k_row else 0,
            "active_keys": int(k_row["active_k"]) if k_row else 0,
            "today_requests": int(day_row["reqs"]) if day_row else 0,
            "today_chars": int(day_row["chars"]) if day_row else 0,
            "today_audio_ms": int(day_row["audio_ms"]) if day_row else 0,
            "today_errors": int(day_row["errs"]) if day_row else 0,
            "total_requests": int(all_row["reqs"]) if all_row else 0,
            "total_chars": int(all_row["chars"]) if all_row else 0,
            "total_audio_ms": int(all_row["audio_ms"]) if all_row else 0,
            "db_path": target_path,
        }


# ---------------------------------------------------------------------------
# Local CharacterModels/ directory discovery
# ---------------------------------------------------------------------------

def get_character_models_root() -> str:
    env_dir = os.getenv("GENIE_CHARACTER_MODELS_DIR", "").strip()
    if env_dir:
        return os.path.abspath(env_dir)
    return os.path.abspath("CharacterModels")


def _inspect_onnx_model_dir(model_dir: str) -> Optional[Dict[str, Any]]:
    """Inspect a candidate local ONNX directory and return architecture/size metadata if valid."""
    try:
        entries = list(os.scandir(model_dir))
    except OSError:
        return None
    files = {e.name: e for e in entries if e.is_file()}
    file_names = set(files.keys())

    is_v4v5 = _REQUIRED_V4V5_FILES.issubset(file_names)
    is_v2 = _REQUIRED_V2_FILES.issubset(file_names)
    if not (is_v4v5 or is_v2):
        return None

    model_type = "v2"
    sample_rate = 32000
    language_hint: Optional[str] = None

    cfg_path = os.path.join(model_dir, "model_config.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as fh:
                cfg = json.load(fh)
            if cfg.get("model_type"):
                model_type = str(cfg["model_type"])
            if cfg.get("sample_rate"):
                sample_rate = int(cfg["sample_rate"])
        except Exception:
            if is_v4v5:
                model_type = "v5turbo"
                sample_rate = 48000
    elif is_v4v5:
        model_type = "v5turbo"
        sample_rate = 48000

    meta_path = os.path.join(model_dir, "model_meta.json")
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            if not is_v4v5 and meta.get("model_type"):
                model_type = str(meta["model_type"])
            if meta.get("sample_rate"):
                sample_rate = int(meta["sample_rate"])
            if meta.get("language"):
                language_hint = str(meta["language"])
        except Exception:
            pass

    if not is_v4v5 and model_type == "v2" and "prompt_encoder_fp32.onnx" in file_names:
        model_type = "v2ProPlus"

    total_bytes = 0
    for e in files.values():
        try:
            total_bytes += e.stat().st_size
        except OSError:
            pass

    return {
        "model_dir": os.path.abspath(model_dir),
        "model_type": model_type,
        "sample_rate": sample_rate,
        "language_hint": language_hint,
        "disk_size_mb": round(total_bytes / 1048576.0, 1),
        "vocoder_bundled": ("vocoder_fp32.onnx" in file_names and "vocoder_fp16.bin" in file_names),
    }


def scan_local_character_models(
    root_dir: Optional[str] = None,
    loaded_paths: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Scan `CharacterModels/` (1–2 levels deep) for converted Genie ONNX model directories."""
    base = os.path.abspath(root_dir) if root_dir else get_character_models_root()
    if not os.path.isdir(base):
        return []

    norm_loaded = {
        os.path.normcase(os.path.abspath(p)): vk
        for vk, p in (loaded_paths or {}).items()
        if p
    }

    discovered: List[Dict[str, Any]] = []
    seen_dirs: set[str] = set()

    def _try_add(candidate_dir: str, rel_name: str) -> None:
        norm = os.path.normcase(os.path.abspath(candidate_dir))
        if norm in seen_dirs:
            return
        info = _inspect_onnx_model_dir(candidate_dir)
        if info is None:
            return
        seen_dirs.add(norm)
        loaded_as = norm_loaded.get(norm)
        slug = rel_name.replace("\\", "/").split("/")[-1].strip().lower()
        discovered.append(
            {
                "dir_name": rel_name.replace("\\", "/"),
                "suggested_voice_id": loaded_as or slug,
                "loaded": loaded_as is not None,
                "loaded_voice_id": loaded_as,
                **info,
            }
        )

    try:
        top_entries = sorted(os.scandir(base), key=lambda e: e.name.lower())
    except OSError:
        return []

    for entry in top_entries:
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        # Direct folder (e.g. CharacterModels/my_v5turbo/)
        before = len(discovered)
        _try_add(entry.path, entry.name)
        if len(discovered) > before:
            continue
        # Predefined / nested layout (e.g. CharacterModels/v2ProPlus/mika/tts_models or CharacterModels/mika/tts_models)
        tts_sub = os.path.join(entry.path, "tts_models")
        if os.path.isdir(tts_sub):
            _try_add(tts_sub, entry.name)
            continue
        try:
            sub_entries = sorted(os.scandir(entry.path), key=lambda e: e.name.lower())
        except OSError:
            continue
        for sub in sub_entries:
            if not sub.is_dir() or sub.name.startswith("."):
                continue
            rel = os.path.join(entry.name, sub.name)
            before_sub = len(discovered)
            _try_add(sub.path, rel)
            if len(discovered) == before_sub:
                sub_tts = os.path.join(sub.path, "tts_models")
                if os.path.isdir(sub_tts):
                    _try_add(sub_tts, rel)

    return discovered


gateway_store = GatewayStore()
