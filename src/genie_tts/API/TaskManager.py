"""Asynchronous long-text TTS task queue and bounded artifact store."""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..Core.ModelOptimizer import is_low_memory_mode, trim_process_memory
from .AudioCodec import FORMAT_MIME_TYPES
from .SynthesisEngine import SynthesisEngine, split_text_sentences

logger = logging.getLogger(__name__)


@dataclass
class SynthesisTask:
    task_id: str
    voice_id: str
    reference_id: str
    text: str
    ref_config: Dict[str, str]
    response_format: str
    sample_rate: Optional[int]
    split_sentence: bool
    speed: float
    normalize: bool
    pause_ms: int
    sample_steps: Optional[int] = None
    cfg_rate: Optional[float] = None
    status: str = "queued"  # queued | processing | completed | failed | cancelled
    total_sentences: int = 0
    completed_sentences: int = 0
    duration_ms: int = 0
    synthesis_time_ms: int = 0
    rtf: float = 0.0
    effective_sample_rate: int = 32000
    audio_bytes: Optional[bytes] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    @property
    def progress(self) -> float:
        if self.status == "completed":
            return 1.0
        if self.total_sentences <= 0:
            return 0.0
        return round(min(1.0, self.completed_sentences / float(self.total_sentences)), 4)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "status": self.status,
            "voice_id": self.voice_id,
            "reference_id": self.reference_id,
            "format": self.response_format,
            "mime_type": FORMAT_MIME_TYPES.get(self.response_format, "application/octet-stream"),
            "sample_rate": self.effective_sample_rate,
            "text_length": len(self.text),
            "total_sentences": self.total_sentences,
            "completed_sentences": self.completed_sentences,
            "progress": self.progress,
            "duration_ms": self.duration_ms,
            "synthesis_time_ms": self.synthesis_time_ms,
            "rtf": self.rtf,
            "audio_size_bytes": len(self.audio_bytes) if self.audio_bytes is not None else 0,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "status_url": f"/v1/tasks/{self.task_id}",
            "audio_url": f"/v1/tasks/{self.task_id}/audio" if self.status == "completed" else None,
        }


class TaskManager:
    """Manages background long-text synthesis tasks with bounded LRU + TTL eviction."""

    def __init__(
        self,
        engine: SynthesisEngine,
        max_tasks: Optional[int] = None,
        ttl_seconds: Optional[int] = None,
        max_memory_bytes: Optional[int] = None,
    ) -> None:
        self._engine = engine
        low_mem = is_low_memory_mode()
        self._max_tasks = max_tasks or int(os.getenv("GENIE_MAX_TASKS", "20" if low_mem else "100"))
        self._ttl_seconds = ttl_seconds or int(os.getenv("GENIE_TASK_TTL_SECONDS", "900" if low_mem else "3600"))
        if max_memory_bytes is not None:
            self._max_memory_bytes = max(1024 * 1024, int(max_memory_bytes))
        else:
            default_mb = "64" if low_mem else "256"
            try:
                mb = max(1, int(os.getenv("GENIE_TASK_MAX_MEMORY_MB", default_mb)))
            except ValueError:
                mb = int(default_mb)
            self._max_memory_bytes = mb * 1024 * 1024
        self._lock = threading.RLock()
        self._tasks: "OrderedDict[str, SynthesisTask]" = OrderedDict()
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._worker: Optional[threading.Thread] = None

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._worker_loop,
                    name="genie-tts-task-worker",
                    daemon=True,
                )
                self._worker.start()

    def _total_audio_bytes_locked(self) -> int:
        return sum(len(t.audio_bytes) for t in self._tasks.values() if t.audio_bytes is not None)

    def stored_audio_bytes(self) -> int:
        with self._lock:
            return self._total_audio_bytes_locked()

    def _evict_expired_locked(self, protect_task_id: Optional[str] = None) -> int:
        freed_bytes = 0
        now = time.time()
        expired = [
            tid
            for tid, task in self._tasks.items()
            if tid != protect_task_id
            and task.status in {"completed", "failed", "cancelled"}
            and task.completed_at is not None
            and (now - task.completed_at) > self._ttl_seconds
        ]
        for tid in expired:
            removed = self._tasks.pop(tid, None)
            if removed is not None and removed.audio_bytes is not None:
                freed_bytes += len(removed.audio_bytes)

        while len(self._tasks) > self._max_tasks:
            # Prefer evicting oldest finished task
            evict_id = next(
                (
                    tid
                    for tid, task in self._tasks.items()
                    if tid != protect_task_id and task.status in {"completed", "failed", "cancelled"}
                ),
                None,
            )
            if evict_id is None:
                break
            removed = self._tasks.pop(evict_id, None)
            if removed is not None and removed.audio_bytes is not None:
                freed_bytes += len(removed.audio_bytes)

        # Enforce total audio memory ceiling across completed tasks
        while self._total_audio_bytes_locked() > self._max_memory_bytes:
            evict_id = next(
                (
                    tid
                    for tid, task in self._tasks.items()
                    if tid != protect_task_id
                    and task.status == "completed"
                    and task.audio_bytes is not None
                ),
                None,
            )
            if evict_id is None:
                break
            removed = self._tasks.pop(evict_id, None)
            if removed is not None and removed.audio_bytes is not None:
                freed_bytes += len(removed.audio_bytes)

        return freed_bytes

    def trim_completed(self, *, clear_all: bool = False) -> int:
        """Evict expired (or all finished) task audio payloads to reclaim RAM."""
        with self._lock:
            freed = self._evict_expired_locked()
            if clear_all:
                for tid in list(self._tasks.keys()):
                    task = self._tasks[tid]
                    if task.status in {"completed", "failed", "cancelled"}:
                        removed = self._tasks.pop(tid, None)
                        if removed is not None and removed.audio_bytes is not None:
                            freed += len(removed.audio_bytes)
        if freed > 0:
            trim_process_memory()
        return freed

    def submit(
        self,
        *,
        voice_id: str,
        reference_id: str,
        text: str,
        ref_config: Dict[str, str],
        response_format: str = "wav",
        sample_rate: Optional[int] = None,
        split_sentence: bool = True,
        speed: float = 1.0,
        normalize: bool = False,
        pause_ms: int = 0,
        sample_steps: Optional[int] = None,
        cfg_rate: Optional[float] = None,
    ) -> SynthesisTask:
        sentences = split_text_sentences(text, split_sentence=split_sentence)
        if not sentences:
            raise ValueError("Input text cannot be empty.")

        task_id = f"tts_{uuid.uuid4().hex[:16]}"
        task = SynthesisTask(
            task_id=task_id,
            voice_id=voice_id,
            reference_id=reference_id,
            text=text,
            ref_config=dict(ref_config),
            response_format=response_format,
            sample_rate=sample_rate,
            split_sentence=split_sentence,
            speed=speed,
            normalize=normalize,
            pause_ms=pause_ms,
            sample_steps=sample_steps,
            cfg_rate=cfg_rate,
            effective_sample_rate=int(sample_rate) if sample_rate is not None else 32000,
            total_sentences=len(sentences),
        )
        with self._lock:
            self._evict_expired_locked()
            self._tasks[task_id] = task
        self._ensure_worker()
        self._queue.put(task_id)
        return task

    def get(self, task_id: str) -> Optional[SynthesisTask]:
        with self._lock:
            self._evict_expired_locked()
            return self._tasks.get(task_id)

    def list_tasks(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            self._evict_expired_locked()
            recent = list(reversed(self._tasks.values()))[: max(1, min(limit, 200))]
            return [t.to_dict() for t in recent]

    def cancel_or_delete(self, task_id: str) -> Optional[str]:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            if task.status in {"queued", "processing"}:
                task.cancel_event.set()
                task.status = "cancelled"
                task.completed_at = time.time()
                return "cancelled"
            self._tasks.pop(task_id, None)
            return "deleted"

    def _worker_loop(self) -> None:
        while True:
            task_id = self._queue.get()
            try:
                with self._lock:
                    task = self._tasks.get(task_id)
                    if task is None or task.cancel_event.is_set() or task.status == "cancelled":
                        continue
                    task.status = "processing"
                    task.started_at = time.time()

                def on_progress(done: int, total: int, _sentence: str, _dur_ms: int) -> None:
                    with self._lock:
                        task.completed_sentences = done
                        task.total_sentences = total

                result = self._engine.synthesize(
                    voice_key=task.voice_id,
                    text=task.text,
                    ref_config=task.ref_config,
                    response_format=task.response_format,
                    sample_rate=task.sample_rate,
                    split_sentence=task.split_sentence,
                    speed=task.speed,
                    normalize=task.normalize,
                    pause_ms=task.pause_ms,
                    sample_steps=task.sample_steps,
                    cfg_rate=task.cfg_rate,
                    cancel_event=task.cancel_event,
                    on_sentence_done=on_progress,
                )

                with self._lock:
                    if task.cancel_event.is_set():
                        task.status = "cancelled"
                    else:
                        task.status = "completed"
                        task.audio_bytes = result.audio_bytes
                        task.effective_sample_rate = result.sample_rate
                        task.duration_ms = result.duration_ms
                        task.synthesis_time_ms = result.synthesis_time_ms
                        task.rtf = result.rtf
                        task.completed_sentences = max(task.completed_sentences, result.sentences)
                    task.completed_at = time.time()
                    self._evict_expired_locked(protect_task_id=task_id)
            except Exception as exc:
                logger.error("Async TTS task %s failed: %s", task_id, exc, exc_info=True)
                with self._lock:
                    task = self._tasks.get(task_id)
                    if task is not None:
                        if task.cancel_event.is_set():
                            task.status = "cancelled"
                        else:
                            task.status = "failed"
                            task.error = str(exc)
                        task.completed_at = time.time()
            finally:
                self._queue.task_done()
