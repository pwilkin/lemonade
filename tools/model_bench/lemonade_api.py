import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import requests


class LemonadeError(RuntimeError):
    pass


@dataclass
class StreamResult:
    ok: bool
    error: Optional[str] = None
    status: Optional[int] = None
    t_start: float = 0.0
    t_first_token: Optional[float] = None
    t_last_token: Optional[float] = None
    t_end: float = 0.0
    content: str = ""
    reasoning: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    finish_reason: Optional[str] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    token_chunks: int = 0
    timings: Dict[str, Any] = field(default_factory=dict)

    @property
    def ttft(self) -> Optional[float]:
        if self.t_first_token is None:
            return None
        return self.t_first_token - self.t_start

    @property
    def latency(self) -> float:
        return self.t_end - self.t_start

    @property
    def output_tokens(self) -> int:
        if self.completion_tokens:
            return self.completion_tokens
        return self.token_chunks

    @property
    def client_decode_tps(self) -> Optional[float]:
        n = self.output_tokens
        if self.t_first_token is None or self.t_last_token is None or n < 2:
            return None
        span = self.t_last_token - self.t_first_token
        return (n - 1) / span if span > 0 else None


class Lemonade:
    def __init__(
        self,
        base_url: str,
        api_key: Optional[str] = None,
        chat_prefix: str = "/api/v1",
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.chat_prefix = "/" + chat_prefix.strip("/")
        self._local = threading.local()

    @property
    def session(self) -> requests.Session:
        s = getattr(self._local, "session", None)
        if s is None:
            s = requests.Session()
            if self.api_key:
                s.headers["Authorization"] = f"Bearer {self.api_key}"
            self._local.session = s
        return s

    def url(self, path: str) -> str:
        return f"{self.base_url}/api/v1/{path.lstrip('/')}"

    def get(self, path: str, timeout: float = 60) -> Any:
        r = self.session.get(self.url(path), timeout=timeout)
        if r.status_code >= 400:
            raise LemonadeError(f"GET {path}: HTTP {r.status_code}: {r.text[:2000]}")
        return r.json()

    def post(self, path: str, body: Dict[str, Any], timeout: float = 3600) -> Any:
        r = self.session.post(self.url(path), json=body, timeout=timeout)
        if r.status_code >= 400:
            raise LemonadeError(f"POST {path}: HTTP {r.status_code}: {r.text[:4000]}")
        try:
            return r.json()
        except ValueError:
            return {"raw": r.text}

    def health(self) -> Dict[str, Any]:
        return self.get("health")

    def stats(self) -> Dict[str, Any]:
        return self.get("stats")

    def system_info(self) -> Dict[str, Any]:
        return self.get("system-info")

    def wait_ready(self, timeout: float = 120) -> None:
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            try:
                self.health()
                return
            except Exception as e:
                last = e
                time.sleep(2)
        raise LemonadeError(f"server not ready after {timeout}s: {last}")

    def unload_all(self) -> None:
        self.post("unload", {}, timeout=600)

    def load(self, model: str, options: Dict[str, Any], timeout: float = 7200) -> None:
        body = {"model_name": model}
        body.update(options)
        self.post("load", body, timeout=timeout)

    def loaded_entry(self, model: str) -> Optional[Dict[str, Any]]:
        for entry in self.health().get("all_models_loaded", []) or []:
            if entry.get("model_name") == model:
                return entry
        return None

    def chat_stream(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        max_tokens: Optional[int] = None,
        extra: Optional[Dict[str, Any]] = None,
        timeout: float = 3600,
    ) -> StreamResult:
        body: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if extra:
            body.update(extra)
        res = StreamResult(ok=False, t_start=time.perf_counter())
        try:
            with self.session.post(
                f"{self.base_url}{self.chat_prefix}/chat/completions",
                json=body,
                stream=True,
                timeout=(30, timeout),
            ) as r:
                res.status = r.status_code
                if r.status_code >= 400:
                    res.error = f"HTTP {r.status_code}: {r.text[:2000]}"
                    res.t_end = time.perf_counter()
                    return res
                self._consume_sse(r, res)
            res.ok = res.error is None
        except Exception as e:
            res.error = f"{type(e).__name__}: {e}"
        res.t_end = time.perf_counter()
        return res

    @staticmethod
    def _consume_sse(r: requests.Response, res: StreamResult) -> None:
        tool_calls: Dict[int, Dict[str, Any]] = {}
        for raw_bytes in r.iter_lines():
            raw = raw_bytes.decode("utf-8", errors="replace")
            if not raw or not raw.startswith("data:"):
                continue
            data = raw[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except ValueError:
                continue
            if "error" in chunk and not chunk.get("choices"):
                res.error = json.dumps(chunk["error"])[:2000]
                break
            now = time.perf_counter()
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = delta.get("content") or ""
                thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                calls = delta.get("tool_calls") or []
                if piece or thought or calls:
                    if res.t_first_token is None:
                        res.t_first_token = now
                    res.t_last_token = now
                    res.token_chunks += 1
                res.content += piece
                res.reasoning += thought
                for call in calls:
                    slot = tool_calls.setdefault(
                        call.get("index", 0), {"name": "", "arguments": ""}
                    )
                    fn = call.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
                if choice.get("finish_reason"):
                    res.finish_reason = choice["finish_reason"]
            usage = chunk.get("usage")
            if usage:
                res.prompt_tokens = usage.get("prompt_tokens", res.prompt_tokens)
                res.completion_tokens = usage.get(
                    "completion_tokens", res.completion_tokens
                )
                details = usage.get("prompt_tokens_details") or {}
                if details.get("cached_tokens") is not None:
                    res.cached_tokens = details["cached_tokens"]
            timings = chunk.get("timings")
            if isinstance(timings, dict):
                res.timings.update(timings)
        res.tool_calls = [tool_calls[k] for k in sorted(tool_calls)]

    def chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        max_tokens: Optional[int] = None,
        extra: Optional[Dict[str, Any]] = None,
        timeout: float = 3600,
        retries: int = 3,
    ) -> StreamResult:
        last = None
        for attempt in range(retries + 1):
            res = self.chat_stream(model, messages, max_tokens, extra, timeout)
            if res.ok:
                return res
            last = res
            if res.status is not None and 400 <= res.status < 500 and res.status != 429:
                return res
            time.sleep(min(60, 5 * 2**attempt))
        return last
