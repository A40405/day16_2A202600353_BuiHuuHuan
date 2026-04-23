from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal, Optional
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener, urlopen

from .prompts import ACTOR_SYSTEM, EVALUATOR_SYSTEM, REFLECTOR_SYSTEM
from .schemas import JudgeResult, QAExample, ReflectionEntry
from .utils import normalize_answer

from . import mock_runtime as _mock


@dataclass(frozen=True)
class LLMUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return int(self.prompt_tokens) + int(self.completion_tokens)


@dataclass(frozen=True)
class LLMResponse:
    text: str
    usage: LLMUsage
    latency_ms: int


class LLMClient:
    def chat(self, *, messages: list[dict[str, str]], max_tokens: int, temperature: float) -> LLMResponse:
        raise NotImplementedError


class GitHubModelsClient(LLMClient):
    _last_request_time: float = 0.0

    def __init__(
        self,
        *,
        token: str,
        model: str,
        endpoint: str = "https://models.github.ai/inference/chat/completions",
        api_version: str = "2026-03-10",
        timeout_seconds: int = 120,
        max_retries: int = 5,
        backoff_seconds: float = 5.0,
        min_interval_seconds: float = 1.0,
    ) -> None:
        self._token = token
        self._model = model
        self._endpoint = endpoint
        self._api_version = api_version
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds
        self._min_interval_seconds = min_interval_seconds

    def _open(self, req: Request, *, disable_proxy: bool) -> str:
        @contextmanager
        def _cleared_proxy_env():
            keys = [
                "HTTP_PROXY",
                "HTTPS_PROXY",
                "ALL_PROXY",
                "NO_PROXY",
                "http_proxy",
                "https_proxy",
                "all_proxy",
                "no_proxy",
                "GIT_HTTP_PROXY",
                "GIT_HTTPS_PROXY",
            ]
            old: dict[str, Optional[str]] = {}
            for k in keys:
                old[k] = os.environ.pop(k, None)
            try:
                yield
            finally:
                for k, v in old.items():
                    if v is None:
                        continue
                    os.environ[k] = v

        if disable_proxy:
            with _cleared_proxy_env():
                opener = build_opener(ProxyHandler({}))
                with opener.open(req, timeout=self._timeout_seconds) as resp:
                    return resp.read().decode("utf-8")

        with urlopen(req, timeout=self._timeout_seconds) as resp:
            return resp.read().decode("utf-8")

    def _is_proxy_connection_refused(self, e: URLError) -> bool:
        reason = getattr(e, "reason", None)
        if isinstance(reason, OSError) and getattr(reason, "winerror", None) == 10061:
            return True
        msg = str(e)
        return ("10061" in msg) and ("refused" in msg.lower())

    def chat(self, *, messages: list[dict[str, str]], max_tokens: int, temperature: float) -> LLMResponse:
        payload = {
            "model": self._model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
        }
        body = json.dumps(payload).encode("utf-8")

        attempt = 0
        while True:
            attempt += 1
            now = time.time()
            delta = now - GitHubModelsClient._last_request_time
            if delta < self._min_interval_seconds:
                time.sleep(self._min_interval_seconds - delta)

            start = time.time()
            req = Request(
                self._endpoint,
                data=body,
                method="POST",
                headers={
                    "Authorization": f"Bearer {self._token}",
                    "Content-Type": "application/json",
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": self._api_version,
                    "User-Agent": "reflexion-lab-benchmark",
                },
            )
            try:
                use_proxy = os.environ.get("GITHUB_USE_PROXY", "0").strip() == "1"
                try:
                    raw = self._open(req, disable_proxy=not use_proxy)
                except URLError as e:
                    if (not use_proxy) or (not self._is_proxy_connection_refused(e)):
                        raise
                    raw = self._open(req, disable_proxy=True)
                GitHubModelsClient._last_request_time = time.time()
                latency_ms = int((time.time() - start) * 1000)
                data = json.loads(raw)
                content = (((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
                usage = data.get("usage") or {}
                return LLMResponse(
                    text=str(content).strip(),
                    usage=LLMUsage(
                        prompt_tokens=int(usage.get("prompt_tokens") or 0),
                        completion_tokens=int(usage.get("completion_tokens") or 0),
                    ),
                    latency_ms=latency_ms,
                )
            except HTTPError as e:
                status = getattr(e, "code", None)
                try:
                    details = e.read().decode("utf-8", errors="replace")
                except Exception:
                    details = ""
                retryable = status in {408, 409, 425, 429, 500, 502, 503, 504}
                if retryable and attempt < self._max_retries:
                    time.sleep(self._backoff_seconds)
                    continue
                msg = f"GitHub Models request failed (HTTP {status})."
                if details:
                    msg += f" Response: {details[:2000]}"
                raise RuntimeError(msg) from None
            except URLError as e:
                if attempt < self._max_retries:
                    time.sleep(self._backoff_seconds)
                    continue
                hint = ""
                proxy_env = any(os.environ.get(k) for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"))
                if proxy_env and self._is_proxy_connection_refused(e):
                    hint = " Proxy may be misconfigured (try unsetting HTTP_PROXY/HTTPS_PROXY or set NO_PROXY=models.github.ai)."
                raise RuntimeError(f"GitHub Models network error: {e}.{hint}") from None


class GeminiClient(LLMClient):
    def __init__(self, *, api_key: str, model: str, max_retries: int = 10, backoff_seconds: float = 15.0) -> None:
        self._api_key = api_key
        self._model_name = model
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds
        self._request_count = 0
        try:
            from google import genai
            self._client = genai.Client(api_key=api_key)
        except ImportError:
            raise RuntimeError("Missing dependency 'google-genai'. Run 'pip install google-genai'.")

    def chat(self, *, messages: list[dict[str, str]], max_tokens: int, temperature: float) -> LLMResponse:
        from google.genai import types
        contents = []
        system_instruction = ""
        for m in messages:
            role = m["role"]
            content = m["content"]
            if role == "system":
                system_instruction = content
            elif role == "assistant":
                contents.append({"role": "model", "parts": [{"text": content}]})
            else:
                contents.append({"role": "user", "parts": [{"text": content}]})
        
        # Handle models that don't support developer instructions (like Gemma)
        if system_instruction and "gemma" in self._model_name.lower():
            if contents and contents[0]["role"] == "user":
                contents[0]["parts"][0]["text"] = f"{system_instruction}\n\n{contents[0]['parts'][0]['text']}"
            else:
                contents.insert(0, {"role": "user", "parts": [{"text": system_instruction}]})
            system_instruction = ""

        self._request_count += 1
        if self._request_count > 0 and self._request_count % 25 == 0:
            print(f"\n[cyan]Rate limit control: Reached {self._request_count} requests. Waiting 60s to reset RPM...[/cyan]")
            time.sleep(60)
        
        attempt = 0
        while True:
            attempt += 1
            start = time.time()
            try:
                response = self._client.models.generate_content(
                    model=self._model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        max_output_tokens=max_tokens,
                        temperature=temperature,
                        system_instruction=system_instruction or None
                    )
                )
                latency_ms = int((time.time() - start) * 1000)
                text = response.text.strip()
                usage = response.usage_metadata
                return LLMResponse(
                    text=text,
                    usage=LLMUsage(
                        prompt_tokens=usage.prompt_token_count or 0,
                        completion_tokens=usage.candidates_token_count or 0,
                    ),
                    latency_ms=latency_ms,
                )
            except Exception as e:
                err_msg = str(e).upper()
                is_rate_limit = "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg or "QUOTA" in err_msg
                if is_rate_limit and attempt <= self._max_retries:
                    wait_time = self._backoff_seconds * (2 ** (attempt - 1))
                    print(f"\n[yellow]Gemini Rate Limit (429). Retrying in {wait_time:.1f}s... (Attempt {attempt}/{self._max_retries})[/yellow]")
                    time.sleep(wait_time)
                    continue
                raise RuntimeError(f"Gemini API request failed: {e}")


class LlamaCppClient(LLMClient):
    def __init__(
        self,
        *,
        model_path: str,
        n_ctx: int = 4096,
        n_threads: int = 0,
        n_batch: int = 512,
        n_gpu_layers: int = 0,
        chat_format: Optional[str] = "chatml",
    ) -> None:
        self._model_path = model_path
        self._n_ctx = n_ctx
        self._n_threads = n_threads
        self._n_batch = n_batch
        self._n_gpu_layers = n_gpu_layers
        self._chat_format = chat_format
        self._llama = None

    def _get_llama(self):
        if self._llama is not None:
            return self._llama
        try:
            import llama_cpp
            from llama_cpp import Llama  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "Missing dependency for local GGUF inference. Install `llama-cpp-python` to use provider=llama."
            ) from e

        kwargs: dict[str, Any] = {
            "model_path": self._model_path,
            "n_ctx": int(self._n_ctx),
            "n_batch": int(self._n_batch),
            "n_gpu_layers": int(self._n_gpu_layers),
            "verbose": False,
        }
        if int(self._n_threads) > 0:
            kwargs["n_threads"] = int(self._n_threads)
        if self._chat_format:
            kwargs["chat_format"] = self._chat_format
        suppress = os.environ.get("LLAMA_SUPPRESS_LOGS", "1").strip() != "0"
        
        print(f"Loading model: {self._model_path} ...")
        
        if suppress:
            from contextlib import redirect_stderr, redirect_stdout
            import ctypes

            if not hasattr(LlamaCppClient, "_log_callback"):
                def _dummy_log_callback(level, text, user_data):
                    pass
                try:
                    LlamaCppClient._log_callback = llama_cpp.llama_log_callback(_dummy_log_callback)
                    llama_cpp.llama_log_set(LlamaCppClient._log_callback, ctypes.c_void_p(0))
                except Exception:
                    pass

            with open(os.devnull, "w") as devnull, redirect_stdout(devnull), redirect_stderr(devnull):
                self._llama = Llama(**kwargs)
        else:
            self._llama = Llama(**kwargs)
            
        print("✓ Model loaded successfully!")
        return self._llama

    def chat(self, *, messages: list[dict[str, str]], max_tokens: int, temperature: float) -> LLMResponse:
        llama = self._get_llama()
        start = time.time()
        out = llama.create_chat_completion(
            messages=messages,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
        )
        latency_ms = int((time.time() - start) * 1000)
        content = (((out.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
        usage = out.get("usage") or {}
        return LLMResponse(
            text=str(content).strip(),
            usage=LLMUsage(
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
            ),
            latency_ms=latency_ms,
        )


def _format_context(example: QAExample) -> str:
    parts: list[str] = []
    for chunk in example.context:
        title = chunk.title.strip()
        text = chunk.text.strip()
        if not text:
            continue
        parts.append(f"- {title}: {text}")
    return "\n".join(parts)


@dataclass
class RuntimeResult:
    value: Any
    token_estimate: int = 0
    latency_ms: int = 0


class ReflexionRuntime:
    def __init__(
        self,
        *,
        actor_client: LLMClient,
        judge_mode: Literal["exact", "llm"] = "exact",
        judge_client: Optional[LLMClient] = None,
        reflect_mode: Literal["none", "llm"] = "llm",
        reflect_client: Optional[LLMClient] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> None:
        self._actor_client = actor_client
        self._judge_mode = judge_mode
        self._judge_client = judge_client or actor_client
        self._reflect_mode = reflect_mode
        self._reflect_client = reflect_client or actor_client
        self._max_new_tokens = max_new_tokens
        self._temperature = temperature

    def actor_answer(self, *, example: QAExample, attempt_id: int, reflection_memory: list[str]) -> RuntimeResult:
        memory = "\n".join(f"- {m}" for m in reflection_memory[-5:]).strip()
        user = f"""Question:
{example.question}

Context:
{_format_context(example)}

Reflection memory (may be empty):
{memory if memory else "(none)"}

Attempt: {attempt_id}

Answer:"""
        resp = self._actor_client.chat(
            messages=[{"role": "system", "content": ACTOR_SYSTEM}, {"role": "user", "content": user}],
            max_tokens=self._max_new_tokens,
            temperature=self._temperature,
        )
        return RuntimeResult(value=resp.text, token_estimate=resp.usage.total_tokens, latency_ms=resp.latency_ms)

    def evaluator(self, *, example: QAExample, answer: str) -> RuntimeResult:
        if self._judge_mode == "exact":
            score = 1 if normalize_answer(example.gold_answer) == normalize_answer(answer) else 0
            if score == 1:
                jr = JudgeResult(score=1, reason="Exact-match after normalization.", missing_evidence=[], spurious_claims=[])
            else:
                jr = JudgeResult(
                    score=0,
                    reason="Predicted answer does not match gold answer after normalization.",
                    missing_evidence=["Need stronger grounding from the provided context."],
                    spurious_claims=[answer] if answer.strip() else [],
                )
            return RuntimeResult(value=jr, token_estimate=0, latency_ms=0)

        user = json.dumps(
            {"question": example.question, "gold_answer": example.gold_answer, "predicted_answer": answer},
            ensure_ascii=False,
        )
        resp = self._judge_client.chat(
            messages=[{"role": "system", "content": EVALUATOR_SYSTEM}, {"role": "user", "content": user}],
            max_tokens=256,
            temperature=0.0,
        )
        try:
            data = json.loads(resp.text)
            jr = JudgeResult.model_validate(data)
        except Exception:
            score = 1 if normalize_answer(example.gold_answer) == normalize_answer(answer) else 0
            jr = JudgeResult(
                score=score,
                reason="Evaluator returned invalid JSON; fell back to exact-match after normalization.",
                missing_evidence=[],
                spurious_claims=[],
            )
        return RuntimeResult(value=jr, token_estimate=resp.usage.total_tokens, latency_ms=resp.latency_ms)

    def reflector(self, *, example: QAExample, attempt_id: int, answer: str, judge: JudgeResult) -> RuntimeResult:
        if self._reflect_mode == "none":
            entry = ReflectionEntry(
                attempt_id=attempt_id,
                failure_reason=judge.reason,
                lesson="Be more careful with multi-hop reasoning and grounding.",
                next_strategy="Re-read the context and complete all hops before answering.",
            )
            return RuntimeResult(value=entry, token_estimate=0, latency_ms=0)

        user_obj = {
            "attempt_id": attempt_id,
            "question": example.question,
            "context": _format_context(example),
            "predicted_answer": answer,
            "evaluator_reason": judge.reason,
        }
        resp = self._reflect_client.chat(
            messages=[{"role": "system", "content": REFLECTOR_SYSTEM}, {"role": "user", "content": json.dumps(user_obj, ensure_ascii=False)}],
            max_tokens=256,
            temperature=0.2,
        )
        try:
            data = json.loads(resp.text)
            entry = ReflectionEntry.model_validate(data)
        except Exception:
            entry = ReflectionEntry(
                attempt_id=attempt_id,
                failure_reason=judge.reason,
                lesson="The previous attempt was incorrect; adjust strategy.",
                next_strategy="Use the context to verify the final entity before answering.",
            )
        return RuntimeResult(value=entry, token_estimate=resp.usage.total_tokens, latency_ms=resp.latency_ms)


class MockRuntime:
    def __init__(self, *, agent_type: Literal["react", "reflexion"], max_new_tokens: int = 256) -> None:
        self._agent_type = agent_type
        self._max_new_tokens = max_new_tokens

    def actor_answer(self, *, example: QAExample, attempt_id: int, reflection_memory: list[str]) -> RuntimeResult:
        answer = _mock.actor_answer(example, attempt_id=attempt_id, agent_type=self._agent_type, reflection_memory=reflection_memory)
        return RuntimeResult(value=answer, token_estimate=0, latency_ms=0)

    def evaluator(self, *, example: QAExample, answer: str) -> RuntimeResult:
        jr = _mock.evaluator(example, answer)
        return RuntimeResult(value=jr, token_estimate=0, latency_ms=0)

    def reflector(self, *, example: QAExample, attempt_id: int, answer: str, judge: JudgeResult) -> RuntimeResult:
        entry = _mock.reflector(example, attempt_id=attempt_id, judge=judge)
        return RuntimeResult(value=entry, token_estimate=0, latency_ms=0)


def build_client_from_env(provider: Literal["github", "llama", "google"]) -> LLMClient:
    if provider == "google":
        api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
        model = os.environ.get("GOOGLE_MODEL", "").strip()
        if not api_key:
            raise RuntimeError("Missing env var GOOGLE_API_KEY for provider=google.")
        if not model:
            raise RuntimeError("Missing env var GOOGLE_MODEL for provider=google.")
        return GeminiClient(api_key=api_key, model=model)

    if provider == "github":
        token = os.environ.get("GITHUB_TOKEN", "").strip()
        model = os.environ.get("GITHUB_MODEL", "").strip()
        if not token:
            raise RuntimeError("Missing env var GITHUB_TOKEN for provider=github.")
        if not model:
            raise RuntimeError("Missing env var GITHUB_MODEL for provider=github.")
        endpoint = os.environ.get("GITHUB_ENDPOINT", "").strip() or "https://models.github.ai/inference/chat/completions"
        api_version = os.environ.get("GITHUB_API_VERSION", "").strip() or "2026-03-10"
        timeout_seconds = int(os.environ.get("GITHUB_TIMEOUT_SECONDS", "120"))
        max_retries = int(os.environ.get("GITHUB_MAX_RETRIES", "5"))
        backoff_seconds = float(os.environ.get("GITHUB_BACKOFF_SECONDS", "5.0"))
        min_interval_seconds = float(os.environ.get("GITHUB_MIN_INTERVAL_SECONDS", "1.0"))
        return GitHubModelsClient(
            token=token,
            model=model,
            endpoint=endpoint,
            api_version=api_version,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            backoff_seconds=backoff_seconds,
            min_interval_seconds=min_interval_seconds,
        )

    model_path = os.environ.get("LLAMA_MODEL_PATH", "").strip()
    if not model_path:
        raise RuntimeError("Missing env var LLAMA_MODEL_PATH for provider=llama.")
    n_ctx = int(os.environ.get("N_CTX", "4096"))
    n_threads = int(os.environ.get("LLAMA_N_THREADS", "0"))
    n_batch = int(os.environ.get("LLAMA_N_BATCH", "512"))
    n_gpu_layers = int(os.environ.get("N_GPU_LAYERS", os.environ.get("LLAMA_N_GPU_LAYERS", "0")))
    chat_format = os.environ.get("LLAMA_CHAT_FORMAT", "chatml").strip() or None
    return LlamaCppClient(
        model_path=model_path,
        n_ctx=n_ctx,
        n_threads=n_threads,
        n_batch=n_batch,
        n_gpu_layers=n_gpu_layers,
        chat_format=chat_format,
    )
