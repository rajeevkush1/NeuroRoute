"""Async ModelClient implementations for Ollama, Gemini API, and OpenAI-compatible APIs."""

from __future__ import annotations

import asyncio
import base64
import logging
from pathlib import Path
from typing import Any, Literal

import httpx

from core.config import ModelConfig, NeuroRouteConfig
from core.tracker import compute_model_cost
from core.types import ModelClient, ModelResponse, NodeType

logger = logging.getLogger("neuroroute.clients")


_IMAGE_MIME_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}
_AUDIO_MIME_TYPES: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".mpeg": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".webm": "audio/webm",
}


def _encode_inline_data(
    file_path: str | Path, *, kind: Literal["image", "audio"]
) -> dict[str, Any]:
    """Read local image or audio file and encode as Gemini inline_data payload."""
    p = Path(file_path)
    if not p.is_file():
        raise FileNotFoundError(f"Media file not found: {p}")
    mime_map = _IMAGE_MIME_TYPES if kind == "image" else _AUDIO_MIME_TYPES
    mime = mime_map.get(p.suffix.lower())
    if mime is None:
        raise ValueError(f"Unsupported {kind} file extension '{p.suffix}' for {p.name}")
    encoded = base64.b64encode(p.read_bytes()).decode("ascii")
    return {"inline_data": {"mime_type": mime, "data": encoded}}


class OllamaClient:
    """Async client calling local Ollama /api/chat endpoint."""

    def __init__(self, model_cfg: ModelConfig, base_url: str) -> None:
        self.cfg = model_cfg
        self.base_url = base_url.rstrip("/")

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        image_path: str | None = None,  # noqa: ARG002 - text fallback ignores binary media
        audio_path: str | None = None,  # noqa: ARG002 - text fallback ignores binary media
    ) -> ModelResponse:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.cfg.name,
            "messages": messages,
            "stream": False,
            "keep_alive": "15m",
            "options": {
                "num_ctx": 2048,
                "temperature": self.cfg.temperature if temperature is None else temperature,
                "num_predict": max_tokens or self.cfg.max_output_tokens,
            },
        }
        is_local = "localhost" in self.base_url or "127.0.0.1" in self.base_url
        async with httpx.AsyncClient(timeout=self.cfg.timeout_s, trust_env=not is_local) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()

        text = str((data.get("message") or {}).get("content", "")).strip()
        tokens_in = int(data.get("prompt_eval_count", 0) or 0)
        tokens_out = int(data.get("eval_count", 0) or 0)
        return ModelResponse(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            model_name=self.cfg.name,
            fallback_used=False,
        )


class GeminiClient:
    """Async client calling Google Gemini Developer API (:generateContent)."""

    DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(
        self,
        model_cfg: ModelConfig,
        *,
        api_key: str,
        base_url: str | None = None,
    ) -> None:
        self.cfg = model_cfg
        self.api_key = api_key
        self.base_url = (base_url or self.DEFAULT_BASE_URL).rstrip("/")

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        image_path: str | None = None,
        audio_path: str | None = None,
    ) -> ModelResponse:
        if not self.api_key:
            raise RuntimeError(
                f"Missing API key for Gemini model {self.cfg.name} "
                f"(env: {self.cfg.api_key_env})"
            )

        url = f"{self.base_url}/models/{self.cfg.name}:generateContent"
        parts: list[dict[str, Any]] = [{"text": prompt}]
        if image_path:
            parts.append(_encode_inline_data(image_path, kind="image"))
        if audio_path:
            parts.append(_encode_inline_data(audio_path, kind="audio"))

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": self.cfg.temperature if temperature is None else temperature,
                "maxOutputTokens": max_tokens or self.cfg.max_output_tokens,
            },
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}

        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=self.cfg.timeout_s) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        candidates = data.get("candidates") or []
        parts_text: list[str] = []
        if candidates:
            content = candidates[0].get("content") or {}
            for part in content.get("parts") or []:
                # Skip internal reasoning parts if present while still counting usage tokens
                if part.get("thought"):
                    continue
                if "text" in part:
                    parts_text.append(str(part["text"]))

        usage = data.get("usageMetadata") or {}
        tokens_in = int(usage.get("promptTokenCount", 0) or 0)
        cand_tokens = int(usage.get("candidatesTokenCount", 0) or 0)
        thought_tokens = int(usage.get("thoughtsTokenCount", 0) or 0)
        tokens_out = cand_tokens + thought_tokens

        return ModelResponse(
            text="\n".join(parts_text).strip(),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            model_name=self.cfg.name,
            fallback_used=False,
        )


class OpenAICompatClient:
    """Async client for OpenAI-compatible chat completions endpoints (e.g. OpenRouter)."""

    def __init__(self, model_cfg: ModelConfig, *, api_key: str, base_url: str) -> None:
        self.cfg = model_cfg
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        image_path: str | None = None,  # noqa: ARG002
        audio_path: str | None = None,  # noqa: ARG002
    ) -> ModelResponse:
        if not self.api_key:
            raise RuntimeError(f"Missing API key for OpenAI-compat model {self.cfg.name}")

        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.cfg.name,
            "messages": messages,
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.cfg.max_output_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=self.cfg.timeout_s) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions", headers=headers, json=payload
            )
            resp.raise_for_status()
            data = resp.json()

        choices = data.get("choices") or []
        text = ""
        if choices:
            text = str((choices[0].get("message") or {}).get("content", "")).strip()
        usage = data.get("usage") or {}
        return ModelResponse(
            text=text,
            tokens_in=int(usage.get("prompt_tokens", 0) or 0),
            tokens_out=int(usage.get("completion_tokens", 0) or 0),
            model_name=self.cfg.name,
            fallback_used=False,
        )


class ResilientModelClient:
    """Wraps a primary ModelClient with retries and logged fallback to local small model."""

    def __init__(
        self,
        primary: ModelClient,
        primary_cfg: ModelConfig,
        *,
        fallback: ModelClient | None = None,
        fallback_cfg: ModelConfig | None = None,
        retries: int = 1,
        backoff_s: float = 0.5,
        fallback_on_error: bool = True,
    ) -> None:
        self.primary = primary
        self.primary_cfg = primary_cfg
        self.fallback = fallback
        self.fallback_cfg = fallback_cfg
        self.retries = max(0, retries)
        self.backoff_s = max(0.0, backoff_s)
        self.fallback_on_error = fallback_on_error
        self.last_error: str | None = None

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        image_path: str | None = None,
        audio_path: str | None = None,
    ) -> ModelResponse:
        self.last_error = None
        last_exc: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                return await self.primary.generate(
                    prompt,
                    system=system,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    image_path=image_path,
                    audio_path=audio_path,
                )
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < self.retries and self.backoff_s > 0:
                    await asyncio.sleep(self.backoff_s * (attempt + 1))

        self.last_error = f"{type(last_exc).__name__}: {last_exc}"
        if self.fallback_on_error and self.fallback is not None:
            logger.warning(
                "primary_model_failed_falling_back",
                extra={
                    "structured": {
                        "primary_model": self.primary_cfg.name,
                        "fallback_model": (
                            self.fallback_cfg.name if self.fallback_cfg else "unknown"
                        ),
                        "error": self.last_error,
                    }
                },
            )
            resp = await self.fallback.generate(
                prompt,
                system=system,
                max_tokens=max_tokens,
                temperature=temperature,
                image_path=image_path,
                audio_path=audio_path,
            )
            return resp.model_copy(update={"fallback_used": True})

        assert last_exc is not None
        raise last_exc


def build_raw_client(config: NeuroRouteConfig, model_key: str) -> ModelClient:
    """Construct the concrete provider client for a model key in config.yaml."""
    cfg = config.models[model_key]
    if cfg.provider == "ollama":
        base_url = config.resolve_env(cfg.base_url_env, "http://localhost:11434")
        return OllamaClient(cfg, base_url=base_url)
    if cfg.provider == "gemini":
        api_key = config.resolve_env(cfg.api_key_env, "")
        base_url = config.resolve_env(cfg.base_url_env, GeminiClient.DEFAULT_BASE_URL)
        return GeminiClient(cfg, api_key=api_key, base_url=base_url)
    if cfg.provider in {"openrouter", "nvidia", "openai_compat"}:
        api_key = config.resolve_env(cfg.api_key_env, "") or config.resolve_env(
            cfg.fallback_api_key_env, ""
        )
        default_url = (
            "https://openrouter.ai/api/v1"
            if cfg.provider == "openrouter"
            else "https://integrate.api.nvidia.com/v1"
        )
        base_url = config.resolve_env(cfg.base_url_env, default_url)
        return OpenAICompatClient(cfg, api_key=api_key, base_url=base_url)
    raise ValueError(f"Unsupported model provider: {cfg.provider}")


class ClientRegistry:
    """Holds ModelClients indexed by model key and NodeType with configured fallbacks."""

    def __init__(
        self,
        config: NeuroRouteConfig,
        *,
        overrides: dict[str, ModelClient] | None = None,
    ) -> None:
        self.config = config
        self._raw: dict[str, ModelClient] = dict(overrides or {})
        for key in config.models:
            if key not in self._raw:
                self._raw[key] = build_raw_client(config, key)

        self._wrapped: dict[str, ResilientModelClient] = {}
        for key, cfg in config.models.items():
            fb_client = self._raw.get(cfg.fallback_to) if cfg.fallback_to else None
            fb_cfg = config.models.get(cfg.fallback_to) if cfg.fallback_to else None
            self._wrapped[key] = ResilientModelClient(
                self._raw[key],
                cfg,
                fallback=fb_client,
                fallback_cfg=fb_cfg,
                retries=config.executor.node_retries,
                backoff_s=config.executor.retry_backoff_s,
                fallback_on_error=config.executor.fallback_on_error,
            )

    def get(self, model_key: str) -> ResilientModelClient:
        return self._wrapped[model_key]

    def raw(self, model_key: str) -> ModelClient:
        return self._raw[model_key]

    def for_node_type(self, node_type: NodeType) -> tuple[str, ModelConfig, ResilientModelClient]:
        key, cfg = self.config.model_for_node(node_type)
        return key, cfg, self._wrapped[key]

    def cost_for_response(self, primary_key: str, resp: ModelResponse) -> float:
        cfg = self.config.models[primary_key]
        if resp.fallback_used and cfg.fallback_to and cfg.fallback_to in self.config.models:
            cfg = self.config.models[cfg.fallback_to]
        return compute_model_cost(cfg, resp.tokens_in, resp.tokens_out)
