"""OpenCode Go AI provider using OpenAI Codex (ChatGPT Plus/Pro) OAuth.

Reads the OAuth access + refresh tokens saved by the ``pi`` CLI
(https://pi-coding.dev) from ``~/.pi/agent/auth.json``, refreshes the
access token when it is expired, and calls the Codex Responses API at
``https://chatgpt.com/backend-api/codex/responses`` for handwriting
transcription.

This lets ChatGPT Plus/Pro subscribers use their existing subscription for
handwriting OCR without provisioning a separate OpenAI API key.

The endpoint is streaming-only (SSE). This provider consumes the stream
and reassembles the assistant text.

Auth file schema (``~/.pi/agent/auth.json``)::

    {
      "openai-codex": {
        "type": "oauth",
        "access": "<jwt>",
        "refresh": "<refresh>",
        "expires": <epoch_ms>,
        "accountId": "<uuid>"
      }
    }
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .base_provider import (
    CLEANUP_PROMPT,
    TRANSCRIPTION_PROMPT,
    AIProviderError,
    AIRateLimitError,
    BaseAIProvider,
)


# ---------------------------------------------------------------------------
# Constants (mirror @earendil-works/pi-ai's openai-codex provider defaults)
# ---------------------------------------------------------------------------

DEFAULT_CODEX_BASE_URL = "https://chatgpt.com/backend-api"
DEFAULT_OAUTH_TOKEN_URL = "https://auth.openai.com/oauth/token"
DEFAULT_OAUTH_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
DEFAULT_AUTH_FILE = Path.home() / ".pi" / "agent" / "auth.json"
DEFAULT_MODEL = "gpt-5.6-sol"
JWT_ACCOUNT_CLAIM = "https://api.openai.com/auth"
REFRESH_LEEWAY_MS = 60_000  # refresh if within one minute of expiry


class OpenCodeGoProvider(BaseAIProvider):
    """AI provider using the OpenAI Codex (ChatGPT Plus/Pro) OAuth endpoint.

    Reuses credentials minted by the ``pi`` CLI so no separate OpenAI API key
    is required for ChatGPT Plus/Pro subscribers.
    """

    def __init__(
        self,
        api_key: str = "",
        model: str = "",
        endpoint: str = "",
        auth_file: Optional[Path] = None,
    ):
        """Initialise the OpenCode Go provider.

        Args:
            api_key: Ignored - present for signature compatibility with the
                other providers. Codex uses OAuth, not an API key.
            model: Codex model identifier. Defaults to ``gpt-5.6-sol``.
                Any vision-capable Codex model works (``gpt-5.4``,
                ``gpt-5.4-mini``, ``gpt-5.5``, ``gpt-5.6-luna``,
                ``gpt-5.6-sol``, ``gpt-5.6-terra``).
            endpoint: Base URL for the Codex backend. Defaults to
                ``https://chatgpt.com/backend-api``.
            auth_file: Path to the pi auth store. Defaults to
                ``~/.pi/agent/auth.json``. Overridable via the
                ``PI_AUTH_FILE`` environment variable.
        """
        del api_key  # OAuth-only; kept for signature compatibility.
        self.model = model or DEFAULT_MODEL
        self.endpoint = (
            endpoint or os.environ.get("OPENAI_CODEX_BASE_URL", "") or DEFAULT_CODEX_BASE_URL
        )
        self.auth_file = (
            auth_file
            or (Path(os.environ["PI_AUTH_FILE"]) if os.environ.get("PI_AUTH_FILE") else None)
            or DEFAULT_AUTH_FILE
        )
        self._credentials: Optional[Dict[str, Any]] = None
        self._load_credentials()

    # ------------------------------------------------------------------
    # Credentials
    # ------------------------------------------------------------------

    def _load_credentials(self) -> None:
        """Load Codex OAuth credentials from the pi auth file (best-effort)."""
        try:
            data = json.loads(self.auth_file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            logging.debug("OpenCode Go auth file not found: %s", self.auth_file)
            return
        except (OSError, json.JSONDecodeError) as exc:
            logging.debug("Failed to read OpenCode Go auth file: %s", exc)
            return

        creds = data.get("openai-codex")
        if not creds or not isinstance(creds, dict):
            logging.debug("No 'openai-codex' entry in %s", self.auth_file)
            return
        if not creds.get("access") or not creds.get("refresh"):
            logging.debug("openai-codex entry missing access/refresh tokens")
            return
        self._credentials = creds

    def _save_credentials(self, creds: Dict[str, Any]) -> None:
        """Persist refreshed credentials back to the pi auth file."""
        try:
            existing = json.loads(self.auth_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = {}
        existing["openai-codex"] = creds
        try:
            self.auth_file.parent.mkdir(parents=True, exist_ok=True)
            self.auth_file.write_text(json.dumps(existing, indent=2), encoding="utf-8")
            try:
                os.chmod(self.auth_file, 0o600)
            except OSError:
                pass
        except OSError as exc:
            logging.warning("Could not persist refreshed OpenCode Go token: %s", exc)

    def _refresh_if_needed(self) -> None:
        """Refresh the access token if it is expired or close to expiring."""
        if not self._credentials:
            return
        expires = self._credentials.get("expires")
        now_ms = int(time.time() * 1000)
        if isinstance(expires, (int, float)) and expires - now_ms > REFRESH_LEEWAY_MS:
            return

        refresh_token = self._credentials.get("refresh")
        if not refresh_token:
            raise AIProviderError(
                "OpenCode Go OAuth token expired and no refresh token available. "
                "Re-authenticate with 'pi auth login --provider openai-codex'."
            )

        try:
            import httpx  # type: ignore
        except ImportError as exc:
            raise AIProviderError(
                "httpx package not installed - run: pip install httpx"
            ) from exc

        try:
            resp = httpx.post(
                DEFAULT_OAUTH_TOKEN_URL,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                data={
                    "grant_type": "refresh_token",
                    "refresh_token": refresh_token,
                    "client_id": DEFAULT_OAUTH_CLIENT_ID,
                },
                timeout=30.0,
            )
        except httpx.HTTPError as exc:
            raise AIProviderError(f"OpenCode Go token refresh network error: {exc}") from exc

        if resp.status_code != 200:
            raise AIProviderError(
                f"OpenCode Go token refresh failed ({resp.status_code}): {resp.text[:400]}"
            )

        payload = resp.json()
        access = payload.get("access_token")
        new_refresh = payload.get("refresh_token", refresh_token)
        expires_in = payload.get("expires_in", 0)
        if not access:
            raise AIProviderError("OpenCode Go token refresh returned no access_token")

        account_id = self._credentials.get("accountId") or _account_id_from_jwt(access)
        new_creds = {
            "type": "oauth",
            "access": access,
            "refresh": new_refresh,
            "expires": int(time.time() * 1000) + int(expires_in) * 1000,
            "accountId": account_id,
        }
        self._credentials = new_creds
        self._save_credentials(new_creds)

    def is_available(self) -> bool:
        return bool(self._credentials and self._credentials.get("access"))

    # ------------------------------------------------------------------
    # Codex Responses API request
    # ------------------------------------------------------------------

    def _codex_url(self) -> str:
        base = self.endpoint.rstrip("/")
        if base.endswith("/codex/responses"):
            return base
        if base.endswith("/codex"):
            return f"{base}/responses"
        return f"{base}/codex/responses"

    def _build_headers(self) -> Dict[str, str]:
        assert self._credentials is not None  # is_available checked upstream
        token = self._credentials["access"]
        account_id = self._credentials.get("accountId") or _account_id_from_jwt(token)
        return {
            "Authorization": f"Bearer {token}",
            "chatgpt-account-id": account_id,
            "originator": "remarkablesync",
            "OpenAI-Beta": "responses=experimental",
            "accept": "text/event-stream",
            "content-type": "application/json",
        }

    def _post_responses(self, messages: List[Dict[str, Any]], instructions: str) -> str:
        """POST a Responses API request and reassemble the streamed text."""
        try:
            import httpx  # type: ignore
        except ImportError as exc:
            raise AIProviderError(
                "httpx package not installed - run: pip install httpx"
            ) from exc

        self._refresh_if_needed()

        body = {
            "model": self.model,
            "store": False,
            "stream": True,
            "instructions": instructions,
            "input": messages,
            "text": {"verbosity": "low"},
            "tool_choice": "auto",
            "parallel_tool_calls": False,
        }

        url = self._codex_url()
        try:
            with httpx.stream(
                "POST",
                url,
                headers=self._build_headers(),
                json=body,
                timeout=httpx.Timeout(300.0, connect=30.0),
            ) as resp:
                if resp.status_code == 401:
                    # One retry after a forced refresh in case the token was
                    # rotated by another client.
                    self._credentials["expires"] = 0  # type: ignore[index]
                    self._refresh_if_needed()
                    resp.close()
                    with httpx.stream(
                        "POST",
                        url,
                        headers=self._build_headers(),
                        json=body,
                        timeout=httpx.Timeout(300.0, connect=30.0),
                    ) as resp2:
                        return _consume_responses_stream(resp2)
                if resp.status_code == 429:
                    retry_after = _parse_retry_after_header(resp.headers)
                    body_text = resp.read().decode("utf-8", errors="replace")
                    raise AIRateLimitError(
                        f"OpenCode Go rate-limited: {body_text[:400]}", retry_after=retry_after
                    )
                if resp.status_code >= 400:
                    body_text = resp.read().decode("utf-8", errors="replace")
                    raise AIProviderError(
                        f"OpenCode Go request failed ({resp.status_code}): {body_text[:400]}"
                    )
                return _consume_responses_stream(resp)
        except httpx.HTTPError as exc:
            raise AIProviderError(f"OpenCode Go network error: {exc}") from exc

    # ------------------------------------------------------------------
    # Core methods
    # ------------------------------------------------------------------

    def transcribe_handwriting(self, image_paths: List[Path], context: str = "") -> str:
        if not self.is_available():
            return ""

        content: list = []
        for img_path in image_paths:
            if not img_path.exists():
                continue
            with open(img_path, "rb") as fh:
                img_b64 = base64.standard_b64encode(fh.read()).decode("utf-8")
            mime = "image/jpeg" if img_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
            content.append(
                {
                    "type": "input_image",
                    "detail": "auto",
                    "image_url": f"data:{mime};base64,{img_b64}",
                }
            )

        if not content:
            return ""

        prompt = TRANSCRIPTION_PROMPT
        if context:
            prompt += f"\n\nNotebook context: {context}"
        content.append({"type": "input_text", "text": prompt})

        messages = [{"role": "user", "content": content}]
        return self._post_responses(messages, instructions="You are a helpful assistant.")

    def cleanup_text(self, raw_text: str, context: str = "") -> str:
        if not self.is_available() or not raw_text.strip():
            return raw_text

        prompt = CLEANUP_PROMPT
        if context:
            prompt += f"\n\nNotebook context: {context}"

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": f"{prompt}\n\n---\n{raw_text}"},
                ],
            }
        ]
        try:
            return self._post_responses(
                messages, instructions="You format handwritten notes into clean Markdown."
            )
        except AIProviderError as exc:
            logging.error("OpenCode Go cleanup error: %s", exc)
            return raw_text


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _account_id_from_jwt(token: str) -> str:
    """Extract the chatgpt_account_id claim from a Codex JWT access token."""
    try:
        parts = token.split(".")
        if len(parts) != 3:
            raise ValueError("Not a JWT")
        # Base64url decode with padding fix.
        payload_b64 = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(payload_b64.encode("ascii")))
        account_id = payload.get(JWT_ACCOUNT_CLAIM, {}).get("chatgpt_account_id")
        if not account_id:
            raise ValueError("chatgpt_account_id claim missing")
        return account_id
    except (ValueError, json.JSONDecodeError) as exc:
        raise AIProviderError(f"Could not extract accountId from Codex token: {exc}") from exc


def _parse_retry_after_header(headers: Any) -> int:
    """Parse ``retry-after`` / ``retry-after-ms`` headers (seconds)."""
    ms_hdr = headers.get("retry-after-ms")
    if ms_hdr:
        try:
            return max(1, int(float(ms_hdr) / 1000))
        except ValueError:
            pass
    ra = headers.get("retry-after")
    if ra:
        try:
            return max(1, int(float(ra)))
        except ValueError:
            pass
    return 60


def _consume_responses_stream(resp: Any) -> str:
    """Consume the SSE stream and return the concatenated assistant text.

    The Codex Responses API emits events like::

        event: response.output_text.delta
        data: {"type":"response.output_text.delta","delta":"...","..."}

        event: response.completed
        data: {"type":"response.completed","response":{...}}

    We collect ``delta`` fragments in order and, on ``response.completed``,
    fall back to concatenating any ``output_text`` items in the final
    response payload (in case delta events were missed).
    """
    fragments: List[str] = []
    completed_text: Optional[str] = None

    for raw_line in resp.iter_lines():
        line = raw_line if isinstance(raw_line, str) else raw_line.decode("utf-8", errors="replace")
        if not line or not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if not data_str or data_str == "[DONE]":
            continue
        try:
            evt = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        etype = evt.get("type", "")
        if etype == "response.output_text.delta":
            delta = evt.get("delta")
            if isinstance(delta, str):
                fragments.append(delta)
        elif etype == "response.completed":
            completed_text = _extract_output_text(evt.get("response") or {})
        elif etype == "response.failed" or etype == "error":
            err = evt.get("error") or evt.get("response", {}).get("error") or evt
            raise AIProviderError(f"OpenCode Go stream error: {err}")

    text = "".join(fragments).strip()
    if text:
        return text
    if completed_text:
        return completed_text
    return ""


def _extract_output_text(response_obj: Dict[str, Any]) -> str:
    """Walk a Responses API response object and concatenate output_text items."""
    out: List[str] = []
    for item in response_obj.get("output", []) or []:
        for part in item.get("content", []) or []:
            if part.get("type") in ("output_text", "text") and isinstance(part.get("text"), str):
                out.append(part["text"])
    return "".join(out).strip()
