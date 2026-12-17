"""Caller authentication with Kubernetes TokenReview.

When `auth.enabled` is true every request (except the health endpoint) must
carry `Authorization: Bearer <token>`, where the token is an audience-scoped
Kubernetes ServiceAccount token. The token is validated with a TokenReview
against the local kube-apiserver, and the resulting username must be on the
`auth.allowed_service_accounts` allow-list.

The check is a pure ASGI middleware that runs before the MCP application, so
unauthenticated callers cannot create MCP sessions.
"""

import base64
import binascii
import hashlib
import json
import logging
import os
import ssl
import tempfile
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx2
import yaml
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from rhos_ls_mcps.logging import AUTHENTICATED_USER_SCOPE_KEY
from rhos_ls_mcps.settings import CallerAuthSettings

logger = logging.getLogger(__name__)

REALM = "lightspeed-mcps"
# Key in the ASGI scope holding the authenticated username
SCOPE_USER_KEY = AUTHENTICATED_USER_SCOPE_KEY
SESSION_HEADER = "mcp-session-id"
# Paths that don't require authentication. They must not expose tools.
UNAUTHENTICATED_PATHS = frozenset({"/health"})

IN_CLUSTER_TOKEN_FILE = "/var/run/secrets/kubernetes.io/serviceaccount/token"  # noqa: S105
IN_CLUSTER_CA_FILE = "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt"
TOKEN_REVIEW_PATH = "/apis/authentication.k8s.io/v1/tokenreviews"  # noqa: S105


class KubeConfigError(Exception):
    """Kubernetes API credentials could not be loaded."""


class TokenReviewError(Exception):
    """The TokenReview request failed (network, timeout, non-2xx response)."""


# ---------------------------------------------------------------------------
# Kubernetes API connection
# ---------------------------------------------------------------------------


@dataclass
class KubeConnection:
    """What we need to send requests to the kube-apiserver."""

    server: str
    verify: ssl.SSLContext | bool
    # Returns the bearer token for the apiserver, or None (client certificate).
    # Called on every request so rotated token files are picked up.
    token_provider: Callable[[], str | None]


def _read_file(path: str) -> str:
    with open(path) as f:
        return f.read().strip()


def load_in_cluster_config() -> KubeConnection:
    host = os.environ.get("KUBERNETES_SERVICE_HOST")
    port = os.environ.get("KUBERNETES_SERVICE_PORT")
    if not host or not port:
        raise KubeConfigError(
            "Not running in a Kubernetes pod: KUBERNETES_SERVICE_HOST and "
            "KUBERNETES_SERVICE_PORT are not set. Set auth.kubeconfig to use a "
            "kubeconfig file instead."
        )
    for path in (IN_CLUSTER_TOKEN_FILE, IN_CLUSTER_CA_FILE):
        if not os.path.isfile(path):
            raise KubeConfigError(f"In-cluster credentials file {path} not found")
    if ":" in host:  # IPv6
        host = f"[{host}]"
    token_file = IN_CLUSTER_TOKEN_FILE
    try:
        _read_file(token_file)  # Fail now if it can't be read
        verify = ssl.create_default_context(cafile=IN_CLUSTER_CA_FILE)
    except (OSError, ssl.SSLError) as exc:
        raise KubeConfigError(f"Cannot load in-cluster credentials: {exc}") from exc
    return KubeConnection(
        server=f"https://{host}:{port}",
        verify=verify,
        token_provider=lambda: _read_file(token_file),
    )


def _named(items: list[dict] | None, name: str, kind: str) -> dict:
    for item in items or []:
        if item.get("name") == name:
            return item.get(kind) or {}
    raise KubeConfigError(f"kubeconfig {kind} {name!r} not found")


def load_kubeconfig(path: str) -> KubeConnection:
    """Load the current context of a kubeconfig file.

    Supports certificate-authority(-data), insecure-skip-tls-verify, token,
    tokenFile and client-certificate(-data)/client-key(-data). Exec and auth
    provider plugins are not supported.
    """
    try:
        with open(path) as f:
            kubeconfig = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise KubeConfigError(f"Cannot read kubeconfig {path}: {exc}") from exc

    base_dir = os.path.dirname(os.path.abspath(path))

    def resolve(file: str) -> str:
        return file if os.path.isabs(file) else os.path.join(base_dir, file)

    current = kubeconfig.get("current-context")
    if not current:
        raise KubeConfigError(f"kubeconfig {path} has no current-context")
    context = _named(kubeconfig.get("contexts"), current, "context")
    cluster = _named(kubeconfig.get("clusters"), context.get("cluster"), "cluster")
    user = _named(kubeconfig.get("users"), context.get("user"), "user")

    server = cluster.get("server")
    if not server:
        raise KubeConfigError(f"kubeconfig {path} cluster has no server")

    try:
        if cluster.get("insecure-skip-tls-verify"):
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        elif cluster.get("certificate-authority-data"):
            ca_data = base64.b64decode(cluster["certificate-authority-data"]).decode()
            ctx = ssl.create_default_context(cadata=ca_data)
        elif cluster.get("certificate-authority"):
            ctx = ssl.create_default_context(
                cafile=resolve(cluster["certificate-authority"])
            )
        else:
            ctx = ssl.create_default_context()

        if user.get("client-certificate-data") or user.get("client-certificate"):
            _load_client_cert(ctx, user, resolve)
    except (OSError, ValueError, ssl.SSLError, binascii.Error) as exc:
        raise KubeConfigError(
            f"Invalid TLS configuration in kubeconfig {path}: {exc}"
        ) from exc

    token_provider: Callable[[], str | None]
    if user.get("token"):
        token = user["token"]
        token_provider = lambda: token
    elif user.get("tokenFile"):
        token_file = resolve(user["tokenFile"])
        try:
            _read_file(token_file)
        except OSError as exc:
            raise KubeConfigError(f"Cannot read token file: {exc}") from exc
        token_provider = lambda: _read_file(token_file)
    elif user.get("client-certificate-data") or user.get("client-certificate"):
        token_provider = lambda: None
    else:
        raise KubeConfigError(
            f"kubeconfig {path} user has no supported credentials (token, "
            "tokenFile or client certificate)"
        )

    return KubeConnection(server=server, verify=ctx, token_provider=token_provider)


def _load_client_cert(
    ctx: ssl.SSLContext, user: dict, resolve: Callable[[str], str]
) -> None:
    if user.get("client-certificate-data"):
        # load_cert_chain only accepts files
        with tempfile.TemporaryDirectory() as tmp:
            cert = os.path.join(tmp, "cert.pem")
            key = os.path.join(tmp, "key.pem")
            with open(cert, "wb") as f:
                f.write(base64.b64decode(user["client-certificate-data"]))
            with open(key, "wb") as f:
                f.write(base64.b64decode(user.get("client-key-data", "")))
            ctx.load_cert_chain(cert, key)
    else:
        ctx.load_cert_chain(
            resolve(user["client-certificate"]), resolve(user.get("client-key", ""))
        )


def load_kube_connection(config: CallerAuthSettings) -> KubeConnection:
    if config.kubeconfig:
        return load_kubeconfig(config.kubeconfig)
    return load_in_cluster_config()


# ---------------------------------------------------------------------------
# TokenReview
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TokenReviewStatus:
    authenticated: bool
    username: str | None
    audiences: tuple[str, ...]
    error: str | None = None


class TokenReviewClient:
    """Minimal async client for authentication.k8s.io/v1 TokenReview."""

    def __init__(self, connection: KubeConnection, timeout: float = 5.0):
        self.connection = connection
        self.url = connection.server.rstrip("/") + TOKEN_REVIEW_PATH
        self.client = httpx2.AsyncClient(
            verify=connection.verify,
            timeout=timeout,
            trust_env=False,
            follow_redirects=False,
        )

    async def review(self, token: str, audience: str) -> TokenReviewStatus:
        body = {
            "apiVersion": "authentication.k8s.io/v1",
            "kind": "TokenReview",
            "spec": {"token": token, "audiences": [audience]},
        }
        headers = {"Accept": "application/json"}
        try:
            api_token = self.connection.token_provider()
            if api_token:
                headers["Authorization"] = f"Bearer {api_token}"
            response = await self.client.post(self.url, json=body, headers=headers)
        except httpx2.TimeoutException as exc:
            raise TokenReviewError("timeout contacting the kube-apiserver") from exc
        except (httpx2.HTTPError, OSError) as exc:
            # Don't include the exception text verbatim in case it holds headers
            raise TokenReviewError(
                f"error contacting the kube-apiserver: {type(exc).__name__}"
            ) from exc

        if not 200 <= response.status_code < 300:
            raise TokenReviewError(
                f"kube-apiserver returned HTTP {response.status_code}"
            )
        try:
            status = response.json().get("status") or {}
            user = status.get("user") or {}
            return TokenReviewStatus(
                authenticated=status.get("authenticated") is True,
                username=user.get("username"),
                audiences=tuple(status.get("audiences") or ()),
                error=status.get("error"),
            )
        except (ValueError, AttributeError) as exc:
            raise TokenReviewError("invalid TokenReview response") from exc

    async def aclose(self) -> None:
        await self.client.aclose()


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


class TTLCache:
    """Bounded LRU cache whose entries have individual expiration times."""

    def __init__(self, max_size: int, clock: Callable[[], float] = time.monotonic):
        self.max_size = max_size
        self.clock = clock
        self._data: OrderedDict[str, tuple[float, Any]] = OrderedDict()

    def get(self, key: str) -> Any | None:
        entry = self._data.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if self.clock() >= expires_at:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return value

    def set(self, key: str, value: Any, ttl: float) -> None:
        if ttl <= 0:
            self._data.pop(key, None)
            return
        self._data[key] = (self.clock() + ttl, value)
        self._data.move_to_end(key)
        while len(self._data) > self.max_size:
            self._data.popitem(last=False)

    def pop(self, key: str) -> None:
        self._data.pop(key, None)

    def __len__(self) -> int:
        return len(self._data)


def unverified_jwt_exp(token: str) -> float | None:
    """Return the `exp` claim of a JWT without verifying it.

    Only used to bound the cache TTL, never to make an auth decision.
    """
    parts = token.split(".")
    if len(parts) != 3:
        return None
    payload = parts[1] + "=" * (-len(parts[1]) % 4)
    try:
        exp = json.loads(base64.urlsafe_b64decode(payload)).get("exp")
    except (ValueError, AttributeError, binascii.Error):
        return None
    if isinstance(exp, bool) or not isinstance(exp, int | float):
        return None
    return float(exp)


# ---------------------------------------------------------------------------
# Authenticator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Decision:
    status: int  # 200 allow, 401, 403 or 503
    reason: str
    username: str | None = None

    @property
    def allowed(self) -> bool:
        return self.status == 200


class TokenReviewAuthenticator:
    def __init__(
        self,
        config: CallerAuthSettings,
        client: TokenReviewClient,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ):
        self.audience = config.token_review_audience
        self.allowed = frozenset(
            sa.strip() for sa in config.allowed_service_accounts if sa.strip()
        )
        self.cache_ttl = config.cache_ttl_seconds
        self.client = client
        self.wall_clock = wall_clock
        self.cache = TTLCache(config.cache_max_size, clock)

    def _ttl(self, token: str) -> float:
        ttl = float(self.cache_ttl)
        exp = unverified_jwt_exp(token)
        if exp is not None:
            ttl = min(ttl, exp - self.wall_clock())
        return ttl

    async def authenticate(self, token: str) -> Decision:
        key = hashlib.sha256(token.encode()).hexdigest()
        cached = self.cache.get(key)
        if cached is not None:
            return cached

        try:
            status = await self.client.review(token, self.audience)
        except TokenReviewError as exc:
            logger.warning(f"TokenReview failed: {exc}")
            # Not cached: it says nothing about the token
            return Decision(503, "token review unavailable")

        decision = self._decide(status)
        self.cache.set(key, decision, self._ttl(token))
        return decision

    def _decide(self, status: TokenReviewStatus) -> Decision:
        if not status.authenticated:
            reason = "token not authenticated"
            if status.error:
                reason += f": {status.error}"
            return Decision(401, reason, status.username)
        # An empty list means the apiserver didn't check the audience
        if self.audience not in status.audiences:
            return Decision(401, "token audience mismatch", status.username)
        if status.username not in self.allowed:
            return Decision(403, "subject not allowed", status.username)
        return Decision(200, "authenticated", status.username)


# ---------------------------------------------------------------------------
# ASGI middleware
# ---------------------------------------------------------------------------


def parse_bearer(headers: list[tuple[bytes, bytes]]) -> str | None:
    """Return the token from exactly one `Authorization: Bearer <token>`."""
    values = [v for k, v in headers if k.lower() == b"authorization"]
    if len(values) != 1:
        return None
    try:
        value = values[0].decode("ascii")
    except UnicodeDecodeError:
        return None
    parts = value.split(" ")
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
        return None
    return parts[1]


def get_authenticated_user(scope_or_request: Any) -> str | None:
    """Return the authenticated username for an ASGI scope or Starlette request."""
    if scope_or_request is None:
        return None
    scope = getattr(scope_or_request, "scope", scope_or_request)
    if not isinstance(scope, dict):
        return None
    return scope.get(SCOPE_USER_KEY)


class TokenReviewMiddleware:
    """Require a valid, allow-listed Kubernetes ServiceAccount token."""

    def __init__(
        self,
        app: ASGIApp,
        authenticator: TokenReviewAuthenticator,
        max_sessions: int = 10000,
    ):
        self.app = app
        self.authenticator = authenticator
        # MCP session id -> subject that created it
        self.sessions = TTLCache(max_sessions)
        self.session_ttl = 24 * 3600

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in UNAUTHENTICATED_PATHS:
            await self.app(scope, receive, send)
            return

        conn = HTTPConnection(scope)
        method, path = scope["method"], scope["path"]
        token = parse_bearer(scope["headers"])
        if token is None:
            logger.info(
                f"Auth denied {method} {path}: missing or malformed "
                "Authorization header"
            )
            await self._deny(scope, receive, send, 401, None)
            return

        decision = await self.authenticator.authenticate(token)
        subject = decision.username or "-"
        if not decision.allowed:
            logger.info(
                f"Auth denied {method} {path}: subject={subject} "
                f"status={decision.status} reason={decision.reason}"
            )
            error = {401: "invalid_token", 403: "insufficient_scope"}.get(
                decision.status, "temporarily_unavailable"
            )
            await self._deny(scope, receive, send, decision.status, error)
            return

        session_id = conn.headers.get(SESSION_HEADER)
        if session_id:
            owner = self.sessions.get(session_id)
            if owner is not None and owner != decision.username:
                logger.info(
                    f"Auth denied {method} {path}: subject={subject} status=403 "
                    "reason=session belongs to a different subject"
                )
                await self._deny(scope, receive, send, 403, "insufficient_scope")
                return

        logger.info(f"Auth allowed {method} {path}: subject={subject}")
        scope[SCOPE_USER_KEY] = decision.username

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                self._track_session(message, method, session_id, decision.username)
            await send(message)

        await self.app(scope, receive, send_wrapper)

    def _track_session(
        self, message: Message, method: str, request_session: str | None, user: str
    ) -> None:
        status = message["status"]
        if method == "DELETE" and request_session and 200 <= status < 300:
            self.sessions.pop(request_session)
            return
        for key, value in message.get("headers", []):
            if key.lower() == SESSION_HEADER.encode():
                new_session = value.decode("latin-1")
                if self.sessions.get(new_session) is None:
                    self.sessions.set(new_session, user, self.session_ttl)

    @staticmethod
    async def _deny(
        scope: Scope, receive: Receive, send: Send, status: int, error: str | None
    ) -> None:
        descriptions = {
            401: "Authentication required",
            403: "Forbidden",
            503: "Authentication service unavailable",
        }
        headers = {}
        if status == 401:
            # RFC 6750: no error code when the request had no credentials
            challenge = f'Bearer realm="{REALM}"'
            if error:
                challenge += f', error="{error}"'
            headers["WWW-Authenticate"] = challenge
        response = JSONResponse(
            {
                "error": error or "invalid_request",
                "error_description": descriptions[status],
            },
            status_code=status,
            headers=headers,
        )
        await response(scope, receive, send)


def create_middleware_factory(
    config: CallerAuthSettings,
) -> tuple[Callable[[ASGIApp], TokenReviewMiddleware], TokenReviewClient]:
    """Load credentials and return a middleware factory and its client.

    Raises KubeConfigError when no credentials can be loaded, so the server
    never starts unauthenticated when auth is enabled.
    """
    connection = load_kube_connection(config)
    client = TokenReviewClient(connection, timeout=config.timeout_seconds)
    authenticator = TokenReviewAuthenticator(config, client)
    logger.info(
        f"Caller authentication enabled: TokenReview against {connection.server} "
        f"with audience {config.token_review_audience!r}, "
        f"{len(authenticator.allowed)} allowed service account(s)"
    )
    return (lambda app: TokenReviewMiddleware(app, authenticator)), client
