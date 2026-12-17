import base64
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import httpx2
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from rhos_ls_mcps import k8s_auth, settings

AUDIENCE = "openstackclient-mcp.openstack.svc"
ALLOWED = "system:serviceaccount:openstack:openstackassistant-assistant"
OTHER = "system:serviceaccount:openstack:intruder"


def make_jwt(exp=None):
    def enc(data):
        return base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=")

    payload = {"sub": "x"} if exp is None else {"sub": "x", "exp": exp}
    return b".".join([enc({"alg": "RS256"}), enc(payload), b"sig"]).decode()


def auth_config(**overrides):
    values = {
        "enabled": True,
        "token_review_audience": AUDIENCE,
        "allowed_service_accounts": [ALLOWED],
    }
    values.update(overrides)
    return settings.CallerAuthSettings(**values)


def status(authenticated=True, username=ALLOWED, audiences=(AUDIENCE,), error=None):
    return k8s_auth.TokenReviewStatus(
        authenticated=authenticated,
        username=username,
        audiences=tuple(audiences),
        error=error,
    )


class FakeClient:
    """TokenReviewClient replacement returning a status per token."""

    def __init__(self, results=None):
        self.results = results or {}
        self.calls = []

    async def review(self, token, audience):
        self.calls.append((token, audience))
        result = self.results.get(token, status(authenticated=False))
        if isinstance(result, Exception):
            raise result
        return result


class Clock:
    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


class SettingsTests(unittest.TestCase):
    def test_disabled_by_default(self):
        config = settings.Settings()
        self.assertFalse(config.auth.enabled)
        self.assertEqual(config.auth.cache_ttl_seconds, 60)

    def test_disabled_does_not_require_fields(self):
        settings.Settings(auth={"enabled": False})

    def test_valid_enabled_configuration(self):
        config = settings.Settings(
            auth={
                "enabled": True,
                "type": "kubernetes_tokenreview",
                "token_review_audience": AUDIENCE,
                "allowed_service_accounts": [ALLOWED],
            }
        )
        self.assertEqual(config.auth.token_review_audience, AUDIENCE)

    def test_enabled_requires_audience(self):
        for audience in (None, "", "  "):
            with (
                self.subTest(audience=audience),
                self.assertRaisesRegex(ValueError, "token_review_audience"),
            ):
                settings.Settings(
                    auth={
                        "enabled": True,
                        "token_review_audience": audience,
                        "allowed_service_accounts": [ALLOWED],
                    }
                )

    def test_enabled_requires_allow_list(self):
        for allowed in ([], [""]):
            with (
                self.subTest(allowed=allowed),
                self.assertRaisesRegex(ValueError, "allowed_service_accounts"),
            ):
                settings.Settings(
                    auth={
                        "enabled": True,
                        "token_review_audience": AUDIENCE,
                        "allowed_service_accounts": allowed,
                    }
                )

    def test_rejects_unknown_type(self):
        with self.assertRaises(ValueError):
            auth_config(type="oidc")

    def test_rejects_combination_with_static_token(self):
        with self.assertRaisesRegex(ValueError, "mcp_transport_security.token"):
            settings.Settings(
                auth=auth_config().model_dump(),
                mcp_transport_security={"token": "secret"},
            )


class JWTExpTests(unittest.TestCase):
    def test_reads_exp(self):
        self.assertEqual(k8s_auth.unverified_jwt_exp(make_jwt(exp=1234)), 1234.0)

    def test_invalid_tokens(self):
        for token in ("opaque", "a.b.c", make_jwt(), "a.!!!.c"):
            with self.subTest(token=token):
                self.assertIsNone(k8s_auth.unverified_jwt_exp(token))


class TTLCacheTests(unittest.TestCase):
    def test_expiration_and_lru_bound(self):
        clock = Clock(0)
        cache = k8s_auth.TTLCache(2, clock)
        cache.set("a", 1, 10)
        cache.set("b", 2, 10)
        cache.get("a")  # b becomes the least recently used
        cache.set("c", 3, 10)
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.get("a"), 1)
        clock.now = 10
        self.assertIsNone(cache.get("a"))
        cache.set("d", 4, 0)
        self.assertIsNone(cache.get("d"))


class AuthenticatorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.clock = Clock(0)
        self.wall = Clock(1_000_000)
        self.client = FakeClient()

    def authenticator(self, **overrides):
        return k8s_auth.TokenReviewAuthenticator(
            auth_config(**overrides), self.client, self.clock, self.wall
        )

    async def test_success(self):
        self.client.results["tok"] = status()
        decision = await self.authenticator().authenticate("tok")
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.username, ALLOWED)
        self.assertEqual(self.client.calls, [("tok", AUDIENCE)])

    async def test_not_authenticated(self):
        self.client.results["tok"] = status(authenticated=False, error="expired")
        decision = await self.authenticator().authenticate("tok")
        self.assertEqual(decision.status, 401)
        self.assertIn("expired", decision.reason)

    async def test_audience_missing_or_empty(self):
        for audiences in ((), ("other-audience",)):
            with self.subTest(audiences=audiences):
                self.client.results["tok"] = status(audiences=audiences)
                decision = await self.authenticator().authenticate("tok")
                self.assertEqual(decision.status, 401)
                self.assertEqual(decision.reason, "token audience mismatch")

    async def test_subject_not_allowed(self):
        self.client.results["tok"] = status(username=OTHER)
        decision = await self.authenticator().authenticate("tok")
        self.assertEqual(decision.status, 403)
        self.assertEqual(decision.username, OTHER)

    async def test_apiserver_failure_fails_closed_and_is_not_cached(self):
        self.client.results["tok"] = k8s_auth.TokenReviewError("timeout")
        authenticator = self.authenticator()
        decision = await authenticator.authenticate("tok")
        self.assertEqual(decision.status, 503)
        self.assertFalse(decision.allowed)
        await authenticator.authenticate("tok")
        self.assertEqual(len(self.client.calls), 2)

    async def test_cache_hit_avoids_second_review(self):
        self.client.results["good"] = status()
        self.client.results["bad"] = status(authenticated=False)
        authenticator = self.authenticator()
        for token in ("good", "bad"):
            first = await authenticator.authenticate(token)
            second = await authenticator.authenticate(token)
            self.assertEqual(first, second)
        self.assertEqual([c[0] for c in self.client.calls], ["good", "bad"])

    async def test_cache_key_is_hash_of_token(self):
        self.client.results["tok"] = status()
        authenticator = self.authenticator()
        await authenticator.authenticate("tok")
        self.assertNotIn("tok", authenticator.cache._data)
        self.assertEqual(len(authenticator.cache), 1)

    async def test_cache_expires_after_ttl(self):
        self.client.results["tok"] = status()
        authenticator = self.authenticator(cache_ttl_seconds=60)
        await authenticator.authenticate("tok")
        self.clock.now = 59
        await authenticator.authenticate("tok")
        self.assertEqual(len(self.client.calls), 1)
        self.clock.now = 60
        await authenticator.authenticate("tok")
        self.assertEqual(len(self.client.calls), 2)

    async def test_cache_entry_expires_at_token_exp(self):
        token = make_jwt(exp=self.wall.now + 10)
        self.client.results[token] = status()
        authenticator = self.authenticator(cache_ttl_seconds=60)
        await authenticator.authenticate(token)
        self.clock.now = 9
        await authenticator.authenticate(token)
        self.assertEqual(len(self.client.calls), 1)
        self.clock.now = 10
        await authenticator.authenticate(token)
        self.assertEqual(len(self.client.calls), 2)

    async def test_expired_token_is_not_cached(self):
        token = make_jwt(exp=self.wall.now - 1)
        self.client.results[token] = status()
        authenticator = self.authenticator()
        await authenticator.authenticate(token)
        await authenticator.authenticate(token)
        self.assertEqual(len(self.client.calls), 2)

    async def test_cache_disabled(self):
        self.client.results["tok"] = status()
        authenticator = self.authenticator(cache_ttl_seconds=0)
        await authenticator.authenticate("tok")
        await authenticator.authenticate("tok")
        self.assertEqual(len(self.client.calls), 2)


class ParseBearerTests(unittest.TestCase):
    def test_parse(self):
        cases = {
            "Bearer abc": "abc",
            "bearer abc": "abc",
            "BEARER abc": "abc",
            "Basic abc": None,
            "Bearer": None,
            "Bearer ": None,
            "Bearer a b": None,
            "Bearer  abc": None,
            "abc": None,
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                headers = [(b"authorization", value.encode())]
                self.assertEqual(k8s_auth.parse_bearer(headers), expected)

    def test_missing_or_repeated_header(self):
        self.assertIsNone(k8s_auth.parse_bearer([]))
        header = (b"authorization", b"Bearer abc")
        self.assertIsNone(k8s_auth.parse_bearer([header, header]))

    def test_non_ascii(self):
        headers = [(b"authorization", "Bearer \u00e9".encode())]
        self.assertIsNone(k8s_auth.parse_bearer(headers))


class MiddlewareTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = FakeClient(
            {
                "good": status(),
                "other": status(username="system:serviceaccount:openstack:second"),
                "intruder": status(username=OTHER),
                "wrong-aud": status(audiences=("x",)),
                "down": k8s_auth.TokenReviewError("timeout"),
            }
        )
        config = auth_config(
            allowed_service_accounts=[
                ALLOWED,
                "system:serviceaccount:openstack:second",
            ]
        )
        self.authenticator = k8s_auth.TokenReviewAuthenticator(config, self.client)
        self.reached = []

        async def endpoint(request: Request) -> Response:
            self.reached.append(k8s_auth.get_authenticated_user(request))
            headers = {}
            if request.method == "POST" and "mcp-session-id" not in request.headers:
                headers["mcp-session-id"] = f"session-{len(self.reached)}"
            return JSONResponse({"ok": True}, headers=headers)

        async def health(request: Request) -> Response:
            return JSONResponse({"status": "ok"})

        app = Starlette(
            routes=[
                Route("/health", health),
                Route("/openstack/", endpoint, methods=["GET", "POST", "DELETE"]),
            ]
        )
        self.app = k8s_auth.TokenReviewMiddleware(app, self.authenticator)

    def http(self):
        return httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=self.app),
            base_url="http://mcp.example.test",
        )

    @staticmethod
    def bearer(token):
        return {"Authorization": f"Bearer {token}"}

    async def test_health_is_unauthenticated(self):
        async with self.http() as http:
            response = await http.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.client.calls, [])

    async def test_missing_and_malformed_header(self):
        async with self.http() as http:
            for headers in ({}, {"Authorization": "Basic Zm9vOmJhcg=="}):
                for method in ("GET", "POST", "DELETE"):
                    with self.subTest(headers=headers, method=method):
                        response = await http.request(
                            method, "/openstack/", headers=headers
                        )
                        self.assertEqual(response.status_code, 401)
                        self.assertEqual(
                            response.headers["www-authenticate"],
                            'Bearer realm="lightspeed-mcps"',
                        )
        self.assertEqual(self.reached, [])
        self.assertEqual(self.client.calls, [])

    async def test_denials(self):
        async with self.http() as http:
            for token, code in (
                ("unknown", 401),
                ("wrong-aud", 401),
                ("intruder", 403),
                ("down", 503),
            ):
                with self.subTest(token=token):
                    response = await http.post(
                        "/openstack/", headers=self.bearer(token)
                    )
                    self.assertEqual(response.status_code, code)
                    self.assertNotIn("mcp-session-id", response.headers)
                    if code == 401:
                        self.assertIn(
                            'error="invalid_token"',
                            response.headers["www-authenticate"],
                        )
        self.assertEqual(self.reached, [])

    async def test_success_propagates_identity(self):
        async with self.http() as http:
            for method in ("GET", "POST", "DELETE"):
                response = await http.request(
                    method, "/openstack/", headers=self.bearer("good")
                )
                self.assertEqual(response.status_code, 200)
        self.assertEqual(self.reached, [ALLOWED] * 3)

    async def test_token_never_logged(self):
        async with self.http() as http:
            with self.assertLogs(k8s_auth.logger, "INFO") as logs:
                for token in ("good", "intruder", "unknown", "down"):
                    await http.post("/openstack/", headers=self.bearer(token))
        output = "\n".join(logs.output)
        self.assertIn(f"subject={ALLOWED}", output)
        self.assertIn(f"subject={OTHER}", output)
        for token in ("good", "intruder", "unknown", "down"):
            self.assertNotIn(f"Bearer {token}", output)
            self.assertNotIn(f"={token}", output)

    async def test_session_bound_to_subject(self):
        async with self.http() as http:
            response = await http.post("/openstack/", headers=self.bearer("good"))
            session = response.headers["mcp-session-id"]
            # Same subject can keep using the session
            response = await http.post(
                "/openstack/",
                headers={**self.bearer("good"), "mcp-session-id": session},
            )
            self.assertEqual(response.status_code, 200)
            # A different allowed subject can't
            for method in ("GET", "POST", "DELETE"):
                response = await http.request(
                    method,
                    "/openstack/",
                    headers={**self.bearer("other"), "mcp-session-id": session},
                )
                self.assertEqual(response.status_code, 403, method)
            # Owner terminates the session, which releases the binding
            response = await http.delete(
                "/openstack/",
                headers={**self.bearer("good"), "mcp-session-id": session},
            )
            self.assertEqual(response.status_code, 200)
        self.assertIsNone(self.app.sessions.get(session))
        self.assertEqual(self.reached, [ALLOWED, ALLOWED, ALLOWED])

    async def test_non_http_scopes_pass_through(self):
        seen = []

        async def app(scope, receive, send):
            seen.append(scope["type"])

        middleware = k8s_auth.TokenReviewMiddleware(app, self.authenticator)
        await middleware({"type": "lifespan"}, None, None)
        self.assertEqual(seen, ["lifespan"])


class TokenReviewClientTests(unittest.IsolatedAsyncioTestCase):
    def client(self, handler, token="api-token"):  # noqa: S107
        connection = k8s_auth.KubeConnection(
            server="https://kube.example.test:6443/",
            verify=False,
            token_provider=lambda: token,
        )
        client = k8s_auth.TokenReviewClient(connection, timeout=5)
        client.client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        return client

    async def test_sends_token_review(self):
        requests = []

        def handler(request):
            requests.append(request)
            return httpx2.Response(
                201,
                json={
                    "status": {
                        "authenticated": True,
                        "user": {"username": ALLOWED},
                        "audiences": [AUDIENCE],
                    }
                },
            )

        client = self.client(handler)
        result = await client.review("caller-token", AUDIENCE)
        await client.aclose()
        self.assertEqual(result, status())
        request = requests[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(
            str(request.url),
            "https://kube.example.test:6443/apis/authentication.k8s.io/v1/tokenreviews",
        )
        self.assertEqual(request.headers["authorization"], "Bearer api-token")
        body = json.loads(request.content)
        self.assertEqual(body["kind"], "TokenReview")
        self.assertEqual(
            body["spec"], {"token": "caller-token", "audiences": [AUDIENCE]}
        )

    async def test_unauthenticated_response(self):
        client = self.client(
            lambda r: httpx2.Response(
                201, json={"status": {"authenticated": False, "error": "bad"}}
            ),
            token=None,
        )
        result = await client.review("t", AUDIENCE)
        self.assertFalse(result.authenticated)
        self.assertEqual(result.audiences, ())
        self.assertEqual(result.error, "bad")

    async def test_failures_raise(self):
        def timeout(request):
            raise httpx2.ReadTimeout("timed out", request=request)

        def refused(request):
            raise httpx2.ConnectError("refused", request=request)

        handlers = {
            "timeout": timeout,
            "connect": refused,
            "403": lambda r: httpx2.Response(403, json={}),
            "500": lambda r: httpx2.Response(500, text="boom"),
            "not json": lambda r: httpx2.Response(201, text="nope"),
            "not object": lambda r: httpx2.Response(201, json=[1]),
        }
        for name, handler in handlers.items():
            with self.subTest(name), self.assertRaises(k8s_auth.TokenReviewError):
                await self.client(handler).review("t", AUDIENCE)


class KubeConnectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())

    def write(self, name, content):
        path = os.path.join(self.tmp, name)
        with open(path, "w") as f:
            f.write(content)
        return path

    def kubeconfig(self, cluster, user):
        return self.write(
            "kubeconfig",
            json.dumps(
                {
                    "current-context": "ctx",
                    "contexts": [
                        {"name": "ctx", "context": {"cluster": "c", "user": "u"}}
                    ],
                    "clusters": [{"name": "c", "cluster": cluster}],
                    "users": [{"name": "u", "user": user}],
                }
            ),
        )

    def test_in_cluster_requires_env(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            self.assertRaisesRegex(k8s_auth.KubeConfigError, "auth.kubeconfig"),
        ):
            k8s_auth.load_kube_connection(auth_config())

    def test_in_cluster_requires_files(self):
        env = {"KUBERNETES_SERVICE_HOST": "10.0.0.1", "KUBERNETES_SERVICE_PORT": "443"}
        with (
            patch.dict(os.environ, env),
            patch.object(k8s_auth, "IN_CLUSTER_TOKEN_FILE", "/nonexistent/token"),
            self.assertRaisesRegex(k8s_auth.KubeConfigError, "not found"),
        ):
            k8s_auth.load_in_cluster_config()

    def test_in_cluster(self):
        token_file = self.write("token", "sa-token\n")
        env = {"KUBERNETES_SERVICE_HOST": "fd00::1", "KUBERNETES_SERVICE_PORT": "443"}
        with (
            patch.dict(os.environ, env),
            patch.object(k8s_auth, "IN_CLUSTER_TOKEN_FILE", token_file),
            patch.object(k8s_auth, "IN_CLUSTER_CA_FILE", token_file),
            patch.object(k8s_auth.ssl, "create_default_context") as ctx,
        ):
            connection = k8s_auth.load_in_cluster_config()
        ctx.assert_called_once_with(cafile=token_file)
        self.assertEqual(connection.server, "https://[fd00::1]:443")
        self.assertEqual(connection.token_provider(), "sa-token")
        # Rotated tokens are picked up
        self.write("token", "rotated")
        self.assertEqual(connection.token_provider(), "rotated")

    def test_kubeconfig_token(self):
        path = self.kubeconfig(
            {
                "server": "https://api.example.test:6443",
                "insecure-skip-tls-verify": True,
            },
            {"token": "static"},
        )
        connection = k8s_auth.load_kube_connection(auth_config(kubeconfig=path))
        self.assertEqual(connection.server, "https://api.example.test:6443")
        self.assertEqual(connection.token_provider(), "static")

    def test_kubeconfig_token_file_and_ca(self):
        self.write("token", "from-file")
        with patch.object(k8s_auth.ssl, "create_default_context") as ctx:
            path = self.kubeconfig(
                {"server": "https://api", "certificate-authority": "ca.crt"},
                {"tokenFile": "token"},
            )
            connection = k8s_auth.load_kubeconfig(path)
            ctx.assert_called_once_with(cafile=os.path.join(self.tmp, "ca.crt"))
            self.assertEqual(connection.token_provider(), "from-file")

            ca_data = base64.b64encode(b"PEM").decode()
            path = self.kubeconfig(
                {"server": "https://api", "certificate-authority-data": ca_data},
                {
                    "client-certificate-data": base64.b64encode(b"cert").decode(),
                    "client-key-data": base64.b64encode(b"key").decode(),
                },
            )
            connection = k8s_auth.load_kubeconfig(path)
            ctx.assert_called_with(cadata="PEM")
            ctx.return_value.load_cert_chain.assert_called_once()
            self.assertIsNone(connection.token_provider())

    def test_kubeconfig_errors(self):
        cases = {
            "missing file": os.path.join(self.tmp, "missing"),
            "no context": self.write("empty", "{}"),
            "no server": self.kubeconfig({}, {"token": "t"}),
            "no credentials": self.kubeconfig(
                {"server": "https://api", "insecure-skip-tls-verify": True},
                {"exec": {"command": "get-token"}},
            ),
            "bad token file": self.kubeconfig(
                {"server": "https://api", "insecure-skip-tls-verify": True},
                {"tokenFile": "missing-token"},
            ),
            "bad ca": self.kubeconfig(
                {"server": "https://api", "certificate-authority": "missing.crt"},
                {"token": "t"},
            ),
        }
        for name, path in cases.items():
            with self.subTest(name), self.assertRaises(k8s_auth.KubeConfigError):
                k8s_auth.load_kubeconfig(path)

    def test_create_middleware_factory(self):
        path = self.kubeconfig(
            {"server": "https://api", "insecure-skip-tls-verify": True},
            {"token": "t"},
        )
        factory, client = k8s_auth.create_middleware_factory(
            auth_config(kubeconfig=path)
        )
        self.assertIsInstance(client, k8s_auth.TokenReviewClient)
        middleware = factory(object())
        self.assertIsInstance(middleware, k8s_auth.TokenReviewMiddleware)


class GetAuthenticatedUserTests(unittest.TestCase):
    def test_lookup(self):
        scope = {k8s_auth.SCOPE_USER_KEY: ALLOWED}
        self.assertEqual(k8s_auth.get_authenticated_user(scope), ALLOWED)
        self.assertIsNone(k8s_auth.get_authenticated_user(None))
        self.assertIsNone(k8s_auth.get_authenticated_user({}))
        self.assertIsNone(k8s_auth.get_authenticated_user("x"))
