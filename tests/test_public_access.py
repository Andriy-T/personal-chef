import os
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.personal_chef import api, safe_fetch, tools
from backend.personal_chef.visitors import VisitorLimits

RECIPE = b"<article>Ingredientes: arroz. Preparaci\xc3\xb3n: cocer.</article>"


def dns(*addresses):
    return [(2, 1, 6, "", (address, 0)) for address in addresses]


class Response:
    def __init__(self, status=200, body=RECIPE, headers=None):
        self.status, self.body, self.headers = status, body, headers or {}

    def stream(self, size, decode_content):
        yield self.body

    def close(self):
        pass


class SafeFetchTests(unittest.TestCase):
    def test_rejects_non_public_addresses(self):
        for address in ("127.0.0.1", "10.0.0.5", "172.16.0.1", "192.168.1.1", "169.254.169.254",
                        "100.64.0.1", "0.0.0.0", "224.0.0.1", "::1", "fc00::1", "fe80::1",
                        "::ffff:127.0.0.1", "64:ff9b::7f00:1", "2002:7f00:1::"):
            with self.subTest(address), patch.object(safe_fetch.socket, "getaddrinfo", return_value=dns(address)):
                with self.assertRaises(safe_fetch.BlockedURL):
                    safe_fetch.fetch_public_page("http://recetas.example/")

    def test_rejects_host_with_any_private_answer(self):
        with patch.object(safe_fetch.socket, "getaddrinfo", return_value=dns("93.184.216.34", "10.0.0.1")):
            with self.assertRaises(safe_fetch.BlockedURL):
                safe_fetch.resolve_public("recetas.example", 443)

    def test_rejects_unusual_urls_before_dns(self):
        with patch.object(safe_fetch.socket, "getaddrinfo") as lookup:
            for url in ("file:///etc/passwd", "ftp://example.com/", "http://user:pw@example.com/",
                        "http://example.com:10000/", "http://example.com:bad/", "http:///x", "nada"):
                with self.subTest(url), self.assertRaises(safe_fetch.BlockedURL):
                    safe_fetch.fetch_public_page(url)
            lookup.assert_not_called()

    def test_numeric_loopback_spellings_are_blocked(self):
        for url in ("http://127.0.0.1/", "http://2130706433/", "http://0x7f000001/", "http://127.1/", "http://[::1]/"):
            with self.subTest(url), self.assertRaises((safe_fetch.BlockedURL, OSError)):
                safe_fetch.fetch_public_page(url)

    def test_connects_to_checked_address_with_original_tls_name(self):
        with patch.object(safe_fetch.socket, "getaddrinfo", return_value=dns("93.184.216.34")) as lookup, \
             patch.object(safe_fetch.urllib3, "HTTPSConnectionPool") as pool:
            pool.return_value.request.return_value = Response()
            safe_fetch.fetch_public_page("https://recetas.example/sopa?x=1")
        lookup.assert_called_once()
        self.assertEqual(pool.call_args.args[0], "93.184.216.34")
        self.assertEqual(pool.call_args.kwargs, {"server_hostname": "recetas.example", "assert_hostname": "recetas.example"})
        self.assertEqual(pool.return_value.request.call_args.args, ("GET", "/sopa?x=1"))
        self.assertEqual(pool.return_value.request.call_args.kwargs["headers"]["Host"], "recetas.example")

    def test_redirect_to_internal_address_is_blocked_without_retry(self):
        answers = {"recetas.example": dns("93.184.216.34"), "169.254.169.254": dns("169.254.169.254")}
        with patch.object(safe_fetch.socket, "getaddrinfo", side_effect=lambda host, *a, **k: answers[host]), \
             patch.object(safe_fetch.urllib3, "HTTPSConnectionPool") as pool, \
             patch.object(safe_fetch.urllib3, "HTTPConnectionPool") as plain:
            pool.return_value.request.return_value = Response(302, headers={"Location": "http://169.254.169.254/latest"})
            result = tools.fetch_page.invoke({"url": "https://recetas.example/"})
        self.assertTrue(result.startswith("Blocked URL"))
        self.assertEqual(pool.return_value.request.call_count, 1)
        plain.assert_not_called()

    def test_follows_public_redirect_and_keeps_accents(self):
        with patch.object(safe_fetch.socket, "getaddrinfo", return_value=dns("93.184.216.34")), \
             patch.object(safe_fetch.urllib3, "HTTPSConnectionPool") as pool:
            pool.return_value.request.side_effect = [
                Response(301, headers={"Location": "/nueva"}),
                Response(headers={"Content-Type": "text/html; charset=utf-8"})]
            result = tools.fetch_page.invoke({"url": "https://recetas.example/vieja"})
        self.assertIn("Preparación", result)
        self.assertEqual(pool.return_value.request.call_args.args[1], "/nueva")

    def test_size_and_redirect_limits(self):
        with patch.object(safe_fetch.socket, "getaddrinfo", return_value=dns("93.184.216.34")), \
             patch.object(safe_fetch.urllib3, "HTTPSConnectionPool") as pool:
            pool.return_value.request.return_value = Response(body=b"x" * (safe_fetch.MAX_BYTES + 1))
            with self.assertRaisesRegex(RuntimeError, "too large"):
                safe_fetch.fetch_public_page("https://recetas.example/")
            pool.return_value.request.return_value = Response(302, headers={"Location": "/otra"})
            with self.assertRaisesRegex(RuntimeError, "redirects"):
                safe_fetch.fetch_public_page("https://recetas.example/")


class VisitorLimitTests(unittest.TestCase):
    def test_identity(self):
        limits = VisitorLimits(2)
        self.assertIsNone(limits.identify(None))
        self.assertIsNone(limits.identify("no-es-una-ip"))
        self.assertEqual(limits.identify("2001:db8::1"), limits.identify("2001:db8::ffff"))
        self.assertNotEqual(limits.identify("2001:db8::1"), limits.identify("2001:db8:0:1::1"))
        self.assertEqual(limits.identify("::ffff:203.0.113.1"), limits.identify("203.0.113.1"))
        self.assertIsNotNone(limits.identify("::1"))
        self.assertNotIn("203", limits.identify("203.0.113.1")[:3])

    def test_day_change_and_concurrency(self):
        now = [datetime(2026, 12, 30, 23, tzinfo=timezone.utc)]
        limits = VisitorLimits(2, clock=lambda: now[0])
        self.assertIsNone(limits.start("a", True))
        self.assertIsNone(limits.start("a", True))
        self.assertEqual(limits.start("a", True), "busy")
        limits.finish("a")
        self.assertEqual(limits.start("a", True), "limit")
        self.assertIsNone(limits.start("a", False))
        now[0] += timedelta(hours=2)
        limits.finish("a")
        self.assertIsNone(limits.start("a", True))


class ApiTests(unittest.TestCase):
    def setUp(self):
        api.sessions.clear()
        environment = {"CHEF_SERVICE_TOKEN": "t", "OPENROUTER_API_KEY": "fake", "CHEF_REQUIRE_VISITOR": "1"}
        for patcher in (patch.dict(os.environ, environment),
                        patch.object(api, "visitors", VisitorLimits(3)),
                        patch.object(api.demo_status, "check", return_value={"available": True, "message": "ok"}),
                        patch.object(api, "create_chef_agent", side_effect=RuntimeError("offline"))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def client(self, address="203.0.113.1"):
        headers = {"x-chef-service-token": "t"}
        if address:
            headers["x-chef-visitor"] = address
        return TestClient(api.app, headers=headers)

    def chat(self, client):
        return client.post("/api/chat", json={"message": "sopa"}).status_code

    def test_deleting_cookie_does_not_reset_limit(self):
        self.assertEqual([self.chat(self.client()) for _ in range(4)], [200, 200, 200, 429])
        self.assertFalse(self.client().get("/api/health").json()["demo_available"])
        self.assertEqual(self.chat(self.client("203.0.113.2")), 200)

    def test_page_loads_do_not_create_sessions(self):
        for _ in range(api.MAX_SESSIONS + 10):
            self.assertEqual(self.client().get("/api/health").status_code, 200)
        self.client().post("/api/reset")
        self.assertEqual(len(api.sessions), 0)

    def test_one_visitor_cannot_fill_the_registry(self):
        with patch.object(api, "visitors", VisitorLimits(100)):
            for _ in range(api.MAX_VISITOR_SESSIONS + 5):
                self.assertEqual(self.chat(self.client()), 200)
        self.assertEqual(len(api.sessions), api.MAX_VISITOR_SESSIONS)

    def test_missing_visitor_is_refused_only_when_required(self):
        self.assertEqual(self.chat(self.client(None)), 503)
        with patch.dict(os.environ, {"CHEF_REQUIRE_VISITOR": "0"}):
            self.assertEqual(self.chat(self.client(None)), 200)

    def test_cookie_session_survives_reset(self):
        client = self.client()
        self.chat(client)
        self.assertEqual(client.post("/api/reset").json(), {"ok": True, "demo_turns_used": 1})
        self.assertEqual(len(api.sessions), 1)


if __name__ == "__main__":
    unittest.main()
