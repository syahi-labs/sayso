"""The OpenAI-compatible refiner, against a fake server on 127.0.0.1. No real LLM is contacted."""
import contextlib
import json
import socket
import threading
import time
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from sayso.config import Config, load_config
from sayso.doctor import privacy_detail, remote_hosts, run_checks
from sayso.factories import make_refiner
from sayso.pipeline import finalize
from sayso.refine import endpoint
from sayso.refine.base import system_prompt
from sayso.refine.endpoint import is_loopback_host, validate_base_url
from sayso.refine.openai_refiner import OpenAIRefiner, list_models, read_key

from test_doctor import by_name, probes

AT = chr(64)  # built, not typed, so no line in this file reads as an email address
KEY = "k-test-0123456789abcdef"
RAW = "um मैं आज uh meeting में हूँ"
CLEAN = "मैं आज meeting में हूँ।"


class Fake:
    """A threading HTTP server that records every request and answers from `self.reply`."""

    def __init__(self):
        self.requests = []
        self.status = 200
        self.body = None            # bytes; None = a normal chat completion for `self.content`
        self.content = CLEAN
        self.finish = "stop"
        self.delay = 0.0
        self.location = None        # answer 302 to this URL
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # keep pytest output quiet
                pass

            def _serve(self):
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b""
                outer.requests.append({"method": self.command, "path": self.path,
                                       "headers": dict(self.headers.items()),
                                       "json": json.loads(raw) if raw else None})
                if outer.delay:
                    time.sleep(outer.delay)
                if outer.location:
                    self.send_response(302)
                    self.send_header("Location", outer.location)
                    self.end_headers()
                    return
                if outer.body is not None:
                    body = outer.body
                elif self.command == "GET":
                    body = json.dumps({"data": [{"id": "model-a"}, {"id": "model-b"}]}).encode()
                else:
                    body = json.dumps({"choices": [{"message": {"content": outer.content},
                                                    "finish_reason": outer.finish}]}).encode()
                self.send_response(outer.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except OSError:
                    pass

            do_GET = do_POST = _serve

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02},
                         daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake():
    f = Fake()
    yield f
    f.close()


def make(fake, **kw):
    kw.setdefault("timeout_s", 5.0)
    return OpenAIRefiner("model-a", fake.url, **kw)


# --- request shape ---------------------------------------------------------------------------

def test_posts_the_chat_completions_shape_and_returns_the_cleaned_text(fake):
    r = make(fake).refine(RAW, "clean")
    assert (r.text, r.used_fallback, r.reason, r.backend) == (CLEAN, False, "", "openai")
    (req,) = fake.requests
    assert req["method"] == "POST" and req["path"] == "/v1/chat/completions"
    body = req["json"]
    assert body["model"] == "model-a"
    assert body["temperature"] == 0
    assert body["max_tokens"] == 1024
    assert body["stream"] is False
    assert body["messages"] == [{"role": "system", "content": system_prompt("clean")},
                                {"role": "user", "content": RAW}]
    assert req["headers"]["Content-Type"] == "application/json"


def test_a_trailing_slash_on_the_base_url_is_fine(fake):
    OpenAIRefiner("model-a", fake.url + "/", 5.0).refine(RAW, "clean")
    assert fake.requests[0]["path"] == "/v1/chat/completions"


@pytest.mark.parametrize("mode", ["clean", "hindi", "english", "formal"])
def test_the_mode_picks_the_system_prompt(fake, mode):
    make(fake).refine(RAW, mode)
    assert fake.requests[0]["json"]["messages"][0]["content"] == system_prompt(mode)


def test_a_bad_mode_raises_before_any_request(fake):
    with pytest.raises(ValueError):
        make(fake).refine(RAW, "shout")
    assert fake.requests == []


def test_the_per_app_mode_reaches_the_server_through_finalize(fake):
    """session.process_audio hands finalize a RefineCfg whose mode is the app's mode."""
    fake.content = "We ship on Monday."
    cfg = load_config(None, {"refine.backend": "openai", "refine.base_url": fake.url,
                             "refine.mode": "formal", "refine.skip_short_words": 0,
                             "refine.model": "model-a"})
    out = finalize("okay so uh we ship on Monday", cfg.refine, make(fake))
    assert fake.requests[0]["json"]["messages"][0]["content"] == system_prompt("formal")
    assert out.refine_backend == "openai" and not out.used_fallback


@pytest.mark.parametrize("half, shown", [("\\ud83d", "\ufffd"), ("\\ude00", "\ufffd"),
                                         ("\\ud83d\\ude00", "\U0001f600")])
def test_half_an_emoji_from_the_server_costs_no_dictation(fake, half, shown):
    """JSON can hold half an emoji. No clipboard and no history file takes one, and formal, which
    may change words, let it through. A whole emoji stays what it is."""
    fake.body = ('{"choices": [{"message": {"content": "We meet tomorrow. ' + half
                 + '"}, "finish_reason": "stop"}]}').encode()
    r = make(fake).refine("um we meet tomorrow", "formal")
    assert (r.text, r.used_fallback) == (f"We meet tomorrow. {shown}", False)
    r.text.encode()


# --- the key ---------------------------------------------------------------------------------

def test_no_authorization_header_without_a_key(fake):
    make(fake).refine(RAW, "clean")
    assert "Authorization" not in fake.requests[0]["headers"]


def test_authorization_header_when_a_key_is_set(fake):
    make(fake, api_key=KEY).refine(RAW, "clean")
    assert fake.requests[0]["headers"]["Authorization"] == f"Bearer {KEY}"


def test_the_key_comes_from_the_named_environment_variable(monkeypatch):
    monkeypatch.delenv("SAYSO_REFINE_API_KEY", raising=False)
    assert read_key() == ""
    monkeypatch.setenv("SAYSO_REFINE_API_KEY", f"  {KEY}\n")
    assert read_key() == KEY
    monkeypatch.setenv("OTHER_KEY_VAR", "other")
    assert read_key("OTHER_KEY_VAR") == "other"


def test_the_key_never_shows_in_a_result_a_repr_or_the_history_record(fake):
    for status in (401, 500):
        fake.status = status
        fake.body = json.dumps({"error": f"bad key {KEY}"}).encode()
        r = make(fake, api_key=KEY).refine(RAW, "clean")
        assert r.used_fallback and r.reason == f"http_{status}"
        assert KEY not in repr(r) and KEY not in r.reason
    assert KEY not in repr(make(fake, api_key=KEY))


def test_the_key_never_shows_in_the_finalized_record(fake):
    fake.status = 401
    fake.body = KEY.encode()
    cfg = load_config(None, {"refine.skip_short_words": 0})
    out = finalize(RAW, cfg.refine, make(fake, api_key=KEY))
    assert out.used_fallback and KEY not in repr(out)


# --- every failure returns the raw text -------------------------------------------------------

def assert_raw(r, reason):
    assert r.used_fallback is True and r.reason == reason and r.backend == "openai"
    assert r.text == RAW


def test_non_200_falls_back(fake):
    fake.status = 503
    assert_raw(make(fake).refine(RAW, "clean"), "http_503")
    fake.status = 404
    assert_raw(make(fake).refine(RAW, "clean"), "http_404")


def test_a_2xx_that_is_not_200_falls_back(fake):
    fake.status = 204
    fake.body = b""
    assert_raw(make(fake).refine(RAW, "clean"), "http_204")


@pytest.mark.parametrize("body", [b"not json", b"\xff\xfe", b"[]", b"{}", b'{"choices": []}',
                                  b'{"choices": [{"message": 3}]}',
                                  b'{"choices": [{"message": {"content": 7}}]}'])
def test_malformed_json_falls_back(fake, body):
    fake.body = body
    assert_raw(make(fake).refine(RAW, "clean"), "bad_json")


def test_null_or_empty_content_falls_back_as_empty(fake):
    fake.body = b'{"choices": [{"message": {"content": null}}]}'
    assert_raw(make(fake).refine(RAW, "clean"), "empty")
    fake.body = None
    fake.content = "   "
    assert_raw(make(fake).refine(RAW, "clean"), "empty")


def test_a_slow_server_times_out_and_the_paste_does_not_wait(fake):
    fake.delay = 2.0
    t0 = time.monotonic()
    r = make(fake, timeout_s=0.3).refine(RAW, "clean")
    assert_raw(r, "timeout")
    assert time.monotonic() - t0 < 1.5


def test_a_closed_port_falls_back_as_unreachable():
    f = Fake()
    url = f.url
    f.close()
    assert_raw(OpenAIRefiner("m", url, 2.0).refine(RAW, "clean"), "unreachable")


def test_a_reply_cut_off_by_max_tokens_falls_back(fake):
    fake.finish = "length"
    assert_raw(make(fake).refine(RAW, "clean"), "truncated")


def test_an_oversized_body_falls_back(fake):
    fake.body = b'{"choices": [{"message": {"content": "' + b"a" * (2 << 20) + b'"}}]}'
    assert_raw(make(fake).refine(RAW, "clean"), "too_large")


def test_a_redirect_is_not_followed_and_the_text_goes_nowhere_else(fake):
    other = Fake()
    try:
        fake.location = other.url + "/chat/completions"
        r = make(fake, api_key=KEY).refine(RAW, "clean")
        assert r.used_fallback and r.reason == "http_302"
        assert other.requests == []
    finally:
        other.close()


# --- the shared guards -----------------------------------------------------------------------

def test_word_drift_guard_applies(fake):
    fake.content = "मैं आज meeting में नहीं हूँ।"
    assert_raw(make(fake).refine(RAW, "clean"), "word_drift")


def test_length_guard_applies_in_hindi_mode(fake):
    fake.content = "मैं आज meeting में हूँ। " + " ".join(f"शब्द{chr(0x0966 + i)}" for i in range(9))
    assert_raw(make(fake).refine(RAW, "hindi"), "length_ratio")


def test_script_flip_guard_applies(fake):
    fake.content = "Main aaj meeting mein hoon."
    r = make(fake).refine("मैं आज मीटिंग में हूँ", "formal")
    assert r.used_fallback and r.reason == "script_flip"


def test_repetition_loop_in_the_reply_is_trimmed_and_reported(fake):
    fake.content = "No. No."  # the reply says the input twice over
    r = make(fake).refine("uh no", "clean")
    assert (r.text, r.used_fallback, r.loop_trimmed) == ("No.", False, True)


def test_input_loop_trim_is_carried_on_a_fallback(fake):
    fake.status = 500
    r = make(fake).refine("so " + "yes " * 30 + "done", "clean")
    assert r.used_fallback and r.loop_trimmed is True


# --- the address -----------------------------------------------------------------------------

@pytest.mark.parametrize("url", ["http://localhost:1234/v1", "http://127.0.0.1:8080/v1",
                                 "http://127.5.5.5/v1", "http://[::1]:1234/v1",
                                 "https://evil.localhost:1234/v1", "http://localhost.:1234/v1", "https://llm.example.com/v1",
                                 "https://192.0.2.1:8443/v1", "https://llm.example.com/v1/"])
def test_allowed_addresses(url):
    assert validate_base_url(url) == url.rstrip("/")
    OpenAIRefiner("m", url, 1.0)  # construction does not touch the network


@pytest.mark.parametrize("url", ["", "   ", "localhost:1234/v1", "ftp://localhost/v1",
                                 "http://", "http://llm.example.com/v1", "http://192.0.2.1/v1",
                                 "http://0.0.0.0:1234/v1", "http://evil.localhost:1234/v1", "http://localhost.example.com/v1",
                                 f"http://user:pw{AT}localhost:1234/v1", f"https://u{AT}host.example/v1",
                                 "https://host.example/v1?key=abc", "https://host.example/v1#x",
                                 "http://localhost:notaport/v1"])
def test_refused_addresses(url):
    with pytest.raises(ValueError):
        validate_base_url(url)
    with pytest.raises(ValueError):
        OpenAIRefiner("m", url, 1.0)


def test_what_is_wrong_with_an_address_is_said_in_whole_sentences():
    """The app shows them, on the Settings page with a sentence of its own behind."""
    for says in (endpoint._REFINE, endpoint._REMOTE):
        assert [k for k, text in says.items() if not text.endswith(".")] == []


def test_refusal_messages_name_the_problem_and_carry_no_credentials():
    with pytest.raises(ValueError) as e:
        validate_base_url("http://llm.example.com/v1")
    assert "https" in str(e.value) and "unencrypted" in str(e.value)
    with pytest.raises(ValueError) as e:
        validate_base_url(f"https://user:hunter2{AT}llm.example.com/v1")
    assert "hunter2" not in str(e.value)


def test_loopback_helper():
    assert is_loopback_host("LOCALHOST") and is_loopback_host("::1") and is_loopback_host("127.0.0.2")
    assert is_loopback_host("localhost.") and not is_loopback_host("evil.localhost")
    assert not is_loopback_host("0.0.0.0") and not is_loopback_host("10.0.0.5")
    assert not is_loopback_host("") and not is_loopback_host("example.com")


def test_config_has_no_default_remote_url():
    cfg = Config()
    assert cfg.refine.base_url == "" and cfg.refine.backend == "basic"
    assert cfg.refine.api_key_env == "SAYSO_REFINE_API_KEY"


def test_config_load_refuses_openai_without_a_usable_address():
    with pytest.raises(ValueError, match="base_url"):
        load_config(None, {"refine.backend": "openai"})
    with pytest.raises(ValueError, match="https"):
        load_config(None, {"refine.backend": "openai",
                           "refine.base_url": "http://llm.example.com/v1"})
    # a bad address is only an error when the openai backend is the one chosen
    assert load_config(None, {"refine.base_url": "http://llm.example.com/v1"}).refine.backend == "basic"
    for empty in ("", "  "):
        with pytest.raises(ValueError, match="refine.model is empty"):
            load_config(None, {"refine.backend": "openai", "refine.model": empty,
                               "refine.base_url": "http://localhost:1234/v1"})
    ok = load_config(None, {"refine.backend": "openai", "refine.base_url": "http://localhost:1234/v1",
                            "refine.model": "some-model"})
    assert ok.refine.model == "some-model"


def test_config_loads_the_keys_from_a_toml_file(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[refine]\nbackend = "openai"\nbase_url = "https://llm.example.com/v1"\n'
                 'model = "m"\napi_key_env = "MY_KEY"\n', encoding="utf-8")
    cfg = load_config(p)
    assert (cfg.refine.base_url, cfg.refine.api_key_env) == ("https://llm.example.com/v1", "MY_KEY")


# --- the factory ------------------------------------------------------------------------------

def test_factory_builds_the_refiner_with_the_key_from_the_environment(fake, monkeypatch):
    cfg = load_config(None, {"refine.backend": "openai", "refine.base_url": fake.url,
                             "refine.model": "model-a", "refine.timeout_s": 4})
    monkeypatch.delenv("SAYSO_REFINE_API_KEY", raising=False)
    r = make_refiner(cfg)
    assert isinstance(r, OpenAIRefiner) and r.model == "model-a" and r.timeout_s == 4.0
    r.refine(RAW, "clean")
    assert "Authorization" not in fake.requests[0]["headers"]
    monkeypatch.setenv("SAYSO_REFINE_API_KEY", KEY)
    make_refiner(cfg).refine(RAW, "clean")
    assert fake.requests[1]["headers"]["Authorization"] == f"Bearer {KEY}"


# --- warm-up ----------------------------------------------------------------------------------

def test_warmup_on_loopback_sends_one_token_and_not_a_dictation(fake):
    r = make(fake)
    assert r.warmup() >= 0 and r.last_warmup_error == ""
    (req,) = fake.requests
    assert req["path"] == "/v1/chat/completions" and req["json"]["max_tokens"] == 1
    assert req["json"]["messages"] == [{"role": "user", "content": "ok"}]


def test_warmup_can_take_longer_than_a_dictation_waits(fake):
    """A server that loads the model first needs more time than a paste can wait."""
    r = make(fake, timeout_s=0.2)
    fake.delay = 0.6
    r.warmup(timeout_s=5.0)
    assert r.last_warmup_error == ""
    assert_raw(r.refine(RAW, "clean"), "timeout")


def test_warmup_records_the_reason_and_never_raises(fake):
    fake.status = 500
    r = make(fake)
    r.warmup()
    assert r.last_warmup_error == "http_500"


def test_warmup_off_this_mac_only_lists_models(monkeypatch):
    seen = []

    def fake_http(method, url, key, timeout_s, clock, body=None):
        seen.append((method, url, body))
        return {"data": []}

    monkeypatch.setattr("sayso.refine.openai_refiner._http", fake_http)
    r = OpenAIRefiner("m", "https://llm.example.com/v1", 3.0, api_key=KEY)
    r.warmup()
    assert seen == [("GET", "https://llm.example.com/v1/models", None)]
    assert r.last_warmup_error == ""


# --- doctor ------------------------------------------------------------------------------------

def test_list_models_is_a_get_with_no_body(fake):
    assert list_models(fake.url, "") == ["model-a", "model-b"]
    (req,) = fake.requests
    assert req["method"] == "GET" and req["path"] == "/v1/models" and req["json"] is None


def test_doctor_reports_the_configured_server_without_sending_text(fake, monkeypatch):
    monkeypatch.setenv("SAYSO_REFINE_API_KEY", KEY)
    cfg = load_config(None, {"refine.backend": "openai", "refine.base_url": fake.url,
                             "refine.model": "model-a"})
    c = by_name(run_checks(cfg, probes() | {"openai_models": _real_probe()}))
    assert c["refiner_server"].ok and f"2 models at {fake.url}" in c["refiner_server"].detail
    assert c["refiner_model"].ok and c["refiner_model"].detail == "model-a"
    assert [(r["method"], r["path"], r["json"]) for r in fake.requests] == [("GET", "/v1/models", None)]
    assert fake.requests[0]["headers"]["Authorization"] == f"Bearer {KEY}"
    assert all(KEY not in f"{x.detail} {x.fix}" for x in c.values())


def _real_probe():
    from sayso.doctor import DEFAULT_PROBES
    return DEFAULT_PROBES["openai_models"]


def test_doctor_flags_a_model_the_server_does_not_list(fake):
    cfg = load_config(None, {"refine.backend": "openai", "refine.base_url": fake.url,
                             "refine.model": "missing-model"})
    c = by_name(run_checks(cfg, probes() | {"openai_models": _real_probe()}))
    assert c["refiner_server"].ok and not c["refiner_model"].ok
    assert "refine.model" in c["refiner_model"].fix


def test_doctor_flags_a_server_that_is_down_and_a_401(fake):
    cfg = load_config(None, {"refine.backend": "openai", "refine.base_url": fake.url,
                             "refine.model": "model-a"})
    fake.status = 401
    fake.body = KEY.encode()
    c = by_name(run_checks(cfg, probes() | {"openai_models": _real_probe()}))
    assert not c["refiner_server"].ok and "http_401" in c["refiner_server"].detail
    assert KEY not in c["refiner_server"].detail
    fake.close()
    c = by_name(run_checks(cfg, probes() | {"openai_models": _real_probe()}))
    assert not c["refiner_server"].ok and "unreachable" in c["refiner_server"].detail
    assert not c["refiner_model"].ok


def test_privacy_line_names_a_remote_refiner_host_and_not_a_local_one(fake):
    local = load_config(None, {"refine.backend": "openai", "refine.base_url": fake.url,
                               "refine.model": "m"})
    assert remote_hosts(local) == []
    remote = load_config(None, {"refine.backend": "openai", "refine.model": "m",
                                "refine.base_url": "https://llm.example.com/v1"})
    assert remote_hosts(remote) == ["llm.example.com"]
    assert "llm.example.com" in privacy_detail(remote)


@pytest.mark.parametrize("model,cloud", [
    ("gpt-oss:120b-cloud", True), ("made-up/kimi:Cloud", True),
    ("gpt-oss:120b", False), ("cloud", False), ("my-cloud", False), ("cloud:7b", False),
    ("x:cloudy", False)])
def test_a_cloud_model_behind_a_server_on_this_mac_is_not_called_local(model, cloud):
    """#82: Ollama on this Mac passes the text on to its cloud for these, by their name."""
    from sayso.app.home.model import privacy_line
    from sayso.app.report import privacy_text

    settings = {"refine.backend": "openai", "refine.base_url": "http://127.0.0.1:11434/v1",
                "refine.model": model}
    cfg = load_config(None, settings)
    said = [privacy_detail(cfg), privacy_text(cfg), privacy_line(cfg), privacy_line(Config(), cfg)]
    for text in said:   # doctor, Check Setup, and the Sayso window, also before a restart
        assert (f"the cloud that runs {model}" in text) == cloud
        assert ("only to" in text) != cloud
        assert not any(claim in text for claim in ("local only", "Everything stays", "Runs on"))
    off = load_config(None, {**settings, "refine.strength": "off"})   # asks no clean-up server
    assert "none: local only" in privacy_detail(off)
    # Another computer is named by its address, whatever it does with the text.
    there = load_config(None, {**settings, "refine.base_url": "https://llm.example.com/v1"})
    assert remote_hosts(there) == ["llm.example.com"]
    both = load_config(None, {**settings, "stt.backend": "remote",
                              "stt.remote_url": "https://speech.example.com"})
    assert remote_hosts(both) == ["speech.example.com"] + [f"the cloud that runs {model}"] * cloud
    for line in (privacy_line(cfg), privacy_line(both), privacy_line(there, cfg)):
        # The cloud is not a server that somebody chose.
        assert ("you chose" in line) != cloud
        assert line.endswith("the server you chose on this Mac." if line == privacy_line(cfg)
                             and not cloud else "Everything else stays on this Mac.")


# --- review round 1 ----------------------------------------------------------------------------

def test_an_empty_key_variable_name_means_no_key_even_if_the_default_is_set(fake, monkeypatch):
    monkeypatch.setenv("SAYSO_REFINE_API_KEY", KEY)
    assert read_key("") == ""
    cfg = load_config(None, {"refine.backend": "openai", "refine.base_url": fake.url,
                             "refine.model": "model-a", "refine.api_key_env": ""})
    make_refiner(cfg).refine(RAW, "clean")
    assert "Authorization" not in fake.requests[0]["headers"]


def test_the_key_is_absent_from_every_failure_reason_and_from_doctor_output(fake):
    seen = []
    for status, body in ((401, KEY.encode()), (200, KEY.encode()), (200, b'{"choices": []}')):
        fake.status, fake.body = status, body
        seen.append(make(fake, api_key=KEY).refine(RAW, "clean"))
    fake.delay = 1.0
    seen.append(make(fake, api_key=KEY, timeout_s=0.2).refine(RAW, "clean"))
    assert all(r.used_fallback and KEY not in repr(r) for r in seen)


# --- proxies and the hard deadline, with real loopback sockets -----------------------------------

class RawServer:
    """A raw TCP server: reads the request head and body, then runs `script(conn)`."""

    def __init__(self, script):
        self.hits = 0
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}/v1"
        self.script = script
        self.stop = False
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self.stop:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            self.hits += 1
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        try:
            data = b""
            while b"\r\n\r\n" not in data:
                more = conn.recv(4096)
                if not more:
                    return
                data += more
            head, _, rest = data.partition(b"\r\n\r\n")
            n = 0
            for line in head.split(b"\r\n"):
                if line.lower().startswith(b"content-length:"):
                    n = int(line.split(b":")[1])
            while len(rest) < n:
                more = conn.recv(4096)
                if not more:
                    return
                rest += more
            self.script(conn)
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def close(self):
        self.stop = True
        self.sock.close()


def _drip(conn, data, gap):
    for i in range(len(data)):
        conn.sendall(data[i:i + 1])
        time.sleep(gap)


GOOD = json.dumps({"choices": [{"message": {"content": CLEAN}, "finish_reason": "stop"}]}).encode()


def _drip_body_content_length(conn):
    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                 + f"Content-Length: {len(GOOD)}\r\n\r\n".encode())
    _drip(conn, GOOD, 0.3)


def _drip_body_chunked(conn):
    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                 b"Transfer-Encoding: chunked\r\n\r\n")
    for i in range(len(GOOD)):
        conn.sendall(b"1\r\n" + GOOD[i:i + 1] + b"\r\n")
        time.sleep(0.3)


def _drip_headers(conn):
    _drip(conn, b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nX-Pad: "
          + b"a" * 200 + b"\r\n\r\n", 0.1)


def _silent(conn):
    time.sleep(5)


@pytest.mark.parametrize("script", [_drip_body_content_length, _drip_body_chunked,
                                    _drip_headers, _silent])
def test_a_dripping_server_cannot_hold_the_paste_past_the_timeout(script):
    srv = RawServer(script)
    try:
        t0 = time.monotonic()
        r = OpenAIRefiner("m", srv.url, 1.0, api_key=KEY).refine(RAW, "clean")
        elapsed = time.monotonic() - t0
        assert r.used_fallback and r.reason == "timeout" and r.text == RAW
        assert elapsed < 1.0 + 0.5
        assert KEY not in repr(r)
    finally:
        srv.close()


def test_the_deadline_covers_warmup_and_list_models_too():
    srv = RawServer(_drip_body_chunked)
    try:
        t0 = time.monotonic()
        refiner = OpenAIRefiner("m", srv.url, 1.0)
        refiner.warmup()
        assert refiner.last_warmup_error == "timeout"
        from sayso.refine.openai_refiner import _Failure
        with pytest.raises(_Failure) as e:
            list_models(srv.url, "", timeout_s=0.5)
        assert e.value.reason == "timeout"
        assert time.monotonic() - t0 < 2.5
    finally:
        srv.close()


def test_a_fast_server_still_answers_through_the_worker_thread():
    srv = RawServer(lambda c: c.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: "
                                        + str(len(GOOD)).encode() + b"\r\n\r\n" + GOOD))
    try:
        r = OpenAIRefiner("m", srv.url, 2.0).refine(RAW, "clean")
        assert (r.text, r.used_fallback) == (CLEAN, False)
    finally:
        srv.close()


def test_proxy_settings_are_ignored_for_every_request(fake, monkeypatch):
    proxy = RawServer(lambda c: c.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n"))
    try:
        for var in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy",
                    "ALL_PROXY"):
            monkeypatch.setenv(var, f"http://127.0.0.1:{proxy.port}")
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.delenv("NO_PROXY", raising=False)
        r = make(fake, api_key=KEY).refine(RAW, "clean")                      # chat
        assert (r.text, r.used_fallback) == (CLEAN, False)
        make(fake, api_key=KEY).warmup()                                      # warm-up (chat)
        assert list_models(fake.url, KEY) == ["model-a", "model-b"]           # doctor GET
        assert [q["path"] for q in fake.requests] == ["/v1/chat/completions"] * 2 + ["/v1/models"]
        assert proxy.hits == 0
    finally:
        proxy.close()


def test_privacy_line_uses_the_validator_loopback_test():
    def hosts(url):
        return remote_hosts(load_config(None, {"refine.backend": "openai", "refine.model": "m",
                                               "refine.base_url": url}))
    assert hosts("https://localhost./v1") == []
    assert hosts("https://0.0.0.0:1234/v1") == ["0.0.0.0"]
    assert hosts("https://evil.localhost/v1") == ["evil.localhost"]


# --- clean-up that gives way to a dictation (Transcribe Again, sayso/again.py) -------------------

def test_told_to_stop_the_request_ends_at_once(fake):
    fake.delay = 3.0   # a server at work on a long text
    began = time.monotonic()
    r = make(fake).refine(RAW, "clean", stop=lambda: bool(fake.requests))
    assert time.monotonic() - began < 2.0
    assert (r.text, r.used_fallback, r.reason) == (RAW, True, "stopped")


def test_told_to_stop_it_hangs_up_so_that_the_server_can_stop_too():
    at_work, alone = threading.Event(), threading.Event()

    def work(conn):
        at_work.set()
        conn.settimeout(20)
        if conn.recv(1) == b"":   # nobody listens any more
            alone.set()

    srv = RawServer(work)
    try:
        r = OpenAIRefiner("m", srv.url, 20.0).refine(RAW, "clean", stop=at_work.is_set)
        assert r.reason == "stopped" and alone.wait(5)
    finally:
        srv.close()


@pytest.mark.parametrize("ended_by", ["a dictation", "the time limit"])
@pytest.mark.parametrize("head", [
    b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n", b"HTTP/1.0 200 OK\r\n\r\n",
    b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 500\r\n\r\n"])
def test_it_hangs_up_in_the_middle_of_an_answer_after_which_the_server_closes(head, ended_by):
    """http.client lets go of such a connection as soon as it has read the head."""
    begun, alone, looks = threading.Event(), threading.Event(), []

    def work(conn):
        conn.sendall(head)
        begun.set()
        conn.settimeout(0.1)
        with contextlib.suppress(ConnectionError):   # a byte on its way can reset the line
            for _ in range(200):   # a byte at a time, until nobody listens any more
                conn.sendall(b" ")
                with contextlib.suppress(TimeoutError):
                    if conn.recv(1) == b"":
                        break
        alone.set()

    def stop():
        if begun.is_set():
            looks.append(1)
        return len(looks) > 5   # a quarter of a second later: the head is read

    srv, dictation = RawServer(work), ended_by == "a dictation"
    try:
        r = OpenAIRefiner("m", srv.url, 20.0 if dictation else 0.5).refine(
            RAW, "clean", stop=stop if dictation else None)
        assert r.reason == ("stopped" if dictation else "timeout") and alone.wait(5)
    finally:
        srv.close()


@pytest.mark.parametrize("ended_by", ["a dictation", "the time limit"])
def test_once_it_has_hung_up_it_sends_nothing_more(monkeypatch, ended_by):
    """It can hang up between two blocks of its request. http.client would connect once more for the
    next one, by itself, and nobody would end that connection."""
    begun, hung_up, last, workers = threading.Event(), threading.Event(), threading.Event(), []
    send = HTTPConnection.send

    def send_a_block(conn, block):
        if begun.is_set():
            assert hung_up.wait(20)
        workers.append(threading.current_thread())
        send(conn, block)
        begun.set()

    monkeypatch.setattr(HTTPConnection, "send", send_a_block)
    srv, dictation = RawServer(lambda conn: last.set()), ended_by == "a dictation"
    try:
        r = OpenAIRefiner("m", srv.url, 10.0 if dictation else 1.0).refine(
            RAW, "clean", stop=begun.is_set if dictation else None)
        hung_up.set()
        assert r.reason == ("stopped" if dictation else "timeout")
        for worker in workers:
            worker.join(20)
        with socket.create_connection(("127.0.0.1", srv.port)) as ours:   # behind all others
            ours.sendall(b"GET / HTTP/1.1\r\n\r\n")
            assert last.wait(20) and srv.hits <= 2   # one before it, on a very busy Mac none
    finally:
        srv.close()


def test_with_a_question_whether_to_stop_the_answer_and_the_deadline_are_the_same(fake):
    r = make(fake).refine(RAW, "clean", stop=lambda: False)
    assert (r.text, r.used_fallback, r.reason) == (CLEAN, False, "")
    srv = RawServer(_drip_body_chunked)
    try:
        began = time.monotonic()
        r = OpenAIRefiner("m", srv.url, 0.5).refine(RAW, "clean", stop=lambda: False)
        assert time.monotonic() - began < 2.0
    finally:
        srv.close()
    assert (r.text, r.used_fallback, r.reason) == (RAW, True, "timeout")
