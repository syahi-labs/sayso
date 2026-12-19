"""The OpenAI-compatible refiner, against a fake server on 127.0.0.1. No real LLM is contacted."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from sayso.config import Config, load_config
from sayso.doctor import privacy_detail, remote_hosts, run_checks
from sayso.factories import make_refiner
from sayso.pipeline import finalize
from sayso.refine import guards
from sayso.refine.base import system_prompt
from sayso.refine.endpoint import is_loopback_host, validate_base_url
from sayso.refine.ollama_refiner import OllamaRefiner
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
def test_the_mode_picks_the_same_system_prompt_as_ollama(fake, mode):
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
                             "refine.mode": "formal", "refine.skip_short_words": 0})
    out = finalize("okay so uh we ship on Monday", cfg.refine, make(fake))
    assert fake.requests[0]["json"]["messages"][0]["content"] == system_prompt("formal")
    assert out.refine_backend == "openai" and not out.used_fallback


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


def test_ollama_and_openai_use_one_guard_implementation():
    import sayso.refine.ollama_refiner as ol
    import sayso.refine.openai_refiner as oa
    assert ol.length_ok is guards.length_ok
    assert ol.word_drift_detected is guards.word_drift_detected
    assert ol.script_flipped is guards.script_flipped
    assert ol.guard_reply is guards.guard_reply and oa.guard_reply is guards.guard_reply
    assert OllamaRefiner.name == "ollama" and OpenAIRefiner.name == "openai"


# --- the address -----------------------------------------------------------------------------

@pytest.mark.parametrize("url", ["http://localhost:1234/v1", "http://127.0.0.1:8080/v1",
                                 "http://127.5.5.5/v1", "http://[::1]:1234/v1",
                                 "http://lm.localhost:1234/v1", "https://llm.example.com/v1",
                                 "https://192.0.2.1:8443/v1", "https://llm.example.com/v1/"])
def test_allowed_addresses(url):
    assert validate_base_url(url) == url.rstrip("/")
    OpenAIRefiner("m", url, 1.0)  # construction does not touch the network


@pytest.mark.parametrize("url", ["", "   ", "localhost:1234/v1", "ftp://localhost/v1",
                                 "http://", "http://llm.example.com/v1", "http://192.0.2.1/v1",
                                 "http://0.0.0.0:1234/v1", "http://localhost.example.com/v1",
                                 f"http://user:pw{AT}localhost:1234/v1", f"https://u{AT}host.example/v1",
                                 "https://host.example/v1?key=abc", "https://host.example/v1#x",
                                 "http://localhost:notaport/v1"])
def test_refused_addresses(url):
    with pytest.raises(ValueError):
        validate_base_url(url)
    with pytest.raises(ValueError):
        OpenAIRefiner("m", url, 1.0)


def test_refusal_messages_name_the_problem_and_carry_no_credentials():
    with pytest.raises(ValueError) as e:
        validate_base_url("http://llm.example.com/v1")
    assert "https" in str(e.value) and "unencrypted" in str(e.value)
    with pytest.raises(ValueError) as e:
        validate_base_url(f"https://user:hunter2{AT}llm.example.com/v1")
    assert "hunter2" not in str(e.value)


def test_loopback_helper():
    assert is_loopback_host("LOCALHOST") and is_loopback_host("::1") and is_loopback_host("127.0.0.2")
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
    assert "ollama" not in c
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
    cfg = load_config(None, {"refine.backend": "openai", "refine.base_url": fake.url})
    fake.status = 401
    fake.body = KEY.encode()
    c = by_name(run_checks(cfg, probes() | {"openai_models": _real_probe()}))
    assert not c["refiner_server"].ok and "http_401" in c["refiner_server"].detail
    assert KEY not in c["refiner_server"].detail
    fake.close()
    c = by_name(run_checks(cfg, probes() | {"openai_models": _real_probe()}))
    assert not c["refiner_server"].ok and "unreachable" in c["refiner_server"].detail
    assert not c["refiner_model"].ok


def test_ollama_checks_are_unchanged_for_the_other_backends():
    c = by_name(run_checks(Config(), probes()))
    assert "ollama" in c and "refiner_server" not in c


def test_privacy_line_names_a_remote_refiner_host_and_not_a_local_one(fake):
    local = load_config(None, {"refine.backend": "openai", "refine.base_url": fake.url})
    assert remote_hosts(local) == []
    remote = load_config(None, {"refine.backend": "openai",
                                "refine.base_url": "https://llm.example.com/v1"})
    assert remote_hosts(remote) == ["llm.example.com"]
    assert "llm.example.com" in privacy_detail(remote)
