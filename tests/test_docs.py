"""The public docs say what the code does, and stay inside house style."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["README.md", "PRIVACY.md", "CONTRIBUTING.md", "THIRD_PARTY_NOTICES.md", "NOTICE", "LICENSE"]
EM_DASH = chr(0x2014)


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_no_doc_has_an_em_dash():
    for name in DOCS:
        assert EM_DASH not in read(name), name


def test_the_licence_is_apache_2_with_the_right_owner():
    text = read("LICENSE")
    assert "Apache License" in text and "Version 2.0, January 2004" in text
    assert "Copyright 2026 Syahi Technologies LLP" in text
    assert "Syahi Technologies LLP" in read("NOTICE")


def test_pyproject_says_apache_2_and_names_the_command():
    text = read("pyproject.toml")
    assert 'license = "Apache-2.0"' in text
    assert 'name = "syahi-sayso"' in text
    assert 'sayso = "sayso.cli:main"' in text


def test_privacy_md_names_the_real_settings_commands_and_paths():
    text = read("PRIVACY.md")
    for needle in ("history.jsonl", "recordings", "0600", "recordings_days", "history_days",
                   "keep_audio_days", "sayso wipe", "sayso init", "sayso doctor",
                   "stt.remote_url", "refine.host", "Hugging Face", ".config/sayso",
                   ".local/share/sayso", "no analytics"):
        assert needle in text, needle


def test_privacy_md_does_not_promise_what_the_code_does_not_do():
    text = read("PRIVACY.md").lower()
    for claim in ("end-to-end encrypt", "anonymous", "gdpr", "dpdp", "100% private", "military"):
        assert claim not in text, claim


def test_readme_covers_the_basics():
    text = read("README.md")
    for needle in ("PRIVACY.md", "sayso doctor", "sayso run", "sayso wipe", "Fn", "Esc",
                   "Devanagari", "Hinglish", "uv sync", "Apache"):
        assert needle in text, needle


def test_docs_cover_per_app_styles():
    readme, privacy = read("README.md"), read("PRIVACY.md")
    for needle in ("[refine.apps]", "com.apple.mail", "sayso styles", "--wait", "sayso once"):
        assert needle in readme, needle
    assert "bundle id" in privacy and "not written to `history.jsonl`" in privacy


def test_the_readme_names_no_built_in_server():
    text = read("README.md").lower()
    assert "no server address built in" in text or "no built-in server" in text


def test_contributing_says_no_outside_pull_requests_during_the_beta():
    text = read("CONTRIBUTING.md")
    assert "not taking outside pull requests" in text
    assert "Issues are welcome" in text


def test_no_doc_uses_a_home_folder_path():
    for name in DOCS[:4]:
        assert not re.search("/" + "Users" + "/", read(name)), name


def test_docs_cover_the_openai_compatible_refiner():
    readme, privacy = read("README.md"), read("PRIVACY.md")
    for needle in ('refine.backend = "openai"', "LM Studio", "refine.base_url",
                   "SAYSO_REFINE_API_KEY", "sends the text you dictate"):
        assert needle in readme, needle
    for needle in ("refine.base_url", "https", "SAYSO_REFINE_API_KEY", "never written to `history.jsonl`",
                   "GET /models", "no dictation text"):
        assert needle in privacy, needle
