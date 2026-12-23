"""The public docs say what the code does, and stay inside house style."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["README.md", "PRIVACY.md", "CONTRIBUTING.md", "THIRD_PARTY_NOTICES.md", "AGENTS.md",
        "docs/maintainers.md", "NOTICE", "LICENSE"]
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
                   "stt.remote_url", "refine.base_url", "Hugging Face", ".config/sayso",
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


def test_the_docs_say_what_open_download_page_does_and_link_to_the_same_page():
    from sayso.app.menu_model import DOWNLOAD_PAGE

    readme, privacy = read("README.md"), read("PRIVACY.md")
    for name, text in (("README.md", readme), ("PRIVACY.md", privacy)):
        assert "Open Download Page" in text and "no update check" in text, name
    for name in ("README.md", "docs/install.md"):
        assert f"]({DOWNLOAD_PAGE})" in read(name), name
    assert f"`{DOWNLOAD_PAGE}`" in privacy


def test_the_docs_say_that_the_bar_names_the_app_and_that_the_name_is_not_kept():
    readme, privacy = read("README.md"), read("PRIVACY.md")
    assert "Pasted in Mail" in readme
    _, _, section = privacy.partition("\n### Recording bar\n")
    section = section.partition("\n### ")[0]
    assert "Pasted in Mail" in section and "not in `history.jsonl`" in section
    assert "only when Sayso is sure" in section and "inject.detect_text_field = false" in section
    assert "With the recording bar off" in section
    assert "not in the counts and not in any log, and it is not sent anywhere" in section


def test_the_readme_calls_a_vocabulary_word_a_hint_and_not_a_promise():
    readme = read("README.md")
    section = readme.partition("\n## Custom vocabulary\n")[2].partition("\n## ")[0]
    line, = (line for line in readme.splitlines() if "vocabulary file" in line and line.startswith("- "))
    for text in (section, line):
        assert "hint" in text and "always" not in text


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
    for name in DOCS[:6]:
        assert not re.search("/" + "Users" + "/", read(name)), name


def test_docs_cover_the_openai_compatible_refiner():
    readme, privacy = read("README.md"), read("PRIVACY.md")
    for needle in ('refine.backend = "openai"', "LM Studio", "refine.base_url",
                   "SAYSO_REFINE_API_KEY", "sends the text you dictate"):
        assert needle in readme, needle
    for needle in ("refine.base_url", "https", "SAYSO_REFINE_API_KEY", "never written to `history.jsonl`",
                   "GET /models", "no dictation text"):
        assert needle in privacy, needle


def test_agents_md_links_only_to_files_that_exist():
    text = read("AGENTS.md")
    links = re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", text)
    local = [link for link in links if not link.startswith("http")]
    assert {"README.md", "CONTRIBUTING.md", "PRIVACY.md", "docs/maintainers.md"} <= set(local)
    for link in local:
        assert (ROOT / link).exists(), link


def test_maintainer_docs_link_only_to_files_that_exist():
    text = read("docs/maintainers.md")
    for link in re.findall(r"\]\((\.\./[^)#]+)(?:#[^)]*)?\)", text):
        assert (ROOT / "docs" / link).resolve().exists(), link


def test_the_merge_is_a_local_squash_as_syahi_labs():
    for name in ("CONTRIBUTING.md", "docs/maintainers.md"):
        text = read(name)
        assert "Syahi Labs <noreply@syahi.sh>" in text, name
        assert "check_private.py --log" in text, name
    contributing = read("CONTRIBUTING.md")
    assert "git merge --squash" in contributing
    # gh pr merge appears only in the sentence that forbids it.
    for line in contributing.splitlines():
        if "gh pr merge" in line:
            assert line.startswith("Squash merge only, done locally. Never use"), line


def test_the_process_needs_no_particular_tool_or_assistant():
    for name in ("AGENTS.md", "CONTRIBUTING.md", "docs/maintainers.md"):
        text = read(name).lower()
        for needle in ("/pr-loop", "slash command", "subagent", "plugin"):
            assert needle not in text, (name, needle)
        # Whole words, any case: "claude", and "skill" or "skills".
        for word in (r"claude", r"skills?"):
            assert not re.search(rf"\b{word}\b", text, re.IGNORECASE), (name, word)
