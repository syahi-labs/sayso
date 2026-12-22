"""The small storage pieces the Sayso window adds: deleting one history line, writing a number or
a quoted string to config.toml, and naming a vocabulary line."""
import json
import tomllib

from sayso.app import settings
from sayso.history import History, line_id
from sayso.vocabulary import line_canonical


def lines(path):
    return [line for line in path.read_bytes().split(b"\n") if line.strip()]


def test_remove_deletes_one_line_and_keeps_the_others_byte_for_byte(tmp_path):
    path = tmp_path / "history.jsonl"
    recs = [{"ts": f"2026-12-2{i}T10:00:00", "status": "ok", "refined": f"Line {i}."} for i in range(3)]
    path.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in recs))
    before = lines(path)
    assert History(path).remove(line_id(before[1]))
    assert lines(path) == [before[0], before[2]]
    assert path.stat().st_mode & 0o777 == 0o600
    assert not History(path).remove(line_id(before[1]))   # gone: nothing else is touched
    assert lines(path) == [before[0], before[2]]


def test_remove_deletes_its_recording_but_never_a_path_outside_recordings(tmp_path):
    path = tmp_path / "history.jsonl"
    rec_dir = tmp_path / "recordings"
    rec_dir.mkdir()
    mine = rec_dir / "20261221T100000-0a1b2c.wav"
    mine.write_bytes(b"RIFF")
    outside = tmp_path / "keep.wav"
    outside.write_bytes(b"RIFF")
    good = {"status": "ok", "refined": "A.", "audio_path": f"recordings/{mine.name}"}
    bad = {"status": "ok", "refined": "B.", "audio_path": "../keep.wav"}
    path.write_text(json.dumps(good) + "\n" + json.dumps(bad) + "\n", encoding="utf-8")
    first, second = lines(path)
    history = History(path)
    assert history.audio_dir == rec_dir   # the recordings folder sits beside the history file
    assert history.remove(line_id(first)) and not mine.exists()
    assert history.remove(line_id(second)) and outside.exists()


def test_remove_on_a_missing_file_is_false(tmp_path):
    assert History(tmp_path / "none.jsonl").remove("0" * 64) is False


def test_set_config_value_writes_numbers_bare_and_escapes_strings(tmp_path):
    path = tmp_path / "config.toml"
    settings.set_config_value(path, "history", "history_days", 30)
    settings.set_config_value(path, "stt", "remote_url", 'https://a.example.com/"x"\\y')
    settings.set_config_value(path, "audio", "sound_effects", False)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    assert data["history"]["history_days"] == 30
    assert data["stt"]["remote_url"] == 'https://a.example.com/"x"\\y'
    assert data["audio"]["sound_effects"] is False
    settings.set_config_value(path, "history", "history_days", 7)   # replaced, not repeated
    assert tomllib.loads(path.read_text(encoding="utf-8"))["history"]["history_days"] == 7
    assert path.read_text(encoding="utf-8").count("history_days") == 1


def test_a_control_character_cannot_break_the_file(tmp_path):
    path = tmp_path / "config.toml"
    settings.set_config_value(path, "stt", "remote_url", "a\nb\tc\x7f")
    assert tomllib.loads(path.read_text(encoding="utf-8"))["stt"]["remote_url"] == "a\nb\tc\x7f"
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_line_canonical_names_the_word_a_line_adds():
    assert line_canonical("Koramangala") == "Koramangala"
    assert line_canonical("@Meera = Mira, meera !fuzzy") == "Meera"
    assert line_canonical("# a comment") is None and line_canonical("   ") is None
