"""stt.whisper_weights: fine-tuned CTranslate2 weights, with the stock model as the fail-safe."""
from sayso.config import Config, load_config
from sayso.doctor import run_checks
from sayso.factories import make_local_transcriber
from sayso.stt import whisper_local
from sayso.stt.whisper_local import (make_weights_model_factory, weights_dir,
                                             weights_label)

from test_doctor import by_name, probes


def ft_dir(tmp_path, name="ft-test"):
    d = tmp_path / name
    d.mkdir()
    (d / "model.bin").write_bytes(b"x")
    return d


def cfg_with(tmp_path, weights):
    return load_config(None, {"stt.whisper_weights": str(weights),
                              "stt.vocabulary_path": str(tmp_path / "v.txt")})


def test_config_default_is_empty_and_the_key_parses(tmp_path):
    assert Config().stt.whisper_weights == ""
    toml = tmp_path / "c.toml"
    toml.write_text('[stt]\nwhisper_weights = "~/models/ft-test"\n', encoding="utf-8")
    cfg = load_config(toml)
    assert cfg.stt.whisper_weights == "~/models/ft-test"
    assert cfg.stt.whisper_model == Config().stt.whisper_model


def test_tilde_is_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    ft_dir(tmp_path)
    assert weights_dir("~/ft-test") == tmp_path / "ft-test"
    assert weights_label("~/ft-test") == "ft-test"


def test_label_and_dir_for_stock_valid_and_invalid(tmp_path):
    assert weights_dir("") is None and weights_label("") == "stock"
    good = ft_dir(tmp_path)
    assert weights_dir(str(good)) == good and weights_label(str(good) + "/") == "ft-test"
    assert weights_label(str(tmp_path / "missing")) == "stock"
    empty = tmp_path / "empty"
    empty.mkdir()
    assert weights_dir(str(empty)) is None and weights_label(str(empty)) == "stock"


def test_factory_loads_the_directory_not_the_hub_name(tmp_path):
    good = ft_dir(tmp_path)
    calls = []
    f = make_weights_model_factory(str(good), loader=lambda *a, **k: calls.append((a, k)) or "M")
    assert f("large-v3", "float16", "cuda") == "M"
    assert calls == [((str(good),), {"device": "cuda", "compute_type": "float16"})]


def test_factory_falls_back_with_one_log_line_when_missing_or_invalid(tmp_path, monkeypatch, capsys):
    loaded = []
    monkeypatch.setattr(whisper_local, "_default_model_factory",
                        lambda *a: loaded.append(a) or "STOCK")
    empty = tmp_path / "empty"
    empty.mkdir()
    for bad in (tmp_path / "missing", empty):
        f = make_weights_model_factory(str(bad), loader=lambda *a, **k: 1 / 0)
        assert f("large-v3", "float16", "cuda") == "STOCK"
    assert loaded == [("large-v3", "float16", "cuda")] * 2
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 2 and all("falling back to the stock large-v3" in line for line in err)
    assert str(tmp_path / "missing") in err[0]


def test_local_transcriber_factory_only_changes_when_weights_are_set(tmp_path):
    assert make_local_transcriber(cfg_with(tmp_path, ""), prompt="p")._factory is \
        whisper_local._default_model_factory
    good = ft_dir(tmp_path)
    t = make_local_transcriber(cfg_with(tmp_path, good), prompt="p")
    assert t._factory is not whisper_local._default_model_factory
    assert t.model_size == "medium"  # the NAME is untouched; only the weights move


def test_doctor_checks_the_weights_directory(tmp_path):
    seen = []
    p = probes(whisper_cached=lambda size: seen.append(size) or False)
    c = by_name(run_checks(cfg_with(tmp_path, ft_dir(tmp_path)), p))["whisper_cache"]
    assert c.ok and "ft-test" in c.detail and not seen
    c = by_name(run_checks(cfg_with(tmp_path, tmp_path / "missing"), p))["whisper_cache"]
    assert not c.ok and "model.bin" in c.detail and "stock" in c.fix
    c = by_name(run_checks(Config(), probes(whisper_cached=lambda size: True)))["whisper_cache"]
    assert c.ok and c.detail == "Systran/faster-whisper-medium"   # the repository it loads
