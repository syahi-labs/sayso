"""scripts/speed_whispercpp.py: the report it writes. No clip is synthesised and no model runs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import speed_whispercpp as sp


def result(gpu, log=()):
    return {"model": "large-v3-turbo-q5_0", "size_mb": 574, "fetch_s": 12.0, "load_s": 2.5,
            "warm_s": 9.0, "gpu": gpu, "log": list(log),
            "rows": [{"clip": "en 5s", "dur": 5.0, "secs": 0.8, "rtf": 0.16, "words": 12},
                     {"clip": "hi 15s", "dur": 15.0, "secs": 1.9, "rtf": 0.127, "words": 30}]}


def test_the_report_says_whether_metal_initialised():
    assert "**initialised**" in sp.render([result(True)], 5)
    assert "**NOT initialised (CPU)**" in sp.render([result(False, ["whisper_backend_init_gpu: no GPU found"])], 5)
    assert "**unknown**" in sp.render([result(None)], 5)


def test_the_table_has_a_row_per_clip_and_the_device_lines(monkeypatch):
    monkeypatch.setattr(sp, "system_info", lambda: "MTL : EMBED_LIBRARY = 1")
    text = sp.render([result(False, ["whisper_backend_init_gpu: no GPU found"])], 5)
    assert "| large-v3-turbo-q5_0 | no | en 5s | 0.80 | 0.16 | 12 |" in text
    assert "|  |  | hi 15s | 1.90 | 0.13 | 30 |" in text
    assert "    whisper_backend_init_gpu: no GPU found" in text
    assert "MTL : EMBED_LIBRARY = 1" in text and chr(0x2014) not in text


def test_the_clips_come_from_the_faster_whisper_job_itself():
    import mac_speed
    assert sp.make_clips is mac_speed.make_clips and sp.CLIP_SECONDS == (5, 15, 30)
