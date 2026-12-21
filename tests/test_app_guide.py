"""The first-run guide: step logic, polling and actions, with fake permissions and a fake model."""
from app_fakes import FakePermissions, FakeSource, run_now
from sayso.app import download as dl, guide as g
from sayso.app.permissions import (MIC_DENIED, MIC_GRANTED, MIC_RESTRICTED, MIC_UNDETERMINED,
                                   PANE_ACCESSIBILITY, PANE_INPUT_MONITORING, PANE_MICROPHONE)


def make(perms=None, source="absent", running=False):
    perms = perms or FakePermissions()
    if source is None:
        download = None
    else:
        download = dl.ModelDownload(FakeSource(present=(source == "present")), run_async=run_now,
                                    free_bytes=lambda _p: 10 ** 12)
    return g.Guide(perms, download, hotkey_words="Fn", engine_running=lambda: running), perms, download


def statuses(guide):
    return {r.step: r.status for r in guide.rows()}


def test_a_fresh_mac_starts_at_the_microphone_and_nothing_is_done():
    guide, _, _ = make()
    assert guide.current_step() == g.MICROPHONE
    assert statuses(guide) == {g.MICROPHONE: "todo", g.ACCESSIBILITY: "todo",
                               g.INPUT_MONITORING: "todo", g.MODEL: "todo", g.TRY_IT: "todo"}
    assert not guide.setup_complete()


def test_opening_the_guide_prompts_for_nothing():
    guide, perms, _ = make()
    guide.refresh()
    guide.rows()
    assert perms.calls == []


def test_the_microphone_button_asks_once_while_undetermined():
    guide, perms, _ = make(FakePermissions(mic=MIC_UNDETERMINED))
    guide.act(g.MICROPHONE)
    assert perms.calls == ["request_mic"]


def test_a_denied_microphone_opens_the_right_pane_instead_of_asking_again():
    guide, perms, _ = make(FakePermissions(mic=MIC_DENIED))
    row = guide.rows()[0]
    assert row.button == "Open System Settings"
    guide.act(g.MICROPHONE)
    assert perms.calls == [f"open:{PANE_MICROPHONE}"]


def test_a_restricted_microphone_says_to_ask_whoever_manages_the_mac():
    guide, _, _ = make(FakePermissions(mic=MIC_RESTRICTED))
    assert "manages this Mac" in guide.rows()[0].message


def test_accessibility_prompts_first_then_opens_the_pane():
    guide, perms, _ = make()
    assert guide.rows()[1].button == "Allow Accessibility"
    guide.act(g.ACCESSIBILITY)
    assert perms.calls == ["prompt_ax"]
    assert guide.rows()[1].button == "Open System Settings"
    guide.act(g.ACCESSIBILITY)
    assert perms.calls == ["prompt_ax", f"open:{PANE_ACCESSIBILITY}"]


def test_input_monitoring_requests_first_then_opens_the_pane():
    guide, perms, _ = make()
    guide.act(g.INPUT_MONITORING)
    guide.act(g.INPUT_MONITORING)
    assert perms.calls == ["request_im", f"open:{PANE_INPUT_MONITORING}"]


def test_polling_notices_a_grant_made_in_system_settings():
    guide, perms, _ = make()
    assert statuses(guide)[g.ACCESSIBILITY] == "todo"
    perms.ax = True
    guide.refresh()
    assert statuses(guide)[g.ACCESSIBILITY] == "done"
    assert guide.rows()[1].button == "" and guide.rows()[1].message == "Allowed."


def test_a_granted_step_does_nothing_when_pressed():
    guide, perms, _ = make(FakePermissions(mic=MIC_GRANTED, ax=True, im=True))
    for step in (g.MICROPHONE, g.ACCESSIBILITY, g.INPUT_MONITORING):
        guide.act(step)
    assert perms.calls == []


def test_the_current_step_moves_forward_as_steps_finish():
    guide, perms, _ = make()
    perms.mic = MIC_GRANTED
    guide.refresh()
    assert guide.current_step() == g.ACCESSIBILITY
    perms.ax = perms.im = True
    guide.refresh()
    assert guide.current_step() == g.MODEL


def test_an_absent_model_waits_for_the_button_and_a_present_one_is_done():
    guide, _, download = make(source="absent")
    row = guide.rows()[3]
    assert row.button == "Download" and "Hugging Face" in row.message and "offline" in row.message
    assert download.source.fetches == 0
    guide2, _, _ = make(source="present")
    assert statuses(guide2)[g.MODEL] == "done"


def test_the_model_button_downloads_and_the_step_finishes():
    guide, _, download = make()
    guide.act(g.MODEL)
    assert download.source.fetches == 1
    assert statuses(guide)[g.MODEL] == "done"


def test_a_bundled_model_skips_the_download_step_as_done():
    download = dl.ModelDownload(FakeSource(bundled=True), run_async=run_now, free_bytes=lambda _p: 1)
    guide = g.Guide(FakePermissions(), download, hotkey_words="Fn")
    row = guide.rows()[3]
    assert row.status == "done" and row.message == "Included with this app." and row.button == ""


def test_no_local_model_needed_is_skipped():
    guide, _, _ = make(source=None)
    assert statuses(guide)[g.MODEL] == "skipped"
    guide.permissions.grant_all()
    guide.refresh()
    assert guide.setup_complete()


def test_a_failed_download_offers_try_again_with_the_reason():
    def boom(report, src):
        raise RuntimeError("x")

    src = FakeSource(script=boom)
    download = dl.ModelDownload(src, run_async=run_now, free_bytes=lambda _p: 10 ** 12)
    guide = g.Guide(FakePermissions(), download, hotkey_words="Fn")
    guide.act(g.MODEL)
    row = guide.rows()[3]
    assert row.button == "Try again" and "Press Try again" in row.message
    assert row.progress.can_retry


def test_setup_is_complete_only_when_all_four_are_done():
    guide, perms, _ = make(source="present")
    assert not guide.setup_complete()
    perms.grant_all()
    guide.refresh()
    assert guide.setup_complete()


def test_try_it_shows_the_hotkey_once_the_engine_is_listening():
    guide, perms, _ = make(source="present")
    perms.grant_all()
    guide.refresh()
    assert guide.rows()[4].message == "Getting ready..."
    guide2 = g.Guide(perms, guide.download, hotkey_words="Fn or right Option", engine_running=lambda: True)
    row = guide2.rows()[4]
    assert "hold Fn or right Option" in row.message
    assert guide2.current_step() == g.TRY_IT


def test_try_it_waits_for_the_earlier_steps():
    guide, _, _ = make()
    assert guide.rows()[4].message == "Finish the steps above first."


def test_the_copy_has_no_dashes_and_mentions_the_unsigned_rule_once_with_a_link():
    guide, _, _ = make()
    text = " ".join(r.title + r.message + r.button for r in guide.rows())
    assert "\N{EM DASH}" not in text and "\N{EM DASH}" not in g.UNSIGNED_NOTE
    assert "not signed" in g.UNSIGNED_NOTE and "again" in g.UNSIGNED_NOTE
    assert g.UNSIGNED_LINK.endswith("#permissions-after-an-update")


def test_the_intro_says_where_dictation_can_go_in_the_same_words_as_about():
    from sayso.app import menu_model as mm
    assert g.INTRO.endswith("Sayso runs on this Mac. Your audio and text stay on this Mac unless "
                            "you choose a server on another computer.")
    assert mm.PRIVACY_LINE in g.INTRO and mm.PRIVACY_LINE in mm.ABOUT_PRIVACY
    assert "sends nothing anywhere" not in g.INTRO
    assert "\N{EM DASH}" not in g.INTRO


def test_open_pane_for_a_permission_step():
    guide, perms, _ = make()
    guide.open_pane_for(g.INPUT_MONITORING)
    guide.open_pane_for(g.MODEL)   # no pane: nothing happens
    assert perms.calls == [f"open:{PANE_INPUT_MONITORING}"]


def test_cancel_reaches_the_download():
    guide, _, download = make()
    guide.cancel_download()
    assert download._cancel.is_set()


def test_the_microphone_text_matches_the_privacy_page():
    """Review S9 / validator L5: the mic is open only while dictating now."""
    guide, _, _ = make(FakePermissions(mic=MIC_UNDETERMINED))
    message, _button = guide._message(g.MICROPHONE)
    assert "stays open" not in message
    assert "only while you dictate" in message and "nothing is captured" in message
