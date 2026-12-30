"""Draw the pictures of README.md and docs/ from the app's own code, light and dark.

    HOME=$(mktemp -d) uv run python scripts/draw_pictures.py                # all, into docs/images
    HOME=$(mktemp -d) uv run python scripts/draw_pictures.py --only hero --out /tmp/pictures

The recording bar, the Sayso window, the setup guide and Check Setup are the real ones: they are
built as the app builds them and drawn into a bitmap. No window is shown, no microphone is opened,
no model is loaded and no permission is asked for. It needs a logged-in Mac.

What is not the app: the note window in the hero and the background of the pictures. The texts are
made up. What stands in the note and in History is what the default clean-up and the Roman script
step really make of the words above it (`pasted`), so a picture never shows a better result than
the code gives. The loudness of the voice in the hero is made up too, and so is how long the text
takes to appear.

Run it again after a change to the look or the words of the app, and commit the files."""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import Quartz
from AppKit import (NSAppearance, NSAppearanceNameAqua, NSAppearanceNameDarkAqua, NSApplication,
                    NSApplicationActivationPolicyAccessory, NSAttributedString, NSBezierPath,
                    NSBitmapImageRep, NSColor, NSCompositingOperationSourceOver,
                    NSDeviceRGBColorSpace, NSFont, NSFontAttributeName,
                    NSForegroundColorAttributeName, NSGradient, NSGraphicsContext, NSImage,
                    NSMakeRect, NSShadow)
from Foundation import NSURL

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))   # the stand-ins for the engine and the permissions

from app_fakes import FakePermissions, FakeShell, FakeSource   # noqa: E402
from test_home_actions import NOW, make                        # noqa: E402

from sayso import access                                       # noqa: E402
from sayso.app import bar_model as bm, controller as ctl, guide as guide_mod, report   # noqa: E402
from sayso.app.bar import RecordingBar                         # noqa: E402
from sayso.app.home import text as t                           # noqa: E402
from sayso.app.home.window import HomeWindow                   # noqa: E402
from sayso.app.state import Outcome                            # noqa: E402
from sayso.app.ui import GuideWindow, ReportWindow             # noqa: E402
from sayso.config import Config                                # noqa: E402
from sayso.doctor import Check                                 # noqa: E402
from sayso.pipeline import finalize                            # noqa: E402
from sayso.refine.basic import BasicRefiner                    # noqa: E402

# On every Mac the pictures of the guide and Check Setup have the names of macOS 26, as the words for
# them in docs/ do. The Mac they are drawn on may call Accessibility something else.
access.macos_version = lambda: (26, 0)

LOOKS = {"light": NSAppearanceNameAqua, "dark": NSAppearanceNameDarkAqua}
SCALE = 2
MEDIUM, SEMIBOLD, BOLD = 0.23, 0.3, 0.4

# ---- the made-up texts ---------------------------------------------------------------------------

# What the hero says, as the person hears it, and as the speech model writes it.
HERO_SPOKEN = "um, kal ki meeting chaar baje shift kar do aur client ko mail kar dena"
HERO_HEARD = "um, कल की मीटिंग चार बजे शिफ्ट कर दो और client को mail कर देना"

# History, newest first: minutes ago, seconds of speech, the words as the speech model wrote them.
DICTATIONS = (
    (4, 7.5, HERO_HEARD),
    (21, 6.0, "um, can you send me the uh pricing sheet before lunch? i have a call at three"),
    (48, 5.5, "हम्म मैं शाम को late आऊँगी, आप लोग खाना खा लेना"),
    (95, 8.0, "Hi Neha, thank you for the notes. i will go through them today and call you tomorrow"),
    (150, 5.0, "रास्ते से दूध और bread ले आना"),
    (1500, 9.0, "The new design looks good. uh please make the heading a little bigger and send it"),
    (1560, 6.0, "मीटिंग के बाद मुझे फोन करना, एक छोटी सी बात है"),
)


def pasted(heard: str, script: str = "roman") -> str:
    """What Sayso pastes for these words with its default clean-up, Hindi words in `script`."""
    cfg = dataclasses.replace(Config().refine, hindi_script=script)
    return finalize(heard, cfg, BasicRefiner.from_cfg(cfg)).text


# ---- drawing -------------------------------------------------------------------------------------

def rgb(code: str, alpha: float = 1.0):
    r, g, b = (int(code.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return NSColor.colorWithSRGBRed_green_blue_alpha_(r, g, b, alpha)


def blank(width: float, height: float, scale: float = SCALE):
    rep = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
        None, round(width * scale), round(height * scale), 8, 4, True, False,
        NSDeviceRGBColorSpace, 0, 0)
    rep.setSize_((width, height))
    return rep


class Canvas:
    """A bitmap to draw on, in points, with y growing downwards."""

    def __init__(self, width: float, height: float, scale: float = SCALE) -> None:
        self.w, self.h = width, height
        self.rep = blank(width, height, scale)

    def __enter__(self) -> "Canvas":
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.setCurrentContext_(
            NSGraphicsContext.graphicsContextWithBitmapImageRep_(self.rep))
        return self

    def __exit__(self, *exc) -> None:
        NSGraphicsContext.restoreGraphicsState()

    def rect(self, x, y, w, h):
        return NSMakeRect(x, self.h - y - h, w, h)

    def box(self, x, y, w, h, radius=0.0):
        return NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(self.rect(x, y, w, h),
                                                                       radius, radius)

    def fill(self, colour, x, y, w, h, radius=0.0) -> None:
        colour.set()
        self.box(x, y, w, h, radius).fill()

    def shadowed(self, colour, x, y, w, h, radius, blur=24.0, down=10.0, alpha=0.28) -> None:
        NSGraphicsContext.saveGraphicsState()
        shadow = NSShadow.alloc().init()
        shadow.setShadowColor_(NSColor.colorWithWhite_alpha_(0.0, alpha))
        shadow.setShadowBlurRadius_(blur)
        shadow.setShadowOffset_((0, -down))
        shadow.set()
        self.fill(colour, x, y, w, h, radius)
        NSGraphicsContext.restoreGraphicsState()

    def image(self, rep, x, y, w=None, h=None, clip: float = 0.0) -> None:
        w, h = w or rep.size().width, h or rep.size().height
        NSGraphicsContext.saveGraphicsState()
        if clip:
            self.box(x, y, w, h, clip).addClip()
        rep.drawInRect_fromRect_operation_fraction_respectFlipped_hints_(
            self.rect(x, y, w, h), NSMakeRect(0, 0, 0, 0), NSCompositingOperationSourceOver, 1.0,
            False, None)
        NSGraphicsContext.restoreGraphicsState()

    def text(self, words: str, x, y, size, colour, weight=0.0, centre=False, right=False) -> float:
        """Draw one line with its top at `y`; returns its width."""
        line = NSAttributedString.alloc().initWithString_attributes_(
            words, {NSFontAttributeName: NSFont.systemFontOfSize_weight_(size, weight),
                    NSForegroundColorAttributeName: colour})
        box = line.size()
        left = x - box.width / 2 if centre else x - box.width if right else x
        line.drawAtPoint_((left, self.h - y - box.height))
        return box.width


def picture_of(view, scale: float = SCALE):
    """A view as it draws itself, in a bitmap. The view's window stays hidden."""
    size = view.bounds().size
    rep = blank(size.width, size.height, scale)
    view.cacheDisplayInRect_toBitmapImageRep_(view.bounds(), rep)
    return rep


LIGHTS = ("#FF5F57", "#FEBC2E", "#28C840")
MARGIN = 34.0


def framed(window, look: str):
    """The whole window with its title bar, round corners and a shadow, on a clear background. A
    hidden window draws its three buttons in grey, so they get the colours of a window in front."""
    if window.isVisible():
        raise SystemExit("a window was shown")
    frame = window.contentView().superview()
    for _ in range(4):
        frame.layoutSubtreeIfNeeded()
    inside = picture_of(frame)
    w, h = inside.size().width, inside.size().height
    with Canvas(w + 2 * MARGIN, h + 2 * MARGIN) as c:
        c.shadowed(rgb("#1E1E1E" if look == "dark" else "#FFFFFF"), MARGIN, MARGIN, w, h, 11)
        c.image(inside, MARGIN, MARGIN, clip=11)
        for i, colour in enumerate(LIGHTS):
            c.fill(rgb(colour), MARGIN + 10 + 20 * i, MARGIN + 8, 12, 12, 6)
        NSColor.colorWithWhite_alpha_(1.0 if look == "dark" else 0.0, 0.16).set()
        edge = c.box(MARGIN, MARGIN, w, h, 11)
        edge.setLineWidth_(0.5)
        edge.stroke()
    return c.rep


# ---- the app's windows ---------------------------------------------------------------------------

def an_app(folder: Path):
    """The Sayso window's data and controller, with stand-ins for the engine, the microphone and
    the permissions, reading files in `folder` only."""
    (folder / "data").mkdir(parents=True, exist_ok=True)
    paths = {"history": folder / "data" / "history.jsonl", "vocab": folder / "vocabulary.txt"}
    with open(paths["history"], "w", encoding="utf-8") as f:
        for minutes, seconds, heard in DICTATIONS:
            f.write(json.dumps({"ts": (NOW - timedelta(minutes=minutes)).isoformat(),
                                "status": "ok", "raw": heard, "refined": pasted(heard),
                                "audio_s": seconds}, ensure_ascii=False) + "\n")
    paths["vocab"].write_text("# sayso: added by you 2026-12-20\nMeera Iyer\n"
                              "# sayso: added by you 2026-12-21\nKoramangala\n", encoding="utf-8")
    cfg = Config()
    cfg = dataclasses.replace(cfg, refine=dataclasses.replace(cfg.refine, hindi_script="roman"))
    home, app, _shell, _engine = make(paths, cfg=cfg)
    home.refresh()
    return home, app


def home_page(folder: Path, look: str, tab: str, height: float, open_first: bool = False):
    home, app = an_app(folder)
    window = HomeWindow(app, home, autosave=False)
    window.window.setContentSize_((960, height))
    if open_first:
        home.open_ids.add(home._dictations[0].id)
    window.show_tab(tab)
    return framed(window.window, look)


def guide_step(look: str, step: str):
    permissions = FakePermissions()
    permissions.grant_all()
    app = ctl.AppController(FakeShell(), permissions=permissions, load_cfg=Config,
                            guide_seen=lambda: True, mark_guide_seen=lambda: None,
                            model_source=lambda cfg: FakeSource(present=True),
                            guide_store=guide_mod.MemoryStore({"welcomed": True}))
    window = GuideWindow(app)
    app.guide.resume()
    app.guide.go_to(step)
    app.guide.choose_script("roman")
    window.reload()
    return framed(window.window, look)


def check_setup(look: str):
    app = ctl.AppController(FakeShell(), permissions=FakePermissions(), load_cfg=Config,
                            guide_seen=lambda: True, mark_guide_seen=lambda: None,
                            guide_store=guide_mod.MemoryStore())
    window = ReportWindow(app)
    checks = [Check("microphone", False, "none"), Check("secure_input", False, "on"),
              Check("accessibility", True, ""), Check("input_monitoring", True, ""),
              Check("stt_backend", True, "")]
    window.set_lines(report.format_report(checks, Config()))
    return framed(window.window, look)


# ---- the recording bar ---------------------------------------------------------------------------

class Bar:
    """The real bar, drawn at a time of our choosing. Its panel is made and never shown."""

    def __init__(self, folder: Path) -> None:
        self.bar = RecordingBar(an_app(folder)[1])
        self.bar.reduce_motion = lambda: False   # no picture depends on this Mac's own setting
        self.model = self.new_model()

    def draw(self, view: bm.BarView, at: float = 0.0, size: tuple[float, float] | None = None,
             scale: float = SCALE):
        """`at`: the moment, for the three dots. `size`: a size on the way to the full one, as
        while the bar grows and shrinks."""
        bar = self.bar
        bar.current, bar.lay = view, bm.layout(view, bar._measure)
        bar._t0 = time.monotonic() - at
        bar.panel.setContentSize_(size or (bar.lay.width, bar.lay.height))
        return picture_of(bar.view, scale)

    def new_model(self) -> bm.BarModel:
        """The words of the bar, as if app 1 were Mail and app 2 Notes."""
        return bm.BarModel(bm.SHOW_ALWAYS, app_name={1: "Mail", 2: "Notes"}.get,
                           measure=self.bar._measure)

    def size(self, view: bm.BarView) -> tuple[float, float]:
        lay = bm.layout(view, self.bar._measure)
        return lay.width, lay.height

    def hear(self, seconds: float) -> None:
        """The level of the microphone after so many seconds of a made-up voice, which rises and
        falls as words do."""
        smoother = self.bar.smoother
        smoother.reset()
        for i in range(int(seconds * 30)):
            now = i / 30
            word = abs(math.sin(now * 7.1)) * (0.55 + 0.45 * math.sin(now * 2.3 + 1))
            smoother.push(0.012 + 0.17 * max(0.0, word) ** 1.5)


KEYS = "Fn or right Option"
READY = bm.BarInput(ready=True, hotkey_words=KEYS, can_start=True)
RECORDING = bm.BarInput(ready=True, session=bm.SESSION_RECORDING, hotkey_words=KEYS)
PROCESSING = bm.BarInput(ready=True, session=bm.SESSION_PROCESSING)

BACK = {"light": "#E9ECF8", "dark": "#171A2E"}
TEXT = {"light": "#1C1E2A", "dark": "#F2F3FA"}
QUIET = {"light": "#5B6078", "dark": "#A6ABC6"}


def finished(seq: int, words: int, code: str = "", original: bool = False,
             app: int = 0) -> bm.BarInput:
    return bm.BarInput(ready=True, outcome=Outcome(seq, "ok", True, code, words, original, app))


def bar_states(folder: Path, look: str):
    """The bar in six states, each with its name."""
    bar = Bar(folder)
    bar.hear(3.4)
    m = bar.model
    rows = [("At rest", m.update(READY, 0.0))]
    m.update(RECORDING, 1.0)
    rows.append(("Listening", m.update(RECORDING, 8.0)))
    rows.append(("Hands-free mode",
                 m.update(dataclasses.replace(RECORDING, hands_free=True), 9.0)))
    rows.append(("Turning speech into text", m.update(PROCESSING, 10.0)))
    rows.append(("Done", m.update(finished(1, 13, original=True, app=1), 11.0)))
    m.update(RECORDING, 20.0)
    rows.append(("No text field was active",
                 m.update(finished(2, 4, bm.CODE_COPIED_NO_FIELD), 21.0)))
    row, width = 62.0, 640.0
    with Canvas(width, row * len(rows) + 28) as c:
        c.fill(rgb(BACK[look]), 0, 0, width, c.h, 16)
        for i, (name, view) in enumerate(rows):
            middle = 14 + row * (i + 0.5)
            c.text(name, 28, middle - 9, 14, rgb(QUIET[look]), MEDIUM)
            rep = bar.draw(view, 0.5)
            c.image(rep, 430 - rep.size().width / 2, middle - rep.size().height / 2)
    return c.rep


# ---- the hero ------------------------------------------------------------------------------------

HERO_W, HERO_H = 900.0, 450.0
BAR_SCALE = 1.3          # bigger than in life, so it can be read in a small picture
FPS = 15
RESET_AT, PRESS_AT, RELEASE_AT, PASTE_AT, END_AT = 1.8, 2.8, 7.6, 8.7, 10.6


def hero_frame(bar: Bar, look: str, now: float):
    """One moment of the hero. It begins with the text in place, so a viewer that shows only the
    first frame shows the result, then starts over with an empty note."""
    dark = look == "dark"
    ink, quiet = rgb(TEXT[look]), rgb(QUIET[look])
    there = now < RESET_AT or now >= PASTE_AT
    held = PRESS_AT <= now < RELEASE_AT
    with Canvas(HERO_W, HERO_H) as c:
        c.fill(rgb(BACK[look]), 0, 0, HERO_W, HERO_H)
        # The note: a stand-in for any app.
        x, y, w, h = 110.0, 34.0, 680.0, 200.0
        paper = rgb("#23242C" if dark else "#FFFFFF")
        c.shadowed(paper, x, y, w, h, 11, blur=22, down=8, alpha=0.22)
        c.fill(rgb("#2E3039" if dark else "#F3F3F6"), x, y, w, 40, 11)
        c.fill(paper, x, y + 28, w, 14)
        for i, colour in enumerate(LIGHTS):
            c.fill(rgb(colour), x + 10 + 20 * i, y + 8, 12, 12, 6)
        c.text("Notes", x + w / 2, y + 6, 13, quiet, SEMIBOLD, centre=True)
        c.text("For the team", x + 30, y + 50, 22, ink, BOLD)
        cursor, line = x + 30, y + 96
        if there:
            words = pasted(HERO_HEARD).split()
            c.text(" ".join(words[:-5]), x + 30, line, 20, ink)
            line += 32
            cursor += c.text(" ".join(words[-5:]), x + 30, line, 20, ink)
        c.fill(rgb("#8FA2FF" if dark else "#3B5BDB"), cursor + 2, line + 1, 2, 24)

        rep, (bw, bh) = hero_bar(bar, now)
        c.image(rep, (HERO_W - bw * BAR_SCALE) / 2, 325 - bh * BAR_SCALE, bw * BAR_SCALE,
                bh * BAR_SCALE)

        # The key, and what to do with it.
        x, y = 110.0, 358.0
        if held:
            y += 4
        else:
            c.fill(NSColor.colorWithWhite_alpha_(0.0, 0.45 if dark else 0.22), x, y + 4, 58, 50, 10)
        c.fill(rgb("#F59E0B" if held else "#3A3D4D" if dark else "#FFFFFF"), x, y, 58, 50, 10)
        c.text("fn", x + 29, y + 13, 19, rgb(TEXT["light"]) if held else ink, SEMIBOLD, centre=True)
        x += 80
        if there:
            c.text("Your words are at the cursor.", x, 356, 20, ink, SEMIBOLD)
            c.text("The “um” is gone.", x, 384, 17, quiet)
        elif held:
            spoken = HERO_SPOKEN.split()
            part = (now - PRESS_AT) / (RELEASE_AT - PRESS_AT - 0.3)
            count = min(len(spoken), int(part * len(spoken)) + 1)
            c.text("Speak.", x, 356, 20, ink, SEMIBOLD)
            c.text("“" + " ".join(spoken[:count]) + ("”" if count == len(spoken) else ""),
                   x, 384, 17, quiet)
        else:
            c.text("Hold the Fn key." if now < PRESS_AT else "Let go.", x, 370, 20, ink, SEMIBOLD)
    return c.rep


def hero_bar(bar: Bar, now: float):
    """The bar at this moment, growing and shrinking as it does on the screen."""
    m = bar.new_model()
    rest = m.update(READY, 0.0)
    m.update(RECORDING, PRESS_AT)
    listening = m.update(RECORDING, max(PRESS_AT, min(now, RELEASE_AT)))
    working = m.update(PROCESSING, RELEASE_AT)
    result = m.update(finished(1, len(pasted(HERO_HEARD).split()), original=True, app=2), PASTE_AT)
    if now < RESET_AT:
        before, view, since = result, result, now
    elif now < PRESS_AT:
        before, view, since = result, rest, now - RESET_AT
    elif now < RELEASE_AT:
        before, view, since = rest, listening, now - PRESS_AT
        bar.hear(since)
    elif now < PASTE_AT:
        before, view, since = listening, working, now - RELEASE_AT
    else:
        before, view, since = working, result, now - PASTE_AT
    a, b = bar.size(before), bar.size(view)
    part = min(1.0, since / (bm.GROW_S if b[0] > a[0] else bm.SHRINK_S))
    size = tuple(p + (q - p) * part for p, q in zip(a, b))
    return bar.draw(view, now, size, SCALE * BAR_SCALE), size


def hero(folder: Path, look: str, path: Path) -> None:
    """The loop as a GIF. While nothing moves, one frame stands for the whole time."""
    bar = Bar(folder)
    times = [0.0]
    for start, stop in ((RESET_AT, RESET_AT + 0.21), (PRESS_AT, RELEASE_AT),
                        (RELEASE_AT, PASTE_AT), (PASTE_AT, PASTE_AT + 0.21)):
        times += [start + i / FPS for i in range(round((stop - start) * FPS) + 1)
                  if start + i / FPS < stop]
    url = NSURL.fileURLWithPath_(str(path))
    out = Quartz.CGImageDestinationCreateWithURL(url, "com.compuserve.gif", len(times), None)
    gif = Quartz.kCGImagePropertyGIFDictionary
    Quartz.CGImageDestinationSetProperties(out, {gif: {Quartz.kCGImagePropertyGIFLoopCount: 0}})
    for now, after in zip(times, [*times[1:], END_AT]):
        Quartz.CGImageDestinationAddImage(
            out, hero_frame(bar, look, now).CGImage(),
            {gif: {Quartz.kCGImagePropertyGIFUnclampedDelayTime: round(after - now, 2)}})
    if not Quartz.CGImageDestinationFinalize(out):
        raise SystemExit(f"could not write {path}")


# ---- the picture other sites show for a link ------------------------------------------------------

def social(folder: Path):
    """1280 x 640 pixels: what a chat or a post shows for a link to the repository."""
    bar = Bar(folder)
    bar.hear(3.4)
    bar.model.update(RECORDING, 1.0)
    listening = bar.model.update(RECORDING, 5.0)
    white = NSColor.whiteColor()
    with Canvas(1280, 640, scale=1) as c:
        NSGradient.alloc().initWithStartingColor_endingColor_(
            rgb("#2B3596"), rgb("#12163F")).drawInRect_angle_(c.rect(0, 0, 1280, 640), -60)
        icon = NSImage.alloc().initWithContentsOfFile_(
            str(ROOT / "docs" / "images" / "icon-1024.png"))
        icon.drawInRect_fromRect_operation_fraction_(
            c.rect(76, 64, 168, 168), NSMakeRect(0, 0, 0, 0), NSCompositingOperationSourceOver, 1.0)
        c.text("Syahi Sayso", 262, 92, 84, white, BOLD)
        c.text("Hold a key and speak. Your words appear.", 92, 262, 47, white, SEMIBOLD)
        c.text("English, Hindi and Hinglish, on your Mac. Free and open source.", 92, 330, 31,
               rgb("#C9CEF5"))
        rep = bar.draw(listening, scale=2)
        c.image(rep, 92, 470, rep.size().width * 2, rep.size().height * 2)
        for i, script in enumerate(("roman", "devanagari")):
            c.text(pasted("कल की meeting चार बजे shift कर दो", script), 1188, 462 + i * 54, 36,
                   white, MEDIUM, right=True)
    return c.rep


def button():
    """The download button of README.md. One picture for light and dark pages."""
    with Canvas(300, 60) as c:
        c.fill(rgb("#3B49C9"), 0, 0, 300, 60, 14)
        c.text("Download Sayso for Mac", 150, 18, 20, NSColor.whiteColor(), SEMIBOLD, centre=True)
    return c.rep


# ---- all of them ---------------------------------------------------------------------------------

def write_png(rep, path: Path) -> None:
    rep.representationUsingType_properties_(4, {}).writeToFile_atomically_(str(path), True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "images")
    parser.add_argument("--only", default="", help="only names that start with this, such as hero")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for look, name in LOOKS.items():
            app.setAppearance_(NSAppearance.appearanceNamed_(name))
            pictures = {
                "hero-still": lambda: hero_frame(Bar(folder), look, 0.0),
                "history": lambda: home_page(folder, look, t.TAB_HISTORY, 600, open_first=True),
                "styles": lambda: home_page(folder, look, t.TAB_STYLES, 520),
                "guide": lambda: guide_step(look, guide_mod.SCRIPT),
                "check-setup": lambda: check_setup(look),
                "bar": lambda: bar_states(folder, look),
            }
            for stem, draw in pictures.items():
                if stem.startswith(args.only):
                    write_png(draw(), args.out / f"{stem}-{look}.png")
            if "hero".startswith(args.only):
                hero(folder, look, args.out / f"hero-{look}.gif")
        if "social-preview".startswith(args.only):
            write_png(social(folder), args.out / "social-preview.png")
        if "download".startswith(args.only):
            write_png(button(), args.out / "download.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
