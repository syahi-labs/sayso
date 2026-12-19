"""Version string for Info.plist."""
import re


def plist_version(version: str) -> str:
    """CFBundleShortVersionString and CFBundleVersion take dotted integers only, so
    0.1.0.dev0 becomes 0.1.0. A pre-release suffix (.devN, aN, bN, rcN) and a local part
    (+...) are dropped."""
    m = re.match(r"^\d+(?:\.\d+)*", version)
    return m.group(0) if m else "0.0.0"
