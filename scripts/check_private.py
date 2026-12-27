"""Private-data gate: fail if a file or a commit carries a detail that should not be public.

Looks in every tracked file (and any untracked file that is not ignored) for generic patterns:
private-network host suffixes, private and carrier-grade NAT IP addresses, home-directory paths,
email addresses and API-key-like tokens. With `--log` it also checks the author and committer
email of every non-merge commit reachable from HEAD against the same email rule.

    uv run python scripts/check_private.py            # working tree
    uv run python scripts/check_private.py --log      # commit author and committer emails

Exit 1 and list file:line (or the commit) for each hit. Exempt files are listed in EXEMPT.
"""
from __future__ import annotations

import ipaddress
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
# The two in licenses/ are verbatim licence texts with the mail addresses of their authors.
EXEMPT = {"LICENSE", "licenses/Python-3.11-included-software.rst",
          "licenses/compiled-parts-notices.txt"}
EXEMPT_PREFIXES: tuple[str, ...] = ()

ALLOWED_EMAILS = {"noreply@syahi.sh"}
ALLOWED_EMAIL_DOMAINS = {"example.com"}
# Documentation and test addresses that may appear. Add an exact address here to allow it.
# The network base addresses are the ones named in the constants below.
ALLOWED_IPS: set[str] = {"127.0.0.1", "0.0.0.0", "192.0.2.1", "192.168.1.10", "10.0.0.5", "10.1.2.3",
                     "10.0.0.0", "172.16.0.0", "192.168.0.0", "100.64.0.0"}

TAILNET = re.compile(r"\.ts\.net\b", re.IGNORECASE)
IPV4 = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?![\d.])")
HOME_PATH = re.compile(r"/(?:Users|home)/(?!<|\{|\$|\.\.\.|name\b|user\b|you\b|someone\b|runner\b|me\b)[A-Za-z0-9._-]+/")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
TOKEN = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")

CGNAT = ipaddress.ip_network("100.64.0.0/10")
RFC1918 = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]


def bad_email(address: str) -> bool:
    address = address.lower()
    return address not in ALLOWED_EMAILS and address.rsplit("@", 1)[1] not in ALLOWED_EMAIL_DOMAINS


def bad_ip(text: str) -> bool:
    if text in ALLOWED_IPS:
        return False
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        return False
    return ip in CGNAT or any(ip in net for net in RFC1918)


def scan_line(line: str) -> list[str]:
    found: list[str] = []
    if TAILNET.search(line):
        found.append("private-network host suffix")
    if any(bad_ip(m) for m in IPV4.findall(line)):
        found.append("private or carrier-grade NAT IP address")
    if HOME_PATH.search(line):
        found.append("home-directory path")
    if any(bad_email(m) for m in EMAIL.findall(line)):
        found.append("email address")
    if TOKEN.search(line):
        found.append("API-key-like token")
    return found


def _files() -> list[pathlib.Path]:
    try:
        out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                             cwd=ROOT, capture_output=True, check=True).stdout
        names = [n for n in out.decode("utf-8").split("\0") if n]
    except (OSError, subprocess.CalledProcessError):
        names = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*")
                 if p.is_file() and ".git" not in p.parts and ".venv" not in p.parts]
    return [ROOT / n for n in sorted(names)
            if n not in EXEMPT and not n.startswith(EXEMPT_PREFIXES)]


def scan_files(hits: list[str]) -> None:
    for path in _files():
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for number, line in enumerate(text.splitlines(), 1):
            for what in scan_line(line):
                hits.append(f"{path.relative_to(ROOT)}:{number}: {what}")


def scan_log(hits: list[str]) -> None:
    out = subprocess.run(["git", "log", "--no-merges", "--format=%H %ae%n%H %ce", "HEAD"], cwd=ROOT,
                         capture_output=True, check=True).stdout.decode("utf-8", "replace")
    for line in out.splitlines():
        sha, _, email = line.partition(" ")
        if email and bad_email(email.strip()):
            hits.append(f"commit {sha[:10]}: author or committer email not allowed")


def main(argv: list[str]) -> int:
    hits: list[str] = []
    if "--log" in argv:
        scan_log(hits)
    else:
        scan_files(hits)
    if hits:
        print("private details found:", file=sys.stderr)
        for h in hits:
            print(f"  {h}", file=sys.stderr)
        return 1
    print("no private details found")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
