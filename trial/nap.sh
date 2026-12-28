#!/bin/bash
# A trial, not for main: starts trial/nap_app.py as an app of its own, as a person would, and shows what it wrote.
set -u; here=$PWD; app="$here/NapTrial.app"; mkdir -p "$app/Contents/MacOS"
uv venv -q --python 3.11 .nap && uv pip install -q --python .nap/bin/python pyobjc-framework-Cocoa==12.2.2
cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict><key>CFBundleIdentifier</key><string>org.example.naptrial</string><key>CFBundleName</key><string>NapTrial</string><key>CFBundleExecutable</key><string>run</string><key>CFBundlePackageType</key><string>APPL</string><key>LSUIElement</key><true/></dict></plist>
PLIST
printf '#!/bin/bash\nexec "%s/.nap/bin/python" -u "%s/trial/nap_app.py" > "%s/nap.txt" 2>&1\n' "$here" "$here" "$here" > "$app/Contents/MacOS/run"; chmod +x "$app/Contents/MacOS/run"
open "$app"; for i in $(seq 1 60); do sleep 5; grep -q "^over" nap.txt 2>/dev/null && break; done; sw_vers -productVersion; cat nap.txt
