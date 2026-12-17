#!/bin/bash
# Run on the Mac after preparing Resources (see README). No network or root privileges needed.
set -euo pipefail
cd "$(dirname "$0")"
resources=${RESOURCES:-dist/Resources}
app=${1:-"$PWD/dist/拾弦读谱.app"}
if [[ -e "$app" ]]; then printf '不会覆盖现有应用：%s\n' "$app" >&2; exit 1; fi
for item in Web/index.html Web/reader.js Web/style.css Web/strings.webp Web/font/Bravura.woff2 Examples/demo.gp5 sonivox.sf2; do
  [[ -s "$resources/$item" ]] || { printf '缺少资源：%s\n' "$item" >&2; exit 1; }
done
work=$(mktemp -d -t stringlab-compile)
mkdir -p "$work/Reader.iconset"
xcrun swift Icon.swift "$work/Reader.iconset"
xcrun swift Scratch.swift "$work/Scratch.wav"
iconutil -c icns "$work/Reader.iconset" -o "$work/Reader.icns"
flags=(-swift-version 5 -target arm64-apple-macosx13.0)
if [[ ${SMOKE:-0} == 1 ]]; then flags+=(-D SMOKE tests/Smoke.swift); else flags+=(-O); fi
xcrun swiftc "${flags[@]}" Reader/*.swift -o "$work/StringLabReader"
plutil -lint Info.plist
mkdir -p "$app/Contents/MacOS"
cp Info.plist "$app/Contents/"
if [[ ${SMOKE:-0} == 1 ]]; then
  plutil -replace CFBundleIdentifier -string local.stringlab.testreader "$app/Contents/Info.plist"
  plutil -remove CFBundleDocumentTypes "$app/Contents/Info.plist"
fi
cp "$work/StringLabReader" "$app/Contents/MacOS/"
mkdir "$app/Contents/Resources"
cp -R "$resources/Web" "$resources/Licenses" "$resources/Examples" "$resources/sonivox.sf2" "$work/Scratch.wav" "$work/Reader.icns" "$app/Contents/Resources/"
codesign --sign - --timestamp=none "$app"
codesign --verify --deep --strict --verbose=2 "$app"
