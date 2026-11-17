#!/bin/bash
set -euo pipefail
DESKTOP_DIR="$(cd "$(dirname "$0")" && pwd)"
VISUALIZATION_DIR="$(dirname "$DESKTOP_DIR")"
APP_DIR="$DESKTOP_DIR/FIELD.app"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources/web"
xcrun swiftc "$DESKTOP_DIR/FieldApp.swift" -o "$APP_DIR/Contents/MacOS/FIELD" -framework Cocoa -framework WebKit -framework Network -O -module-cache-path "${TMPDIR:-/tmp}/field-swift-cache"
for asset in index.html style.css app.js solver.js benchmark.js; do
  cp "$VISUALIZATION_DIR/$asset" "$APP_DIR/Contents/Resources/web/$asset"
done
cat > "$APP_DIR/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>FIELD</string>
<key>CFBundleIdentifier</key><string>research.fixedreasoners.field</string>
<key>CFBundleName</key><string>FIELD</string>
<key>CFBundleDisplayName</key><string>FIELD</string>
<key>CFBundleVersion</key><string>1</string>
<key>CFBundleShortVersionString</key><string>0.1.0</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>NSHighResolutionCapable</key><true/>
<key>LSMinimumSystemVersion</key><string>13.0</string>
<key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
</dict></plist>
PLIST
xattr -dr com.apple.FinderInfo "$APP_DIR" 2>/dev/null || true
xattr -dr com.apple.ResourceFork "$APP_DIR" 2>/dev/null || true
codesign --force --deep --sign - "$APP_DIR"
PROJECT_DIR="$(dirname "$VISUALIZATION_DIR")"
if [ ! -e "$PROJECT_DIR/FIELD.app" ] && [ ! -L "$PROJECT_DIR/FIELD.app" ]; then
  ln -s visualization/desktop/FIELD.app "$PROJECT_DIR/FIELD.app"
fi
echo "Built $APP_DIR"
echo "Open FIELD.app in the repository root, or use Open FIELD.command."
