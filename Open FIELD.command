#!/bin/bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_DIR="$PROJECT_DIR/visualization/desktop/FIELD.app"
BUILD_SCRIPT="$PROJECT_DIR/visualization/desktop/build.sh"
APP_EXECUTABLE="$APP_DIR/Contents/MacOS/FIELD"
trap 'printf "\nFIELD could not open. Review the message above, then press Return to close.\n"; read -r _' ERR
REBUILD=0
if [ ! -x "$APP_EXECUTABLE" ]; then
  REBUILD=1
else
  for source in index.html style.css app.js solver.js benchmark.js desktop/FieldApp.swift desktop/build.sh; do
    if [ "$PROJECT_DIR/visualization/$source" -nt "$APP_EXECUTABLE" ]; then
      REBUILD=1
      break
    fi
  done
fi
if [ "$REBUILD" -eq 1 ]; then
  printf 'Building the latest FIELD app…\n'
  bash "$BUILD_SCRIPT"
fi
printf 'Opening FIELD…\n'
open "$APP_DIR"
