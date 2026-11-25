#!/usr/bin/env bash
# Fetch the model repositories at the commits DyaFDB was run with, and apply the
# two small additions they need. Safe to run again.
#
#   bash scripts/setup_third_party.sh              # all four repositories
#   bash scripts/setup_third_party.sh personaplex  # only the ones named
#
# Names: personaplex, Raon-Speech, Raon-SpeechChat-Demo, Lychee-FD.
# Set RAON_PATCH=1 to also apply scripts/patches/raon_attention_backend.patch
# (see third_party/README.md for when that is needed).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

if [ "$#" -eq 0 ]; then
  set -- personaplex Raon-Speech Raon-SpeechChat-Demo Lychee-FD
fi
for name in "$@"; do
  git submodule update --init "third_party/$name"
done

for name in "$@"; do
  case "$name" in
    Lychee-FD)
      # The public repository imports lychee_fd.models.lychee_duplex, which it
      # does not ship. The model class is shipped under Training_package, so
      # copy those files into place and add a re-export shim.
      SRC=third_party/Lychee-FD/Training_package/Code/Models
      DST=third_party/Lychee-FD/lychee_fd/models
      mkdir -p "$DST"
      cp "$SRC/StepAudioDuplexV9.py" "$SRC/modeling_step_audio_2.py" \
         "$SRC/configuration_step_audio_2.py" "$DST/"
      : > "$DST/__init__.py"
      cp scripts/patches/lychee_duplex.py "$DST/lychee_duplex.py"
      echo "Lychee-FD: lychee_fd/models ready"
      ;;
    Raon-SpeechChat-Demo)
      if [ "${RAON_PATCH:-0}" = "1" ]; then
        if git -C third_party/Raon-SpeechChat-Demo apply --check \
             "$ROOT/scripts/patches/raon_attention_backend.patch" 2>/dev/null; then
          git -C third_party/Raon-SpeechChat-Demo apply \
            "$ROOT/scripts/patches/raon_attention_backend.patch"
          echo "Raon-SpeechChat-Demo: attention backend patch applied"
        else
          echo "Raon-SpeechChat-Demo: patch already applied or does not apply, skipped"
        fi
      fi
      ;;
  esac
done
