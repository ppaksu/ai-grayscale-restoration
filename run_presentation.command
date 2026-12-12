#!/bin/zsh
set -e
cd -- "${0:A:h}"
if [[ ! -x .venv/bin/streamlit ]]; then
  print -u2 "가상환경이 없습니다. README의 설치 명령을 먼저 실행하세요."
  exit 1
fi
exec .venv/bin/streamlit run presentation_app.py
