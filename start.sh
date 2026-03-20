#!/usr/bin/env bash
set -e

if [ ! -f .env ]; then
  echo "ERROR: .env file not found. Copy .env.example and fill in GROQ_API_KEY."
  exit 1
fi

source .env

if [ -z "$GROQ_API_KEY" ]; then
  echo "WARNING: GROQ_API_KEY is not set in .env — /ask endpoint will not work."
fi

LLM_PROVIDER=groq docker-compose up --build
