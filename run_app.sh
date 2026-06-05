#!/usr/bin/env bash

# This script ensures the Streamlit app can start even if port 8501 is already in use.
# It will terminate any process listening on that port and then launch the app.

PORT=8501

# Find and kill any process using the port
if lsof -i :$PORT -t >/dev/null 2>&1; then
  echo "Port $PORT is in use. Killing existing process..."
  lsof -i :$PORT -t | xargs -r kill -9
fi

# Start Streamlit on the desired port
streamlit run app.py --server.port $PORT
