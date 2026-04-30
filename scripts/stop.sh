#!/bin/bash
# Stop AI Agent Research System

set -e

echo "Stopping AI Agent Research System..."

if command -v docker-compose &> /dev/null; then
    docker-compose down
elif docker compose version &> /dev/null; then
    docker compose down
else
    echo "Error: docker-compose not found."
    exit 1
fi

echo ""
echo "System stopped successfully."
