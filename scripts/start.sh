#!/bin/bash
# Start AI Agent Research System

set -e

echo "==========================================="
echo "  AI Agent Research System - Starting..."
echo "==========================================="

# Create necessary directories
mkdir -p data logs generated_code experiments research analysis

# Check for Docker
if ! command -v docker &> /dev/null; then
    echo "Error: Docker is not installed. Please install Docker first."
    exit 1
fi

# Check if docker-compose is available
if command -v docker-compose &> /dev/null; then
    COMPOSE_CMD="docker-compose"
elif docker compose version &> /dev/null; then
    COMPOSE_CMD="docker compose"
else
    echo "Error: docker-compose not found."
    exit 1
fi

echo ""
echo "Starting Redis message bus..."
$COMPOSE_CMD up -d redis
echo "Waiting for Redis to start..."
sleep 3

echo ""
echo "Starting API service..."
$COMPOSE_CMD up -d api

echo ""
echo "Starting Agent services..."
$COMPOSE_CMD up -d code-generation-agent
$COMPOSE_CMD up -d log-analysis-agent

echo ""
echo "==========================================="
echo "  System started successfully!"
echo ""
echo "  API:         http://localhost:8000"
echo "  API Docs:    http://localhost:8000/docs"
echo "  Health:      http://localhost:8000/health"
echo "==========================================="

# Show running containers
echo ""
echo "Running containers:"
$COMPOSE_CMD ps
