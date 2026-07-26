# Docker Deployment Guide - Smart Grid MLOps API

## Overview

This guide covers containerizing the Smart Grid Demand Forecasting API using Docker for portable, production-ready deployment.

**Image Size:** not yet measured — pending verified build (multi-stage build)
**Base:** `python:3.9-slim`
**Security:** Non-root user, health checks, minimal attack surface

---

## Prerequisites

### Install Docker

**Windows/Mac:**
- Download Docker Desktop: https://www.docker.com/products/docker-desktop

**Linux:**
```bash
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
```

### Verify Installation

```bash
docker --version
# Expected: Docker version 20.10+ or higher

docker-compose --version
# Expected: Docker Compose version 2.0+ or higher
```

---

## Quick Start

### Option 1: Docker Compose (Recommended)

```bash
# Build and start the API
docker-compose up -d

# View logs
docker-compose logs -f api

# Test the API
curl http://localhost:8000/health

# Stop the API
docker-compose down
```

### Option 2: Docker CLI

```bash
# Build the image
docker build -t smart-grid-mlops:latest .

# Run the container
docker run -d \
  --name smart-grid-api \
  -p 8000:8000 \
  smart-grid-mlops:latest

# View logs
docker logs -f smart-grid-api

# Stop the container
docker stop smart-grid-api
docker rm smart-grid-api
```

---

## Detailed Instructions

### Step 1: Prepare the Environment

Ensure you have the required files:

```
Mlops/
├── Dockerfile              # Multi-stage build configuration
├── .dockerignore           # Files to exclude from build
├── docker-compose.yml      # Orchestration config
├── requirements.txt        # Python dependencies
├── src/
│   └── app.py              # FastAPI application
├── models/
│   └── production_model.json  # Trained model (REQUIRED)
└── data/
    └── reference/          # Reference data (optional for API)
```

**IMPORTANT:** Ensure `models/production_model.json` exists!

```bash
# Check if model exists
ls models/production_model.json

# If not, run the pipeline first
python run_pipeline.py
```

---

### Step 2: Build the Docker Image

#### Using Docker CLI

```bash
# Basic build
docker build -t smart-grid-mlops:latest .

# Build with specific tag
docker build -t smart-grid-mlops:v2.0 .

# Build with build arguments (advanced)
docker build \
  --build-arg PYTHON_VERSION=3.9 \
  -t smart-grid-mlops:latest .

# View build progress (verbose)
docker build --progress=plain -t smart-grid-mlops:latest .
```

**Build time:** not yet measured — pending verified build

#### Using Docker Compose

```bash
# Build the image
docker-compose build

# Build without cache (force rebuild)
docker-compose build --no-cache
```

---

### Step 3: Run the Container

#### Using Docker CLI

```bash
# Run in detached mode (background)
docker run -d \
  --name smart-grid-api \
  -p 8000:8000 \
  --restart unless-stopped \
  smart-grid-mlops:latest

# Run with volume mounts (persist logs)
docker run -d \
  --name smart-grid-api \
  -p 8000:8000 \
  -v $(pwd)/logs:/app/logs \
  -v $(pwd)/reports:/app/reports \
  smart-grid-mlops:latest

# Run in interactive mode (for debugging)
docker run -it \
  --name smart-grid-api \
  -p 8000:8000 \
  smart-grid-mlops:latest \
  /bin/bash
```

#### Using Docker Compose

```bash
# Start services (detached)
docker-compose up -d

# Start services (foreground, see logs)
docker-compose up

# Start specific service
docker-compose up api

# Scale the API (run multiple instances)
docker-compose up --scale api=3
```

---

### Step 4: Test the Deployment

#### Health Check

```bash
# Using curl
curl http://localhost:8000/health

# Expected response:
{
  "status": "healthy",
  "model_loaded": true,
  "model_version": "v2.0_covid_adapted",
  "uptime_seconds": 123.45,
  "timestamp": "2026-01-29T12:34:56Z"
}
```

#### API Documentation

Open in browser:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

#### Make a Prediction

All ten fields below are **required** — the API never invents defaults for prediction-time
market/weather inputs.

```bash
# Using curl
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "date": "2020-05-15",
    "min_temperature": 12.0,
    "max_temperature": 22.0,
    "solar_exposure": 15.0,
    "rainfall": 0.0,
    "school_day": "Y",
    "holiday": "N",
    "RRP": 45.0,
    "RRP_positive": 45.0,
    "RRP_negative": 0.0,
    "frac_at_neg_RRP": 0.0
  }'

# Actual response (reproduced locally against the committed models/production_model.json
# via fastapi.testclient.TestClient, 2026-07-25):
{
  "predicted_demand": 118289.23,
  "model_version": "v2.0_covid_adapted",
  "timestamp": "2026-07-25T10:44:59.790885+00:00",
  "features_used": 13
}
```

#### Using Python

```python
import requests

url = "http://localhost:8000/predict"
data = {
    "date": "2020-05-15",
    "min_temperature": 12.0,
    "max_temperature": 22.0,
    "solar_exposure": 15.0,
    "rainfall": 0.0,
    "school_day": "Y",
    "holiday": "N",
    "RRP": 45.0,
    "RRP_positive": 45.0,
    "RRP_negative": 0.0,
    "frac_at_neg_RRP": 0.0
}

response = requests.post(url, json=data)
print(response.json())
```

---

## Docker Commands Reference

### Container Management

```bash
# List running containers
docker ps

# List all containers (including stopped)
docker ps -a

# View container logs
docker logs smart-grid-api

# Follow logs in real-time
docker logs -f smart-grid-api

# View last 100 lines
docker logs --tail 100 smart-grid-api

# Stop container
docker stop smart-grid-api

# Start container
docker start smart-grid-api

# Restart container
docker restart smart-grid-api

# Remove container
docker rm smart-grid-api

# Remove container (force, even if running)
docker rm -f smart-grid-api
```

### Image Management

```bash
# List images
docker images

# Remove image
docker rmi smart-grid-mlops:latest

# Remove unused images
docker image prune

# Remove all unused images
docker image prune -a

# View image details
docker inspect smart-grid-mlops:latest

# View image history (layers)
docker history smart-grid-mlops:latest
```

### Debugging

```bash
# Execute command in running container
docker exec -it smart-grid-api bash

# View container resource usage
docker stats smart-grid-api

# View container processes
docker top smart-grid-api

# Inspect container
docker inspect smart-grid-api

# View container health
docker inspect --format='{{.State.Health.Status}}' smart-grid-api
```

---

## Docker Compose Commands

```bash
# Start services
docker-compose up -d

# Stop services
docker-compose down

# View logs
docker-compose logs -f

# View logs for specific service
docker-compose logs -f api

# Restart services
docker-compose restart

# Rebuild and restart
docker-compose up -d --build

# View running services
docker-compose ps

# Execute command in service
docker-compose exec api bash

# Scale service (run multiple instances)
docker-compose up -d --scale api=3

# Remove stopped containers
docker-compose rm
```

---

## Production Deployment

### Environment Variables

Create a `.env` file (NOT in Git):

```bash
# .env
LOG_LEVEL=info
WORKERS=4
MAX_REQUESTS=1000
MAX_REQUESTS_JITTER=100
```

Update `docker-compose.yml`:

```yaml
services:
  api:
    env_file:
      - .env
```

### Using Docker Swarm (Orchestration)

```bash
# Initialize swarm
docker swarm init

# Deploy stack
docker stack deploy -c docker-compose.yml mlops

# List services
docker service ls

# Scale service
docker service scale mlops_api=5

# View service logs
docker service logs -f mlops_api

# Remove stack
docker stack rm mlops
```

### Using Kubernetes

Create `k8s-deployment.yaml`:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: smart-grid-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: smart-grid-api
  template:
    metadata:
      labels:
        app: smart-grid-api
    spec:
      containers:
      - name: api
        image: smart-grid-mlops:latest
        ports:
        - containerPort: 8000
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 10
          periodSeconds: 30
---
apiVersion: v1
kind: Service
metadata:
  name: smart-grid-api-service
spec:
  type: LoadBalancer
  selector:
    app: smart-grid-api
  ports:
  - port: 80
    targetPort: 8000
```

Deploy:

```bash
kubectl apply -f k8s-deployment.yaml
```

---

## Troubleshooting

### Issue: Model file not found

**Error:**
```
FileNotFoundError: Production model not found: /app/models/production_model.json
```

**Solution:**
```bash
# Ensure model exists before building
ls models/production_model.json

# If missing, run the pipeline
python run_pipeline.py
```

### Issue: Port already in use

**Error:**
```
Error: port 8000 is already allocated
```

**Solution:**
```bash
# Use a different port
docker run -p 8080:8000 smart-grid-mlops:latest

# Or stop the conflicting container
docker ps
docker stop <container-id>
```

### Issue: Container exits immediately

**Solution:**
```bash
# View exit logs
docker logs smart-grid-api

# Run in interactive mode to debug
docker run -it smart-grid-mlops:latest /bin/bash
```

### Issue: Build fails - missing dependencies

**Solution:**
```bash
# Clear Docker cache and rebuild
docker-compose build --no-cache

# Or using Docker CLI
docker build --no-cache -t smart-grid-mlops:latest .
```

---

## Performance Optimization

### Multi-Worker Configuration

Edit `Dockerfile` CMD to adjust workers:

```dockerfile
CMD ["uvicorn", "src.api.app:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "8"]  # Increase for higher throughput
```

**Rule of thumb:** `workers = (2 x num_cores) + 1`

### Image Size Optimization

Current image size: not yet measured — pending verified build

Further optimization:
```dockerfile
# Use alpine base (smaller)
FROM python:3.9-alpine

# Multi-stage build (already implemented)
# Remove unnecessary packages
```

### Caching Strategy

Docker caches layers. To maximize cache hits:
1. Copy `requirements.txt` first
2. Install dependencies
3. Copy source code last (changes most frequently)

---

## CI/CD Integration

### GitHub Actions

Create `.github/workflows/docker.yml`:

```yaml
name: Build and Push Docker Image

on:
  push:
    branches: [ main ]

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2

      - name: Build Docker image
        run: docker build -t smart-grid-mlops:${{ github.sha }} .

      - name: Test container
        run: |
          docker run -d --name test -p 8000:8000 smart-grid-mlops:${{ github.sha }}
          sleep 10
          curl -f http://localhost:8000/health
          docker stop test

      - name: Push to Docker Hub
        run: |
          echo ${{ secrets.DOCKER_PASSWORD }} | docker login -u ${{ secrets.DOCKER_USERNAME }} --password-stdin
          docker push smart-grid-mlops:${{ github.sha }}
```

---

## Security Best Practices

✅ **Non-root user:** Container runs as `mlops` user (UID 1000)
✅ **Minimal base image:** `python:3.9-slim` reduces attack surface
✅ **Multi-stage build:** Separates build tools from runtime
✅ **Health checks:** Enables orchestration to detect unhealthy containers
✅ **No secrets in image:** Use environment variables or secrets management
✅ **Read-only filesystem:** (Optional) Add `--read-only` flag

---

## Summary

**Build:**
```bash
docker build -t smart-grid-mlops:latest .
```

**Run:**
```bash
docker run -d -p 8000:8000 --name smart-grid-api smart-grid-mlops:latest
```

**Test:**
```bash
curl http://localhost:8000/health
```

**Stop:**
```bash
docker stop smart-grid-api && docker rm smart-grid-api
```

**Or use Docker Compose:**
```bash
docker-compose up -d    # Start
docker-compose down     # Stop
```

---

## Portfolio Presentation

When presenting this to recruiters:

1. **Show the Dockerfile:**
   - "I used a multi-stage build to reduce image size (exact reduction not yet measured — pending verified build)"
   - "Non-root user improves security"

2. **Demonstrate deployment:**
   ```bash
   docker-compose up -d
   curl http://localhost:8000/health
   ```

3. **Highlight production features:**
   - Health checks for Kubernetes integration
   - Multi-worker support for high throughput
   - Volume mounts for persistent logs

4. **Discuss scalability:**
   - "This containerized API can scale horizontally with Kubernetes"
   - "Health checks enable automatic restarts if the service fails"

---

## Next Steps

To enhance deployment:
1. **Add monitoring:** Prometheus + Grafana
2. **Add load balancing:** Nginx reverse proxy
3. **Add caching:** Redis for model predictions
4. **Deploy to cloud:** AWS ECS, Google Cloud Run, Azure Container Instances
