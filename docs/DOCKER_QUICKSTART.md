# Docker Quick Start - TL;DR

## 🚀 Fast Track (3 Commands)

```bash
# 1. Build the image
docker build -t smart-grid-mlops:latest .

# 2. Run the container
docker run -d -p 8000:8000 --name smart-grid-api smart-grid-mlops:latest

# 3. Test the API
curl http://localhost:8000/health
```

**Access API:** http://localhost:8000/docs

---

## 🐳 Docker Compose (Even Faster)

```bash
# Start everything
docker-compose up -d

# View logs
docker-compose logs -f

# Stop everything
docker-compose down
```

---

## 🪟 Windows Users

```batch
REM Full workflow (build + run + test)
docker-build.bat all

REM Clean up
docker-build.bat clean
```

---

## 🐧 Linux/Mac Users

```bash
# Full workflow (build + run + test)
bash docker-build.sh all

# Clean up
bash docker-build.sh clean
```

---

## 🧪 Test Endpoints

### Health Check
```bash
curl http://localhost:8000/health
```

### Make Prediction
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "date": "2020-05-15",
    "min_temperature": 12.0,
    "max_temperature": 22.0,
    "solar_exposure": 15.0,
    "rainfall": 0.0,
    "school_day": "Y",
    "holiday": "N"
  }'
```

---

## 📊 View Logs

```bash
# Docker CLI
docker logs -f smart-grid-api

# Docker Compose
docker-compose logs -f api
```

---

## 🛑 Stop & Clean Up

```bash
# Stop container
docker stop smart-grid-api

# Remove container
docker rm smart-grid-api

# Remove image
docker rmi smart-grid-mlops:latest

# Or use the helper script
docker-build.bat clean  # Windows
bash docker-build.sh clean  # Linux/Mac
```

---

## 🔍 Troubleshooting

| Issue | Solution |
|-------|----------|
| Port 8000 already in use | Use `-p 8080:8000` to map to port 8080 |
| Model not found | Run `python run_pipeline.py` first |
| Container exits immediately | Check logs: `docker logs smart-grid-api` |
| Build fails | Try `docker build --no-cache -t smart-grid-mlops:latest .` |

---

## 📚 Full Documentation

For detailed information, see [DOCKER.md](DOCKER.md)

---

## 🎯 Portfolio Demo

```bash
# Quick demo for interviews
docker-compose up -d
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"date":"2020-05-15","min_temperature":12.0,"max_temperature":22.0,"solar_exposure":15.0,"rainfall":0.0,"school_day":"Y","holiday":"N"}'

# Show in browser
start http://localhost:8000/docs  # Windows
open http://localhost:8000/docs   # Mac
xdg-open http://localhost:8000/docs  # Linux
```
