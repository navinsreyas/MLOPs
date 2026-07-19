@echo off
REM ============================================================================
REM Docker Build and Test Script for Windows
REM
REM Usage:
REM   docker-build.bat [option]
REM
REM Options:
REM   build       - Build the Docker image
REM   run         - Run the container
REM   test        - Test the API endpoints
REM   stop        - Stop and remove container
REM   all         - Build, run, and test
REM   clean       - Remove all containers and images
REM ============================================================================

setlocal EnableDelayedExpansion

set IMAGE_NAME=smart-grid-mlops
set IMAGE_TAG=latest
set CONTAINER_NAME=smart-grid-api
set PORT=8000

if "%1"=="" goto help
if "%1"=="help" goto help
if "%1"=="build" goto build
if "%1"=="run" goto run
if "%1"=="test" goto test
if "%1"=="stop" goto stop
if "%1"=="all" goto all
if "%1"=="clean" goto clean

echo Unknown option: %1
goto help

:build
echo [BUILD] Building Docker image: %IMAGE_NAME%:%IMAGE_TAG%
docker build -t %IMAGE_NAME%:%IMAGE_TAG% .
if %errorlevel% neq 0 (
    echo [ERROR] Build failed
    exit /b 1
)
echo [SUCCESS] Build complete
goto end

:run
echo [RUN] Starting container: %CONTAINER_NAME%

REM Check if container exists and remove it
docker ps -a --format "{{.Names}}" | findstr /x %CONTAINER_NAME% >nul 2>&1
if %errorlevel% equ 0 (
    echo [INFO] Container already exists. Removing...
    docker stop %CONTAINER_NAME% >nul 2>&1
    docker rm %CONTAINER_NAME% >nul 2>&1
)

REM Run container
docker run -d --name %CONTAINER_NAME% -p %PORT%:8000 --restart unless-stopped %IMAGE_NAME%:%IMAGE_TAG%
if %errorlevel% neq 0 (
    echo [ERROR] Failed to start container
    exit /b 1
)

echo [SUCCESS] Container started on port %PORT%
echo [INFO] Waiting for API to be ready...
timeout /t 5 /nobreak >nul
goto end

:test
echo [TEST] Testing API endpoints...

echo [1/3] Testing /health endpoint...
curl -s http://localhost:%PORT%/health | findstr "healthy" >nul
if %errorlevel% equ 0 (
    echo [PASS] Health check passed
) else (
    echo [FAIL] Health check failed
    exit /b 1
)

echo [2/3] Testing / endpoint...
curl -s http://localhost:%PORT%/ | findstr "Smart Grid" >nul
if %errorlevel% equ 0 (
    echo [PASS] Root endpoint passed
) else (
    echo [FAIL] Root endpoint failed
    exit /b 1
)

echo [3/3] Testing /predict endpoint...
curl -s -X POST http://localhost:%PORT%/predict -H "Content-Type: application/json" -d "{\"date\":\"2020-05-15\",\"min_temperature\":12.0,\"max_temperature\":22.0,\"solar_exposure\":15.0,\"rainfall\":0.0,\"school_day\":\"Y\",\"holiday\":\"N\"}" | findstr "predicted_demand" >nul
if %errorlevel% equ 0 (
    echo [PASS] Prediction endpoint passed
) else (
    echo [FAIL] Prediction endpoint failed
    exit /b 1
)

echo.
echo [SUCCESS] All tests passed!
goto end

:stop
echo [STOP] Stopping container: %CONTAINER_NAME%
docker stop %CONTAINER_NAME% >nul 2>&1
docker rm %CONTAINER_NAME% >nul 2>&1
echo [SUCCESS] Container stopped and removed
goto end

:all
call :build
if %errorlevel% neq 0 exit /b 1
call :run
if %errorlevel% neq 0 exit /b 1
call :test
if %errorlevel% neq 0 exit /b 1
echo.
echo [SUCCESS] Full workflow complete!
echo [INFO] Access API at: http://localhost:%PORT%
echo [INFO] API Docs at: http://localhost:%PORT%/docs
goto end

:clean
echo [CLEAN] Cleaning up Docker artifacts...
call :stop
echo [INFO] Removing image: %IMAGE_NAME%:%IMAGE_TAG%
docker rmi %IMAGE_NAME%:%IMAGE_TAG% >nul 2>&1
echo [INFO] Pruning unused Docker images...
docker image prune -f
echo [SUCCESS] Cleanup complete
goto end

:help
echo Usage: docker-build.bat [option]
echo.
echo Options:
echo   build       Build the Docker image
echo   run         Run the container
echo   test        Test the API endpoints
echo   stop        Stop and remove container
echo   all         Build, run, and test (full workflow)
echo   clean       Remove all containers and images
echo   help        Show this help message
echo.
echo Examples:
echo   docker-build.bat build
echo   docker-build.bat all
echo   docker-build.bat clean
echo.
echo For more details, see DOCKER.md
goto end

:end
endlocal
