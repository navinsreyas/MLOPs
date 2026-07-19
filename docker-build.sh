#!/bin/bash
# =============================================================================
# Docker Build and Test Script
#
# Usage:
#   bash docker-build.sh [option]
#
# Options:
#   build       - Build the Docker image
#   run         - Run the container
#   test        - Test the API endpoints
#   stop        - Stop and remove container
#   all         - Build, run, and test
#   clean       - Remove all containers and images
# =============================================================================

set -e  # Exit on error

IMAGE_NAME="smart-grid-mlops"
IMAGE_TAG="latest"
CONTAINER_NAME="smart-grid-api"
PORT=8000

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Print colored message
print_message() {
    local color=$1
    local message=$2
    echo -e "${color}${message}${NC}"
}

# Build Docker image
build_image() {
    print_message "$BLUE" "Building Docker image: ${IMAGE_NAME}:${IMAGE_TAG}"
    docker build -t ${IMAGE_NAME}:${IMAGE_TAG} .
    print_message "$GREEN" "✓ Build complete"
}

# Run Docker container
run_container() {
    print_message "$BLUE" "Starting container: ${CONTAINER_NAME}"

    # Check if container is already running
    if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
        print_message "$YELLOW" "Container already exists. Removing..."
        docker stop ${CONTAINER_NAME} 2>/dev/null || true
        docker rm ${CONTAINER_NAME} 2>/dev/null || true
    fi

    # Run container
    docker run -d \
        --name ${CONTAINER_NAME} \
        -p ${PORT}:8000 \
        --restart unless-stopped \
        ${IMAGE_NAME}:${IMAGE_TAG}

    print_message "$GREEN" "✓ Container started on port ${PORT}"
    print_message "$BLUE" "Waiting for API to be ready..."
    sleep 5
}

# Test API endpoints
test_api() {
    print_message "$BLUE" "Testing API endpoints..."

    # Test health endpoint
    print_message "$YELLOW" "[1/3] Testing /health endpoint..."
    if curl -s http://localhost:${PORT}/health | grep -q "healthy"; then
        print_message "$GREEN" "✓ Health check passed"
    else
        print_message "$RED" "✗ Health check failed"
        return 1
    fi

    # Test root endpoint
    print_message "$YELLOW" "[2/3] Testing / endpoint..."
    if curl -s http://localhost:${PORT}/ | grep -q "Smart Grid"; then
        print_message "$GREEN" "✓ Root endpoint passed"
    else
        print_message "$RED" "✗ Root endpoint failed"
        return 1
    fi

    # Test prediction endpoint
    print_message "$YELLOW" "[3/3] Testing /predict endpoint..."
    RESPONSE=$(curl -s -X POST http://localhost:${PORT}/predict \
        -H "Content-Type: application/json" \
        -d '{
            "date": "2020-05-15",
            "min_temperature": 12.0,
            "max_temperature": 22.0,
            "solar_exposure": 15.0,
            "rainfall": 0.0,
            "school_day": "Y",
            "holiday": "N"
        }')

    if echo "$RESPONSE" | grep -q "predicted_demand"; then
        print_message "$GREEN" "✓ Prediction endpoint passed"
        print_message "$BLUE" "Sample prediction:"
        echo "$RESPONSE" | python -m json.tool 2>/dev/null || echo "$RESPONSE"
    else
        print_message "$RED" "✗ Prediction endpoint failed"
        return 1
    fi

    print_message "$GREEN" "\n✓ All tests passed!"
}

# Stop and remove container
stop_container() {
    print_message "$BLUE" "Stopping container: ${CONTAINER_NAME}"
    docker stop ${CONTAINER_NAME} 2>/dev/null || true
    docker rm ${CONTAINER_NAME} 2>/dev/null || true
    print_message "$GREEN" "✓ Container stopped and removed"
}

# Clean up all containers and images
clean_all() {
    print_message "$YELLOW" "Cleaning up Docker artifacts..."

    # Stop and remove container
    stop_container

    # Remove image
    print_message "$BLUE" "Removing image: ${IMAGE_NAME}:${IMAGE_TAG}"
    docker rmi ${IMAGE_NAME}:${IMAGE_TAG} 2>/dev/null || true

    # Prune unused images
    print_message "$BLUE" "Pruning unused Docker images..."
    docker image prune -f

    print_message "$GREEN" "✓ Cleanup complete"
}

# Show usage
show_usage() {
    cat << EOF
Usage: bash docker-build.sh [option]

Options:
  build       Build the Docker image
  run         Run the container
  test        Test the API endpoints
  stop        Stop and remove container
  all         Build, run, and test (full workflow)
  clean       Remove all containers and images
  help        Show this help message

Examples:
  bash docker-build.sh build
  bash docker-build.sh all
  bash docker-build.sh clean

For more details, see DOCKER.md
EOF
}

# Main execution
main() {
    local option=${1:-help}

    case "$option" in
        build)
            build_image
            ;;
        run)
            run_container
            ;;
        test)
            test_api
            ;;
        stop)
            stop_container
            ;;
        all)
            build_image
            run_container
            test_api
            print_message "$GREEN" "\n✓ Full workflow complete!"
            print_message "$BLUE" "Access API at: http://localhost:${PORT}"
            print_message "$BLUE" "API Docs at: http://localhost:${PORT}/docs"
            ;;
        clean)
            clean_all
            ;;
        help|--help|-h)
            show_usage
            ;;
        *)
            print_message "$RED" "Unknown option: $option"
            show_usage
            exit 1
            ;;
    esac
}

# Run main function
main "$@"
