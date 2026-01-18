# Use official Python runtime as base image
FROM python:3.11-slim

# Set working directory in container
WORKDIR /app

# Set environment variables
# Prevents Python from writing pyc files
ENV PYTHONDONTWRITEBYTECODE=1
# Prevents Python from buffering stdout and stderr
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file (if it exists)
# Create a basic requirements.txt if not present
RUN echo "Flask==3.0.0\n\
numpy==1.24.3\n\
pandas==2.0.3\n\
scikit-learn==1.3.0\n\
matplotlib==3.7.2" > /app/requirements.txt

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application files into container
COPY app.py /app/
COPY Social_Network_Ads.csv /app/
COPY templates/ /app/templates/ 2>/dev/null || true

# Expose port 5000 for Flask application
EXPOSE 5000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:5000/')"

# Run the Flask application
CMD ["python", "app.py"]
