# Use standard official Python slim image
FROM python:3.11-slim

# Install system dependencies and SUMO
RUN apt-get update && apt-get install -y --no-install-recommends \
    sumo \
    sumo-tools \
    sumo-doc \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set SUMO_HOME environment variables
ENV SUMO_HOME=/usr/share/sumo
ENV PATH="/usr/share/sumo/bin:${PATH}"

# Set working directory
WORKDIR /app

# Copy dependency definition and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source repository
COPY . .

# Expose ports: Streamlit dashboard uses 8501
EXPOSE 8501

# Run the Streamlit Dashboard app
CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
