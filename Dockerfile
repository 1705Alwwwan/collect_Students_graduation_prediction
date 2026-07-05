# ==========================================
# Base Image
# ==========================================
FROM python:3.11-slim

# ==========================================
# Environment
# ==========================================
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# ==========================================
# Working Directory
# ==========================================
WORKDIR /app

# ==========================================
# Install Dependencies
# ==========================================
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ==========================================
# Copy Project
# ==========================================
COPY . .

# ==========================================
# Streamlit Configuration
# ==========================================
EXPOSE 8501

# ==========================================
# Run Streamlit
# ==========================================
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]