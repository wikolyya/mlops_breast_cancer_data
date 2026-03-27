FROM python:3.13
WORKDIR /src/mlops_tp

# Application dependencies
COPY src/mlops_tp/requierements.txt .
RUN pip install --no-cache-dir -r requierements.txt

# Copy source code
COPY src/mlops_tp .
EXPOSE 8080

# App user
RUN useradd -m app
USER app

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]