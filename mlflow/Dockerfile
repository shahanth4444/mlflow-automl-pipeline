FROM python:3.10-slim

RUN pip install --no-cache-dir mlflow==2.20.4

WORKDIR /mlflow

EXPOSE 5000

CMD ["mlflow", "server", "--backend-store-uri", "sqlite:////mlflow/mlflow.db", "--default-artifact-root", "/mlflow/artifacts", "--host", "0.0.0.0", "--port", "5000"]
