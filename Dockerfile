FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV HOST=0.0.0.0
ENV PORT=5000

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py train_model.py crop_yield_data.csv ./
COPY templates ./templates
COPY static ./static
COPY models ./models

EXPOSE 5000

CMD ["python", "app.py"]
