FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Reranker (environ 490 Mo), avant le reste du code : il n'est pas retéléchargé à chaque modification.
COPY rag_assistant/__init__.py rag_assistant/config.py rag_assistant/reranker.py ./rag_assistant/
RUN python -m rag_assistant.reranker
COPY rag_assistant ./rag_assistant
COPY data ./data
EXPOSE 8000
CMD ["uvicorn", "rag_assistant.api:app", "--host", "0.0.0.0", "--port", "8000"]
