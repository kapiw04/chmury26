FROM apache/spark:3.5.6-python3

USER root

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SPARK_HOME=/opt/spark \
    PYTHONPATH=/opt/spark/python:/opt/spark/python/lib/py4j-0.10.9.7-src.zip:/app

WORKDIR /app

COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip && \
    pip install --prefer-binary -r /tmp/requirements.txt && \
    rm -f /tmp/requirements.txt

# Allow the Spark user to write generated datasets and Ivy files.
RUN mkdir -p /app/data/generated /tmp/.ivy2 && \
    chmod -R 777 /app/data /tmp/.ivy2

EXPOSE 4040

CMD ["python3", "demos/run_all_demos.py"]
