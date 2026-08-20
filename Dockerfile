FROM python:3.12-slim

WORKDIR /opt/srrefine
COPY . .
RUN pip install --no-cache-dir '.[test,examples]'
CMD ["python", "examples/poisson_3d.py", "--n", "16", "--json"]

