# FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# ENV DEBIAN_FRONTEND=noninteractive
# WORKDIR /workspace

# RUN apt-get update && apt-get install -y \
#     bash wget curl git nano ca-certificates \
#     python3 python3-pip dcm2niix \
#     && rm -rf /var/lib/apt/lists/*

# COPY requirements.txt .
# RUN pip3 install -r requirements.txt

# RUN mkdir -p /data /results /scripts /workspace

# WORKDIR /data
# EXPOSE 8888

# CMD ["jupyter", "lab", "--ip=0.0.0.0", "--allow-root", \
#      "--no-browser", "--NotebookApp.token=''", "--port=8888"]


FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /workspace

RUN apt-get update && apt-get install -y \
    bash wget curl git nano ca-certificates \
    python3 python3-pip dcm2niix \
    gnupg lsb-release \
    && rm -rf /var/lib/apt/lists/*

# ── Docker CLI — permite llamar contenedores desde Jupyter ──────────────────
RUN curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
        | gpg --dearmor -o /usr/share/keyrings/docker-archive-keyring.gpg && \
    echo "deb [arch=$(dpkg --print-architecture) \
        signed-by=/usr/share/keyrings/docker-archive-keyring.gpg] \
        https://download.docker.com/linux/ubuntu \
        $(lsb_release -cs) stable" \
        > /etc/apt/sources.list.d/docker.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends docker-ce-cli && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip3 install -r requirements.txt

RUN mkdir -p /data /results /scripts /workspace

WORKDIR /data
EXPOSE 8888

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--allow-root", \
     "--no-browser", "--NotebookApp.token=''", "--port=8888"]
