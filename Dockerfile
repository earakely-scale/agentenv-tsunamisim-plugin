# TsunamiSimEnv on port 18765: the PTWC desk MCP server (agentenv_tsunamisim.server) with the V1 event data, behind the
# AgentEnv gateway. One container plays one episode; urn:tsunamisim:load-event/v1 loads the event. For a V2 Tier-1
# season, put the unpacked season's root in the container (a volume, or COPY) and set TSUNAMISIM_DATA to it: its
# episodes are shown to the agent through tsunamisim_v2.present (docs/agentenv.md, "V2 episodes"). The grade of such an
# episode reads its label: put the season's labels (<episode id>.npz) there too and set TSUNAMISIM_LABELS to them.
#   Build: agent-env tsunamisim setup   (docker build -t agentenv-tsunamisim-env .)
FROM python:3.12-slim
LABEL org.opencontainers.image.source="https://github.com/earakely-scale/agentenv-tsunamisim-plugin" \
      org.opencontainers.image.licenses="Apache-2.0 AND CC-BY-NC-4.0" \
      org.opencontainers.image.description="TsunamiSimEnv as an AgentEnv environment. Code Apache-2.0. Data keeps its sources' terms (data/LICENSE, data/v1/manifest.d): USGS ComCat, NWS PTWC/NTWC, NOAA NDBC and CO-OPS (public domain); IOC SLSMF sea-level data and the truth derived from it are CC BY-NC 4.0 (DOI 10.14284/482). No agency endorses this product; it is not a warning service."
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONPATH=/app
RUN pip install "agentenv-framework-protocol==0.1.370" "fastmcp==3.4.8" "mcp==1.30.0" "pydantic==2.13.5" \
    "numpy==2.4.6" "scipy==1.17.1"
WORKDIR /app
COPY LICENSE NOTICE /app/
COPY data/LICENSE /app/tsunamisim_core/data/LICENSE
COPY data/v1 /app/tsunamisim_core/data/v1
COPY src/tsunamisim_core /app/tsunamisim_core
COPY src/tsunamisim_v2 /app/tsunamisim_v2
COPY src/agentenv_tsunamisim /app/agentenv_tsunamisim
RUN useradd --create-home --uid 1000 tsunamisim
USER tsunamisim
EXPOSE 18765
CMD ["python", "-m", "agentenv_tsunamisim.server"]
