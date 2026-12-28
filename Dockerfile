# Cumulative Curriculum RL for exploration (IROS 2023): evaluation of the released policies on the CPU, no training.
#   docker build -t ccrl:demo .
#   docker run --rm --init ccrl:demo                       # short demo
#   docker run --rm --init ccrl:demo \
#       python docker/author_script.py --algorithm CCPPO --device cpu                 # Fig. 5 (also CPPO, PPO)
#   docker run --rm --init -v "$PWD/out:/out" ccrl:demo \
#       bash docker/run_full.sh /out                                                  # everything in the log
FROM python:3.7-slim-bookworm
RUN pip install --no-cache-dir torch==1.12.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir numpy==1.21.6 gym==0.26.2 opencv-python-headless==4.6.0.66 \
      matplotlib==3.5.3 seaborn==0.12.2
ENV OMP_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/home/demo/.mpl
RUN useradd -m -u 1001 demo
WORKDIR /opt/ccrl
COPY . /opt/ccrl
USER demo
CMD ["bash", "docker/run_demo.sh"]
