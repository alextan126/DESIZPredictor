# syntax=docker/dockerfile:1.7
#
# Build:
#   docker build -t desiz-aion-train .
#
# Run an interactive dev shell:
#   docker run --rm -it --gpus all --ipc=host \
#       -v "$PWD":/workspace -w /workspace \
#       -v "$HOME/.cache/huggingface":/root/.cache/huggingface \
#       desiz-aion-train
#
# Run the validation/training pipeline:
#   docker run --rm -it --gpus all --ipc=host \
#       -v "$PWD":/workspace -w /workspace \
#       -v "$HOME/.cache/huggingface":/root/.cache/huggingface \
#       desiz-aion-train \
#       python train_aion_posttrain.py --device cuda --batch-size 8 --grad-accum 4
#
# NGC login, if the image pull asks for credentials:
#   docker login nvcr.io
#   username: $oauthtoken
#   password: <your NGC API key>
#
# Notes:
#   --gpus all exposes every GPU; use --gpus '"device=0"' to pin one.
#   --ipc=host avoids PyTorch DataLoader shared-memory bus errors.
#   The Hugging Face cache mount avoids re-downloading AION weights/codecs.
#   Do not create a venv in this container; NGC already ships CUDA PyTorch.

ARG NGC_PYTORCH_TAG=25.03-py3
FROM nvcr.io/nvidia/pytorch:${NGC_PYTORCH_TAG}

WORKDIR /workspace

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

# Copy only requirements first so dependency installation is Docker-cacheable.
COPY requirements.txt /tmp/requirements.txt

# NGC's PyTorch image already includes CUDA-enabled torch and numpy builds.
# Filter them out so pip cannot replace the Blackwell-compatible runtime stack.
RUN python - <<'PY'
from pathlib import Path

blocked = {"torch", "torchvision", "torchaudio", "numpy"}
src = Path("/tmp/requirements.txt")
dst = Path("/tmp/requirements-ngc.txt")
kept = []

for raw in src.read_text().splitlines():
    line = raw.strip()
    if not line or line.startswith("#"):
        kept.append(raw)
        continue

    package = line.split(";", 1)[0].split("[", 1)[0]
    for operator in (">=", "<=", "~=", "==", ">", "<"):
        package = package.split(operator, 1)[0]
    name = package.strip().lower().replace("_", "-")

    if name in blocked:
        continue
    kept.append(raw)

dst.write_text("\n".join(kept) + "\n")
PY

RUN python - <<'PY'
from pathlib import Path

text = Path("/tmp/requirements-ngc.txt").read_text().lower()
blocked = ("torch", "torchvision", "torchaudio", "numpy")
for name in blocked:
    assert name not in text, f"{name} must not be installed over NGC runtime"
PY

RUN pip install --upgrade pip && \
    pip install -r /tmp/requirements-ngc.txt

# Show the runtime stack at build time. This makes it obvious if the container
# sees a CUDA-enabled PyTorch build.
RUN python - <<'PY'
import torch

print("torch:", torch.__version__)
print("cuda:", torch.version.cuda)
print("cuda available at build:", torch.cuda.is_available())
PY

CMD ["bash"]
