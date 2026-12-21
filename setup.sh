#!/usr/bin/env bash
# Keep model weights, benchmark sources and Python environments outside the project.
set -euo pipefail

project=$(cd "$(dirname "$0")" && pwd)
export WORK_DIR=${WORK_DIR:-"$HOME/asyncrua-data"}
mkdir -p "$WORK_DIR"
WORK_DIR=$(cd "$WORK_DIR" && pwd)
envs="$WORK_DIR/envs"
mkdir -p "$envs" "$WORK_DIR"/{src,cache,models}
export UV_CACHE_DIR="$WORK_DIR/cache/uv" HF_HOME="$WORK_DIR/cache/hf"
export MAMBA_ROOT_PREFIX="$WORK_DIR/cache/mamba"
export UV_PYTHON_INSTALL_DIR="$WORK_DIR/cache/python"

download() {
    uv tool run --from huggingface_hub==2.4.0 hf download "$@"
}

install_model() {
    local prefix="$envs/asyncrua" python="$envs/asyncrua/bin/python"
    local model repo revision checksum
    [[ -x "$python" ]] || uv venv --python 3.12.15 "$prefix"
    uv pip install --python "$python" --torch-backend cu130 \
        --find-links https://flashinfer.ai/whl/flashinfer-cubin/ \
        torch==2.14.0 vllm==0.34.0 transformers==5.22.2 numpy==2.2.6 \
        flashinfer-cubin==0.7.3 nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88 \
        nvidia-nvvm==13.0.88 nvidia-cuda-cccl==13.0.85 nvidia-cuda-profiler-api==13.0.85 \
        ninja==1.13.2 fsspec==2026.6.0 pillow pyyaml -e "$project"

    # Supply the link names used by the CUDA extension compiler.
    local cuda="$prefix/lib/python3.12/site-packages/nvidia/cu13" lib
    [[ -e "$cuda/lib64" ]] || ln -s lib "$cuda/lib64"
    for lib in "$cuda"/lib/lib*.so.[0-9]*; do
        [[ -e "${lib%%.so.*}.so" ]] || ln -s "${lib##*/}" "${lib%%.so.*}.so"
    done

    # Share the model choice and revision with both evaluation entry points.
    read -r repo revision checksum < <("$python" - "$project/asyncrua/defaults.json" <<'PYTHON'
import json
import sys
from pathlib import Path

policy = json.loads(Path(sys.argv[1]).read_text())["policy"]
print(policy["checkpoint"], policy.get("revision", "main"), policy.get("weights_sha256", ""))
PYTHON
    )
    model="$WORK_DIR/models/${repo##*/}"
    download "$repo" --local-dir "$model" --revision "$revision"
    if [[ -n "$checksum" ]]; then
        echo "$checksum  $model/model.safetensors" | sha256sum -c -
    fi
}

install_simulator() {
    local benchmark=$1 repo revision prefix="$envs/$1" python="$envs/$1/bin/python"
    local -a extra=()
    case "$benchmark" in
        libero)
            repo=Lifelong-Robot-Learning/LIBERO
            revision=8f1084e3132a39270c3a13ebe37270a43ece2a01
            ;;
        libero_plus)
            repo=sylvestf/LIBERO-plus
            revision=4976dc30028e805ff8094b55501d532c48fec182
            extra=(Wand==0.7.2 scikit-image==0.25.2)
            ;;
        libero_pro)
            repo=Zxy-MLlab/LIBERO-PRO
            revision=eafdb809426b13153aa1e4c42d6601844217dfec
            ;;
        *)
            echo "Usage: bash setup.sh [model] [libero] [libero_plus] [libero_pro]" >&2
            exit 2
            ;;
    esac

    local src="$WORK_DIR/src/${repo##*/}"
    local package="$src/libero/libero"
    if [[ ! -d "$package" ]]; then
        mkdir -p "$src"
        curl -fLsS --retry 3 "https://github.com/$repo/archive/$revision.tar.gz" |
            tar -xz -C "$src" --strip-components=1
    fi
    if [[ ! -e "$envs/mesa/share/glvnd/egl_vendor.d/50_mesa.json" ]]; then
        micromamba create -y -p "$envs/mesa" -c conda-forge \
            mesalib=26.2.4 mesa-llvmpipe=26.2.4 libegl libgl libopengl
    fi
    [[ -x "$python" ]] || uv venv --python 3.10.22 "$prefix"
    uv pip install --python "$python" --torch-backend cpu \
        numpy==1.26.4 torch==2.13.0 robosuite==1.4.0 mujoco==3.2.3 bddl==1.0.1 \
        scipy==1.15.3 numba==0.68.0 opencv-python==4.11.0.86 gym==0.26.2 \
        imageio==2.38.0 imageio-ffmpeg==0.6.0 pillow==12.3.0 pyyaml==6.0.3 \
        matplotlib==3.10.9 termcolor future easydict cloudpickle "${extra[@]}"
    # Avoid a shared /tmp/robosuite.log on multi-user machines.
    sed -i 's/^FILE_LOGGING_LEVEL = "DEBUG"/FILE_LOGGING_LEVEL = None/' \
        "$prefix/lib/python3.10/site-packages/robosuite/macros.py"

    if [[ "$benchmark" == libero_plus ]]; then
        if [[ ! -d "$envs/imagemagick" ]]; then
            micromamba create -y -p "$envs/imagemagick" -c conda-forge imagemagick=7.1.2_31
        fi
        local assets="$WORK_DIR/cache/libero_plus"
        download Sylvest/LIBERO-plus assets.zip --repo-type dataset --local-dir "$assets" \
            --revision dd2bd61b7d9a6fef1abc52d606e983b41886a149
        echo "96764a4bfbdaea98d4411598caeab235458318fe0f549611b93d1a323027b3cf  $assets/assets.zip" | sha256sum -c -
        "$python" - "$assets/assets.zip" "$package/assets" <<'PY'
import shutil
import sys
import zipfile
from pathlib import Path

root = Path(sys.argv[2]).resolve()
with zipfile.ZipFile(sys.argv[1]) as archive:
    for item in archive.infolist():
        path = ("/" + item.filename).partition("/assets/")[2]
        if not path or item.is_dir():
            continue
        target = (root / path).resolve()
        target.relative_to(root)
        target.parent.mkdir(exist_ok=True, parents=True)
        with archive.open(item) as source, target.open("wb") as dest:
            shutil.copyfileobj(source, dest)
PY
    elif [[ "$benchmark" == libero_pro ]]; then
        download zhouxueyang/LIBERO-Pro --repo-type dataset --local-dir "$package" \
            --revision c86fc3b8293185a6f373677018ff3e37f8391602 \
            --include 'bddl_files/libero_*/*' --include 'init_files/libero_*/*'
    fi
    "$python" -B "$project/evaluate.py" --benchmark "$benchmark" --check-data
}

if [[ $# == 0 ]]; then
    set -- model libero
fi
bash "$project/third_party/fetch_sources.sh"
for target in "$@"; do
    if [[ "$target" == model ]]; then
        install_model
    else
        install_simulator "$target"
    fi
done
