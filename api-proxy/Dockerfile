# Minimal image for comfy-api-proxy: the Comfy API v2 in front of the local
# ComfyUI (https://docs.comfy.org/api-reference/v2/overview). Kept separate from
# the CUDA-heavy ComfyUI image so this rebuilds in seconds.
FROM python:3.11-slim

RUN pip install --no-cache-dir comfy-api-proxy

EXPOSE 8189

# --comfyui-base-dir shares the ComfyUI filesystem so model-directory asset
# placement works; the proxy never needs the GPU.
CMD ["comfy-api-proxy", "run", \
     "--comfyui", "http://comfyui:8188", \
     "--host", "0.0.0.0", \
     "--port", "8189", \
     "--comfyui-base-dir", "/workspace/ComfyUI", \
     "--state-dir", "/workspace/ComfyUI/proxy-state"]
