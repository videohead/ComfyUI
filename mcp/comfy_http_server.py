from __future__ import annotations

import asyncio
import copy
import importlib.util
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError


COMFYUI_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
HTTP_TIMEOUT_SECONDS = 30.0
MAX_WAIT_SECONDS = 3600.0
DOWNLOAD_TIMEOUT_SECONDS = 1800.0
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
MODELS_ROOT = Path(os.environ.get("COMFYUI_MODELS_DIR", "/workspace/ComfyUI/models"))
TEMPLATES_ROOT = Path(
    os.environ.get("COMFYUI_TEMPLATES_DIR", "/workspace/ComfyUI/user/default/workflows")
)
TEMPLATE_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]+")
# ComfyUI-TemplateVars custom node pack, mounted read-only so previews use the
# exact substitution rules the node applies at execution time.
TEMPLATE_VARS_DIR = Path(
    os.environ.get("TEMPLATE_VARS_DIR")
    or next(
        (
            candidate
            for candidate in (
                "/opt/comfy-template-vars",
                "/workspace/ComfyUI/custom_nodes/ComfyUI-TemplateVars",
            )
            if os.path.isdir(candidate)
        ),
        "/opt/comfy-template-vars",
    )
)
TEMPLATE_VARIABLE_CLASS = "TemplateVariable"
PLACEHOLDER_STYLES = ("{name}", "{{name}}", "$(name)", "$name")
MISSING_MODES = ("keep", "empty", "error")
MODEL_FILE_SUFFIXES = (
    ".safetensors",
    ".ckpt",
    ".pt",
    ".pth",
    ".bin",
    ".gguf",
    ".sft",
)

# Keyword -> models/ sub-directory, mirroring StoryOS's Comfy_Manifest::MODEL_FIELDS
# so a downloaded file lands where the matching loader node expects it.
MODEL_FOLDER_HINTS = (
    ("vae", "vae"),
    ("lora", "loras"),
    ("controlnet", "controlnet"),
    ("control_net", "controlnet"),
    ("clip_vision", "clip_vision"),
    ("clip", "text_encoders"),
    ("gligen", "gligen"),
    ("upscale", "upscale_models"),
    ("style_model", "style_models"),
    ("unet", "diffusion_models"),
    ("diffusion_model", "diffusion_models"),
)
DEFAULT_MODEL_FOLDER = "checkpoints"

mcp = MCPServer(
    "comfyui-http",
    instructions=(
        "Discover workflows with list_templates and get_template, submit "
        "API-format ComfyUI workflows with submit_workflow, then use "
        "wait_for_result or get_history with the returned prompt_id. Use "
        "download_models to fetch missing checkpoint/model files into ComfyUI's "
        "models directory. Use list_nodes and get_node_info to discover "
        "installed node classes and their inputs. Templates built with "
        "ComfyUI-TemplateVars expose {variable} placeholders: get_template "
        "lists them under requirements.template_variables, "
        "render_template_text previews a rendered prompt, and "
        "submit_workflow(template_variables={...}) fills TemplateVariable "
        "nodes by name before queueing."
    ),
)


def _request_json(
    method: str, path: str, payload: dict[str, Any] | None = None
) -> Any:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = Request(
        f"{COMFYUI_URL}{path}",
        data=body,
        method=method,
        headers={"Content-Type": "application/json"} if body is not None else {},
    )

    try:
        with urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
            return json.load(response)
    except HTTPError as exc:
        response_body = exc.read().decode("utf-8", errors="replace")
        try:
            detail: Any = json.loads(response_body)
        except json.JSONDecodeError:
            detail = response_body
        raise RuntimeError(
            f"ComfyUI {method} {path} failed with HTTP {exc.code}: {detail}"
        ) from exc
    except URLError as exc:
        raise RuntimeError(f"Cannot reach ComfyUI at {COMFYUI_URL}: {exc.reason}") from exc


def _history(prompt_id: str) -> dict[str, Any] | None:
    history = _request_json("GET", f"/history/{quote(prompt_id, safe='')}")
    if not isinstance(history, dict):
        raise RuntimeError("ComfyUI returned an invalid history response")
    entry = history.get(prompt_id)
    return entry if isinstance(entry, dict) else None


def _template_variable_nodes(workflow: Any) -> list[dict[str, Any]]:
    """Return the TemplateVariable nodes of an API- or UI-format workflow."""
    found: list[dict[str, Any]] = []
    workflow_format = _workflow_format(workflow)
    if workflow_format == "api":
        for node_id, node in workflow.items():
            if isinstance(node, dict) and node.get("class_type") == TEMPLATE_VARIABLE_CLASS:
                inputs = node.get("inputs") or {}
                found.append({
                    "node_id": str(node_id),
                    "name": str(inputs.get("name", "")).strip(),
                    "value": inputs.get("value", ""),
                })
    elif workflow_format == "ui":
        for node in workflow.get("nodes", []):
            if isinstance(node, dict) and node.get("type") == TEMPLATE_VARIABLE_CLASS:
                widgets = node.get("widgets_values") or []
                found.append({
                    "node_id": str(node.get("id")),
                    "name": str(widgets[0]).strip() if len(widgets) > 0 else "",
                    "value": widgets[1] if len(widgets) > 1 else "",
                })
    return found


def _apply_template_variables(
    workflow: dict[str, Any], variables: dict[str, Any]
) -> dict[str, Any]:
    if _workflow_format(workflow) != "api":
        raise ToolError("template_variables can only be applied to API-format workflows")

    workflow = copy.deepcopy(workflow)
    nodes = _template_variable_nodes(workflow)
    available = sorted({node["name"] for node in nodes})
    unknown = sorted(set(variables) - set(available))
    if unknown:
        raise ToolError(
            f"Unknown template variable(s) {unknown}; this workflow's "
            f"TemplateVariable nodes define {available}"
        )

    for node in nodes:
        if node["name"] in variables:
            value = variables[node["name"]]
            workflow[node["node_id"]]["inputs"]["value"] = "" if value is None else str(value)
    return workflow


@mcp.tool()
async def submit_workflow(
    workflow: dict[str, Any],
    client_id: str | None = None,
    template_variables: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Submit an API-format workflow graph to ComfyUI's POST /prompt endpoint.

    template_variables optionally overrides the value of each TemplateVariable
    node (ComfyUI-TemplateVars) whose name matches a key, e.g.
    {"subject": "a red fox"}. Unknown names are rejected."""
    if template_variables:
        workflow = _apply_template_variables(workflow, template_variables)
    payload: dict[str, Any] = {"prompt": workflow}
    if client_id:
        payload["client_id"] = client_id

    result = await asyncio.to_thread(_request_json, "POST", "/prompt", payload)
    if not isinstance(result, dict) or not isinstance(result.get("prompt_id"), str):
        raise RuntimeError(f"ComfyUI returned an invalid prompt response: {result!r}")
    return result


@mcp.tool()
async def get_history(prompt_id: str) -> dict[str, Any]:
    """Read one prompt's current /history result without waiting."""
    entry = await asyncio.to_thread(_history, prompt_id)
    return {"prompt_id": prompt_id, "found": entry is not None, "result": entry}


def _workflow_format(workflow: Any) -> str:
    if isinstance(workflow, dict):
        if isinstance(workflow.get("nodes"), list):
            return "ui"
        if any(isinstance(node, dict) and "class_type" in node for node in workflow.values()):
            return "api"
    return "unknown"


def _walk_strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _walk_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_strings(item)


def _node_class_types(workflow: Any, workflow_format: str) -> list[str]:
    classes: set[str] = set()
    if workflow_format == "api" and isinstance(workflow, dict):
        for node in workflow.values():
            if isinstance(node, dict) and isinstance(node.get("class_type"), str):
                classes.add(node["class_type"])
    elif workflow_format == "ui" and isinstance(workflow, dict):
        for node in workflow.get("nodes", []):
            if isinstance(node, dict) and isinstance(node.get("type"), str):
                classes.add(node["type"])
    return sorted(classes)


def _installed_model_path(filename: str) -> str | None:
    if not MODELS_ROOT.is_dir():
        return None
    for candidate in MODELS_ROOT.rglob(filename):
        if candidate.is_file():
            return str(candidate)
    return None


def _referenced_models(workflow: Any) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for text in _walk_strings(workflow):
        if not text.lower().endswith(MODEL_FILE_SUFFIXES):
            continue
        reference = text.replace("\\", "/")
        filename = os.path.basename(reference)
        if not filename or filename in seen:
            continue
        installed = _installed_model_path(filename)
        seen[filename] = {
            "reference": reference,
            "filename": filename,
            "expected_folder": _folder_for_filename(filename),
            "installed": installed is not None,
            "path": installed,
        }
    return [seen[key] for key in sorted(seen)]


def _template_files() -> list[Path]:
    if not TEMPLATES_ROOT.is_dir():
        return []
    return sorted(path for path in TEMPLATES_ROOT.glob("*.json") if path.is_file())


def _read_template(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _list_templates() -> dict[str, Any]:
    templates: list[dict[str, Any]] = []
    for path in _template_files():
        entry: dict[str, Any] = {
            "id": path.stem,
            "name": path.stem.replace("-", " ").replace("_", " "),
            "path": str(path),
            "bytes": path.stat().st_size,
            "modified": int(path.stat().st_mtime),
        }
        try:
            workflow = _read_template(path)
        except (OSError, json.JSONDecodeError) as exc:
            entry["format"] = "invalid"
            entry["error"] = str(exc)
        else:
            entry["format"] = _workflow_format(workflow)
            entry["node_count"] = (
                len(workflow.get("nodes", []))
                if entry["format"] == "ui"
                else len(workflow)
                if isinstance(workflow, dict)
                else 0
            )
        templates.append(entry)
    return {"root": str(TEMPLATES_ROOT), "templates": templates}


def _get_template(template_id: str) -> dict[str, Any]:
    if not TEMPLATE_ID_PATTERN.fullmatch(template_id) or template_id in (".", ".."):
        raise ValueError(f"Invalid template id: {template_id!r}")

    path = TEMPLATES_ROOT / f"{template_id}.json"
    if not path.is_file():
        raise RuntimeError(f"Template {template_id!r} was not found in {TEMPLATES_ROOT}")

    workflow = _read_template(path)
    workflow_format = _workflow_format(workflow)
    models = _referenced_models(workflow)
    return {
        "id": template_id,
        "name": template_id.replace("-", " ").replace("_", " "),
        "path": str(path),
        "format": workflow_format,
        "workflow": workflow,
        "requirements": {
            "node_classes": _node_class_types(workflow, workflow_format),
            "models": models,
            "missing_models": [m["filename"] for m in models if not m["installed"]],
            "template_variables": _template_variable_nodes(workflow),
        },
    }


@mcp.tool()
async def list_templates() -> dict[str, Any]:
    """List the workflow templates available to this ComfyUI installation."""
    return await asyncio.to_thread(_list_templates)


@mcp.tool()
async def get_template(template_id: str) -> dict[str, Any]:
    """Return one template's workflow graph plus its node and model requirements.

    requirements.template_variables lists the TemplateVariable nodes (name and
    current value) that submit_workflow(template_variables=...) can override."""
    return await asyncio.to_thread(_get_template, template_id)


def _summarize_node(node_class: str, info: dict[str, Any]) -> dict[str, Any]:
    inputs = info.get("input") or {}
    return {
        "node_class": node_class,
        "display_name": info.get("display_name"),
        "category": info.get("category"),
        "description": info.get("description"),
        "inputs": {
            "required": inputs.get("required") or {},
            "optional": inputs.get("optional") or {},
        },
        "outputs": [
            {"type": output_type, "name": name}
            for output_type, name in zip(
                info.get("output") or [],
                info.get("output_name") or info.get("output") or [],
            )
        ],
        "output_node": bool(info.get("output_node")),
    }


@mcp.tool()
async def list_nodes(category: str | None = None) -> dict[str, Any]:
    """List node classes installed in ComfyUI (built-in and custom nodes).

    category optionally filters by a case-insensitive category prefix, e.g.
    "Template Vars"."""
    object_info = await asyncio.to_thread(_request_json, "GET", "/object_info")
    if not isinstance(object_info, dict):
        raise RuntimeError("ComfyUI returned an invalid /object_info response")

    prefix = category.lower() if category else None
    nodes = [
        {
            "node_class": node_class,
            "display_name": info.get("display_name"),
            "category": info.get("category"),
        }
        for node_class, info in sorted(object_info.items())
        if isinstance(info, dict)
        and (prefix is None or str(info.get("category", "")).lower().startswith(prefix))
    ]
    return {"count": len(nodes), "nodes": nodes}


@mcp.tool()
async def get_node_info(node_class: str) -> dict[str, Any]:
    """Return one node class's inputs (with types/defaults/options) and outputs."""
    if not re.fullmatch(r"[A-Za-z0-9_.+ -]+", node_class):
        raise ToolError(f"Invalid node class name: {node_class!r}")

    result = await asyncio.to_thread(
        _request_json, "GET", f"/object_info/{quote(node_class, safe='')}"
    )
    info = result.get(node_class) if isinstance(result, dict) else None
    if not isinstance(info, dict):
        raise ToolError(f"Node class {node_class!r} is not installed in ComfyUI")
    return _summarize_node(node_class, info)


_template_vars_core: Any = None


def _load_template_vars_core() -> Any:
    global _template_vars_core
    if _template_vars_core is None:
        core_path = TEMPLATE_VARS_DIR / "core.py"
        if not core_path.is_file():
            raise ToolError(
                f"ComfyUI-TemplateVars core.py not found at {core_path}; "
                "mount custom_nodes/ComfyUI-TemplateVars at TEMPLATE_VARS_DIR"
            )
        spec = importlib.util.spec_from_file_location("comfy_template_vars_core", core_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _template_vars_core = module
    return _template_vars_core


def _render_template_text(
    template: str,
    variables: dict[str, Any],
    placeholder_style: str,
    missing: str,
) -> dict[str, Any]:
    if placeholder_style not in PLACEHOLDER_STYLES:
        raise ToolError(f"placeholder_style must be one of {list(PLACEHOLDER_STYLES)}")
    if missing not in MISSING_MODES:
        raise ToolError(f"missing must be one of {list(MISSING_MODES)}")

    core = _load_template_vars_core()
    try:
        cleaned = core.merge_vars(
            [core.make_variable(name, value) for name, value in (variables or {}).items()]
        )
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    pattern = core.pattern_for_style(placeholder_style)
    placeholders: list[str] = []
    unresolved: list[str] = []
    for match in pattern.finditer(template or ""):
        name = match.group(1).strip()
        if name not in placeholders:
            placeholders.append(name)
        has_default = len(match.groups()) > 1 and match.group(2) is not None
        if name not in cleaned and not has_default and name not in unresolved:
            unresolved.append(name)

    try:
        rendered = core.replace_template(template, cleaned, placeholder_style, missing)
    except KeyError as exc:
        raise ToolError(str(exc).strip("'\"")) from exc
    return {
        "text": rendered,
        "placeholders": placeholders,
        "unresolved": unresolved,
        "variables": cleaned,
    }


@mcp.tool()
async def render_template_text(
    template: str,
    variables: dict[str, str] | None = None,
    placeholder_style: str = "{name}",
    missing: str = "keep",
) -> dict[str, Any]:
    """Preview a ComfyUI-TemplateVars prompt without queueing a workflow.

    Uses the node pack's own substitution rules: placeholder_style is one of
    "{name}", "{{name}}", "$(name)", "$name"; bracketed styles support
    defaults such as {name|fallback} or $(name:fallback). missing is "keep",
    "empty", or "error". Returns the rendered text plus the placeholders found
    and any left unresolved."""
    return await asyncio.to_thread(
        _render_template_text, template, variables or {}, placeholder_style, missing
    )


def _folder_for_filename(filename: str) -> str:
    lowered = filename.lower()
    for keyword, folder in MODEL_FOLDER_HINTS:
        if keyword in lowered:
            return folder
    return DEFAULT_MODEL_FOLDER


def _filename_from_url(url: str) -> str:
    name = os.path.basename(urlparse(url).path)
    if not name:
        raise RuntimeError(f"Cannot determine a filename from URL: {url}")
    return name


def _download_one(url: str) -> dict[str, Any]:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise RuntimeError(f"Refusing non-http(s) URL: {url}")

    filename = _filename_from_url(url)
    if not re.fullmatch(r"[A-Za-z0-9._-]+", filename):
        raise RuntimeError(f"Refusing unsafe filename derived from URL: {filename!r}")

    folder = _folder_for_filename(filename)
    destination_dir = MODELS_ROOT / folder
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / filename

    tmp_path = destination.with_suffix(destination.suffix + ".part")
    resume_from = tmp_path.stat().st_size if tmp_path.exists() else 0
    headers = {"User-Agent": "storyos-comfyui-mcp/1.0"}
    if resume_from:
        headers["Range"] = f"bytes={resume_from}-"

    request = Request(url, headers=headers)
    with urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        resumed = resume_from > 0 and response.status == 206
        expected_size = response.headers.get("Content-Length")
        expected_size = int(expected_size) if expected_size and expected_size.isdigit() else None
        if resumed:
            content_range = response.headers.get("Content-Range", "")
            match = re.search(r"/([0-9]+)$", content_range)
            expected_size = int(match.group(1)) if match else (
                expected_size + resume_from if expected_size is not None else None
            )

        if expected_size is not None and destination.exists() and destination.stat().st_size == expected_size:
            return {
                "url": url,
                "filename": filename,
                "folder": folder,
                "path": str(destination),
                "status": "already_installed",
                "bytes": expected_size,
            }

        written = resume_from if resumed else 0
        with open(tmp_path, "ab" if resumed else "wb") as handle:
            while True:
                chunk = response.read(DOWNLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                handle.write(chunk)
                written += len(chunk)
        tmp_path.replace(destination)

    return {
        "url": url,
        "filename": filename,
        "folder": folder,
        "path": str(destination),
        "status": "downloaded",
        "bytes": written,
    }


@mcp.tool()
async def download_models(urls: list[str]) -> dict[str, Any]:
    """Download model files by URL into the matching models/<folder> ComfyUI's
    loader nodes expect, inferring the folder from each filename. Skips a file
    that already exists locally with a matching size."""
    if not urls:
        raise ValueError("urls must contain at least one download URL")

    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for url in urls:
        try:
            results.append(await asyncio.to_thread(_download_one, url))
        except Exception as exc:  # noqa: BLE001 - report per-file failures, keep going
            errors.append({"url": url, "error": str(exc)})

    return {"installed": results, "errors": errors, "ok": not errors}


@mcp.tool()
async def wait_for_result(
    prompt_id: str,
    timeout_seconds: float = 300.0,
    poll_interval_seconds: float = 2.0,
) -> dict[str, Any]:
    """Poll /history until a prompt completes or fails, returning its full result."""
    if not 0.0 < timeout_seconds <= MAX_WAIT_SECONDS:
        raise ValueError(f"timeout_seconds must be between 0 and {MAX_WAIT_SECONDS}")
    if not 0.1 <= poll_interval_seconds <= 30.0:
        raise ValueError("poll_interval_seconds must be between 0.1 and 30")

    deadline = time.monotonic() + timeout_seconds
    while True:
        entry = await asyncio.to_thread(_history, prompt_id)
        if entry is not None:
            return {"prompt_id": prompt_id, "result": entry}

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Prompt {prompt_id!r} did not appear in history within "
                f"{timeout_seconds} seconds"
            )
        await asyncio.sleep(min(poll_interval_seconds, remaining))


if __name__ == "__main__":
    transport = os.environ.get("MCP_TRANSPORT", "stdio")
    if transport == "streamable-http":
        mcp.run(
            transport="streamable-http",
            host=os.environ.get("MCP_HTTP_HOST", "0.0.0.0"),
            port=int(os.environ.get("MCP_HTTP_PORT", "9000")),
            streamable_http_path=os.environ.get("MCP_HTTP_PATH", "/mcp"),
        )
    else:
        mcp.run(transport="stdio")