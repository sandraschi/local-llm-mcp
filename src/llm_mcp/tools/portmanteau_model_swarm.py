"""P2P Model Distribution (Model Swarm) Portmanteau tool for Local LLM MCP server.

Consolidates checksum-verified peer-to-peer open-weight model distribution
operations (BitTorrent + HTTPS web-seed fallback into the Hugging Face cache)
into a single enterprise-friendly portmanteau interface backed by the ``pf`` CLI.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from typing import Annotated, Any, Literal

from pydantic import Field

from llm_mcp.utils.logging import get_logger

logger = get_logger(__name__)

ModelSwarmOperation = Literal[
    "status",
    "index_info",
    "index_sync",
    "download",
    "seed",
    "resolve",
    "find_model",
    "dedupe",
]

VALID_OPERATIONS: tuple[str, ...] = (
    "status",
    "index_info",
    "index_sync",
    "download",
    "seed",
    "resolve",
    "find_model",
    "dedupe",
)

INSTALL_RECOVERY_OPTIONS: list[str] = [
    "Install via uv: `uv tool install -p 3.13 pirateface`",
    "Or run one-off via uvx: `uvx -p 3.13 --from pirateface pf --version`",
    "Ensure `%USERPROFILE%\\.local\\bin` (Windows) or `~/.local/bin` (POSIX) is on PATH",
]

try:
    from fastmcp import FastMCP

    FASTMCP_AVAILABLE = True
except ImportError:
    logger.error("FastMCP not available - portmanteau tools require FastMCP >= 3.0")
    FASTMCP_AVAILABLE = False


def _find_pf_binary() -> str | None:
    """Locate the ``pf`` CLI binary on PATH or standard uv tool directories."""
    in_path = shutil.which("pf")
    if in_path:
        return in_path

    home = os.path.expanduser("~")
    candidates = [
        os.path.join(home, ".local", "bin", "pf.exe"),
        os.path.join(home, ".local", "bin", "pf"),
    ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return None


async def _run_pf(
    args: list[str],
    timeout: int = 60,
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute ``pf <args>`` via async subprocess and return a structured result."""
    binary = _find_pf_binary()
    if binary is None:
        return {
            "ok": False,
            "error": "pf CLI not found on PATH or in ~/.local/bin",
            "error_type": "cli_not_found",
            "recovery_options": INSTALL_RECOVERY_OPTIONS,
        }

    cmd = [binary, *args]
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(),
            timeout=timeout,
        )
        stdout = stdout_bytes.decode("utf-8", errors="replace").strip()
        stderr = stderr_bytes.decode("utf-8", errors="replace").strip()
        return {
            "ok": proc.returncode == 0,
            "exit_code": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "binary": binary,
            "command": cmd,
        }
    except TimeoutError:
        return {
            "ok": False,
            "error": f"pf command timed out after {timeout}s",
            "error_type": "timeout",
            "binary": binary,
            "command": cmd,
        }
    except FileNotFoundError:
        return {
            "ok": False,
            "error": "pf binary not found when launching subprocess",
            "error_type": "binary_missing",
            "recovery_options": INSTALL_RECOVERY_OPTIONS,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "error_type": "subprocess_error",
            "binary": binary,
        }


def _failure_response(
    operation: str,
    run_result: dict[str, Any],
    fallback_message: str,
) -> dict[str, Any]:
    """Format a uniform failure dictionary from a subprocess result."""
    err_text = (
        run_result.get("error")
        or run_result.get("stderr")
        or run_result.get("stdout")
        or fallback_message
    )
    response: dict[str, Any] = {
        "success": False,
        "operation": operation,
        "error": err_text,
        "error_type": run_result.get("error_type", "cli_error"),
        "message": fallback_message,
    }
    if "exit_code" in run_result:
        response["exit_code"] = run_result["exit_code"]
    if run_result.get("recovery_options"):
        response["recovery_options"] = run_result["recovery_options"]
    return response


async def llm_model_swarm(
    operation: Annotated[
        ModelSwarmOperation,
        Field(
            description=(
                "Operation to perform: status, index_info, index_sync, download, "
                "seed, resolve, find_model, or dedupe."
            )
        ),
    ],
    repo_id: Annotated[
        str | None,
        Field(
            description=(
                "Hugging Face repository ID (org/model), magnet:? URI, or bare infohash. "
                "Required for download and resolve; optional for seed."
            )
        ),
    ] = None,
    revision: Annotated[
        str | None,
        Field(description="Optional repository revision/commit for download or seed."),
    ] = None,
    local_dir: Annotated[
        str | None,
        Field(
            description=(
                "Target folder for download (--local-dir) or source folder for seed. "
                "Defaults to the standard Hugging Face cache."
            )
        ),
    ] = None,
    file_path: Annotated[
        str | None,
        Field(description="Local model file path to hash and identify. Required for find_model."),
    ] = None,
    cache_dir: Annotated[
        str | None,
        Field(description="Hugging Face cache root override for dedupe (--cache)."),
    ] = None,
    hf_first: Annotated[
        bool,
        Field(
            description=(
                "For download: fetch from Hugging Face first and fall back to the P2P swarm "
                "only on failure. Default False (swarm-first with HF web-seed fallback)."
            )
        ),
    ] = False,
    from_cache: Annotated[
        bool,
        Field(
            description="For seed: seed already-listed torrents from Hugging Face/Ollama cache."
        ),
    ] = False,
    update_per_file: Annotated[
        bool,
        Field(description="For seed: add per-file swarms for models already seeding."),
    ] = False,
    apply: Annotated[
        bool,
        Field(
            description=(
                "For dedupe: hardlink duplicate blobs onto the shared store. "
                "Default False (dry-run). Requires confirm=True when apply=True."
            )
        ),
    ] = False,
    confirm: Annotated[
        bool,
        Field(
            description=(
                "Explicit confirmation required for mutating/non-interactive actions "
                "(dedupe with apply=True, or seed with -y)."
            )
        ),
    ] = False,
    timeout: Annotated[
        int | None,
        Field(
            description=(
                "Optional subprocess timeout in seconds (10-3600). "
                "Defaults to 60s for metadata ops and 600s for transfer ops."
            )
        ),
    ] = None,
) -> dict[str, Any]:
    """P2P open-weight model distribution and cache management tool.

    [RATIONALE]
    Consolidates peer-to-peer open-weight model distribution (BitTorrent swarm with
    HTTPS Hugging Face web-seed fallback and SHA-256 verification) into one portmanteau
    tool so agents can check index health, pull resilient open-weight models into the
    Hugging Face cache, resolve DHT pointers, identify local weight files by SHA-256,
    and deduplicate cache blobs without tool explosion.

    Operations:
    - status: Check CLI version, binary path, and local index cache state.
    - index_info: Show the currently cached magnet index build.
    - index_sync: Mirror the magnet index shards into local cache for offline fallback.
    - download: Pull a repo_id or magnet into the HF cache or local_dir.
    - seed: Seed a listed model or cache files (requires confirm=True).
    - resolve: Resolve BEP-44 DHT magnet pointers for a repo_id.
    - find_model: Hash a local file and list matching open-weight repositories.
    - dedupe: Report (default dry-run) or hardlink (apply=True, confirm=True) duplicate HF blobs.

    ## Return Format
    Returns a dictionary with ``success`` (bool), ``operation`` (str), ``message`` (str),
    and operation-specific fields (``version``, ``binary``, ``index_cached``, ``stdout``,
    ``stderr``, ``exit_code``). On failure returns ``error``, ``error_type``, and optional
    ``recovery_options``.

    ## Examples
    ```python
    await llm_model_swarm(operation="status")
    await llm_model_swarm(operation="index_sync")
    await llm_model_swarm(operation="download", repo_id="Qwen/Qwen4-35B-A3B", hf_first=False)
    await llm_model_swarm(operation="dedupe")
    ```

    ## Notes
    - Requires the ``pf`` CLI (`uv tool install -p 3.13 pirateface`).
    - ``dedupe`` defaults to dry-run; passing ``apply=True`` requires ``confirm=True``.
    - ``seed`` requires ``confirm=True`` to run non-interactively.
    """
    if timeout is not None and not (10 <= timeout <= 3600):
        return {
            "success": False,
            "operation": operation,
            "error": "timeout must be between 10 and 3600 seconds",
            "error_type": "validation",
            "message": "Invalid timeout value.",
        }

    try:
        if operation == "status":
            ver_res = await _run_pf(["--version"], timeout=timeout or 30)
            if not ver_res["ok"]:
                return _failure_response(
                    operation,
                    ver_res,
                    "Model swarm CLI (pf) is not installed or failed to run.",
                )
            idx_res = await _run_pf(["index"], timeout=timeout or 30)
            idx_text = idx_res.get("stdout") or idx_res.get("stderr") or ""
            index_cached = bool(idx_res["ok"])
            version = ver_res.get("stdout", "").strip()
            msg = f"Model swarm CLI ready ({version}); index {'cached' if index_cached else 'not cached yet'}."
            return {
                "success": True,
                "operation": operation,
                "message": msg,
                "version": version,
                "binary": ver_res.get("binary"),
                "index_cached": index_cached,
                "index_summary": idx_text,
            }

        if operation == "index_info":
            res = await _run_pf(["index"], timeout=timeout or 60)
            if not res["ok"]:
                text = res.get("stdout") or res.get("stderr") or ""
                if "no cached index" in text.lower():
                    return {
                        "success": True,
                        "operation": operation,
                        "index_cached": False,
                        "message": "No cached magnet index yet. Run operation='index_sync' to mirror it.",
                        "stdout": text,
                    }
                return _failure_response(operation, res, "Failed to inspect magnet index.")
            return {
                "success": True,
                "operation": operation,
                "index_cached": True,
                "message": "Loaded cached magnet index metadata.",
                "stdout": res.get("stdout", ""),
            }

        if operation == "index_sync":
            res = await _run_pf(["index", "--sync"], timeout=timeout or 300)
            if not res["ok"]:
                return _failure_response(operation, res, "Failed to sync magnet index shards.")
            return {
                "success": True,
                "operation": operation,
                "message": "Synchronized magnet index shards into local cache.",
                "stdout": res.get("stdout", ""),
                "stderr": res.get("stderr", ""),
            }

        if operation == "download":
            if not repo_id or not repo_id.strip():
                return {
                    "success": False,
                    "operation": operation,
                    "error": "repo_id is required for download (org/model, magnet:? URI, or infohash)",
                    "error_type": "validation",
                    "message": "Missing repo_id for download.",
                }
            args = ["download"]
            if revision:
                args.extend(["--revision", revision])
            if local_dir:
                args.extend(["--local-dir", local_dir])
            if hf_first:
                args.append("--hf-first")
            args.append(repo_id.strip())

            res = await _run_pf(args, timeout=timeout or 600)
            if not res["ok"]:
                return _failure_response(operation, res, f"Failed to download {repo_id}.")
            return {
                "success": True,
                "operation": operation,
                "repo_id": repo_id.strip(),
                "hf_first": hf_first,
                "local_dir": local_dir,
                "message": f"Downloaded {repo_id.strip()} via model swarm.",
                "stdout": res.get("stdout", ""),
                "stderr": res.get("stderr", ""),
            }

        if operation == "seed":
            if not confirm:
                return {
                    "success": False,
                    "operation": operation,
                    "error": "seed modifies torrent client state and requires confirm=True",
                    "error_type": "confirmation_required",
                    "message": "Set confirm=True to run seed non-interactively.",
                    "recovery_options": [
                        "Re-run with confirm=True after verifying the target repo_id or cache flags."
                    ],
                }
            if not repo_id and not from_cache and not update_per_file:
                return {
                    "success": False,
                    "operation": operation,
                    "error": "Provide repo_id, from_cache=True, or update_per_file=True for seed",
                    "error_type": "validation",
                    "message": "No seed target specified.",
                }
            args = ["seed", "-y"]
            if revision:
                args.extend(["--revision", revision])
            if from_cache:
                args.append("--from-cache")
            if update_per_file:
                args.append("--update-per-file")
            if repo_id:
                args.append(repo_id.strip())
            if local_dir:
                args.append(local_dir)

            res = await _run_pf(args, timeout=timeout or 600)
            if not res["ok"]:
                return _failure_response(operation, res, "Model swarm seed operation failed.")
            return {
                "success": True,
                "operation": operation,
                "repo_id": repo_id,
                "message": "Completed model swarm seed operation.",
                "stdout": res.get("stdout", ""),
                "stderr": res.get("stderr", ""),
            }

        if operation == "resolve":
            if not repo_id or not repo_id.strip():
                return {
                    "success": False,
                    "operation": operation,
                    "error": "repo_id is required for resolve",
                    "error_type": "validation",
                    "message": "Missing repo_id for DHT magnet resolution.",
                }
            res = await _run_pf(["keep", "resolve", repo_id.strip()], timeout=timeout or 60)
            if not res["ok"]:
                return _failure_response(operation, res, f"Failed to resolve DHT magnet for {repo_id}.")
            magnets = [
                line.strip()
                for line in res.get("stdout", "").splitlines()
                if line.strip().startswith("magnet:")
            ]
            return {
                "success": True,
                "operation": operation,
                "repo_id": repo_id.strip(),
                "magnets": magnets,
                "magnet_count": len(magnets),
                "message": f"Resolved {len(magnets)} DHT magnet pointer(s) for {repo_id.strip()}.",
                "stdout": res.get("stdout", ""),
            }

        if operation == "find_model":
            if not file_path or not file_path.strip():
                return {
                    "success": False,
                    "operation": operation,
                    "error": "file_path is required for find_model",
                    "error_type": "validation",
                    "message": "Missing file_path for SHA-256 model lookup.",
                }
            res = await _run_pf(["find-model", file_path.strip()], timeout=timeout or 120)
            if not res["ok"]:
                return _failure_response(operation, res, f"Failed to identify model file {file_path}.")
            return {
                "success": True,
                "operation": operation,
                "file_path": file_path.strip(),
                "message": f"Completed SHA-256 lookup for {file_path.strip()}.",
                "stdout": res.get("stdout", ""),
            }

        if operation == "dedupe":
            if apply and not confirm:
                return {
                    "success": False,
                    "operation": operation,
                    "error": "dedupe with apply=True mutates cache hardlinks and requires confirm=True",
                    "error_type": "confirmation_required",
                    "message": "Run with apply=False first for dry-run, or pass confirm=True with apply=True.",
                }
            args = ["dedupe"]
            if apply:
                args.append("--apply")
            if cache_dir:
                args.extend(["--cache", cache_dir])

            res = await _run_pf(args, timeout=timeout or 180)
            if not res["ok"]:
                return _failure_response(operation, res, "Hugging Face cache deduplication failed.")
            mode = "applied hardlinks" if apply else "dry-run scan"
            return {
                "success": True,
                "operation": operation,
                "applied": apply,
                "message": f"Completed Hugging Face cache deduplication ({mode}).",
                "stdout": res.get("stdout", ""),
            }

        return {
            "success": False,
            "operation": str(operation),
            "error": f"Unknown operation: {operation}",
            "error_type": "validation",
            "available_operations": list(VALID_OPERATIONS),
            "message": f"Unsupported operation '{operation}'.",
        }

    except Exception as exc:
        logger.error("Error in llm_model_swarm operation %s: %s", operation, exc, exc_info=True)
        return {
            "success": False,
            "operation": str(operation),
            "error": f"Operation failed: {exc!s}",
            "error_type": "internal_error",
            "message": f"Unexpected error during {operation}.",
        }


def register_llm_model_swarm_tools(mcp: Any) -> Any:
    """Register the P2P Model Swarm portmanteau tool with the MCP server."""
    if not FASTMCP_AVAILABLE:
        logger.error("Cannot register Model Swarm tool - FastMCP not available")
        return mcp

    @mcp.tool(
        name="llm_model_swarm",
        annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False},
    )
    async def llm_model_swarm_tool(
        operation: Annotated[
            ModelSwarmOperation,
            Field(
                description=(
                    "Operation: status, index_info, index_sync, download, "
                    "seed, resolve, find_model, or dedupe."
                )
            ),
        ],
        repo_id: Annotated[
            str | None,
            Field(description="HF repo ID (org/model), magnet:? URI, or infohash."),
        ] = None,
        revision: Annotated[
            str | None,
            Field(description="Optional repository revision/commit."),
        ] = None,
        local_dir: Annotated[
            str | None,
            Field(description="Optional local folder for download or seed."),
        ] = None,
        file_path: Annotated[
            str | None,
            Field(description="Local file path for find_model SHA-256 lookup."),
        ] = None,
        cache_dir: Annotated[
            str | None,
            Field(description="HF cache directory override for dedupe."),
        ] = None,
        hf_first: Annotated[
            bool,
            Field(description="Prefer Hugging Face before P2P swarm fallback on download."),
        ] = False,
        from_cache: Annotated[
            bool,
            Field(description="Seed already-listed models from local HF/Ollama cache."),
        ] = False,
        update_per_file: Annotated[
            bool,
            Field(description="Add per-file swarms for already-seeding models."),
        ] = False,
        apply: Annotated[
            bool,
            Field(description="Hardlink duplicates in dedupe (requires confirm=True)."),
        ] = False,
        confirm: Annotated[
            bool,
            Field(description="Explicit confirmation for mutating actions (seed, dedupe --apply)."),
        ] = False,
        timeout: Annotated[
            int | None,
            Field(description="Optional timeout in seconds (10-3600)."),
        ] = None,
    ) -> dict[str, Any]:
        """P2P open-weight model distribution and cache management (BitTorrent + HF web-seed).

        [RATIONALE]
        Consolidates resilient P2P open-weight model operations into a single portmanteau
        tool backed by the ``pf`` CLI: status, index_info, index_sync, download, seed,
        resolve (BEP-44 DHT), find_model (SHA-256), and dedupe (HF cache hardlinks).
        """
        return await llm_model_swarm(
            operation=operation,
            repo_id=repo_id,
            revision=revision,
            local_dir=local_dir,
            file_path=file_path,
            cache_dir=cache_dir,
            hf_first=hf_first,
            from_cache=from_cache,
            update_per_file=update_per_file,
            apply=apply,
            confirm=confirm,
            timeout=timeout,
        )

    logger.info("Registered Model Swarm portmanteau tool (llm_model_swarm)")
    return mcp
