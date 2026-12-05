"""Unit tests for the P2P Model Swarm portmanteau tool (llm_model_swarm)."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from fastmcp import FastMCP

from llm_mcp.tools.portmanteau_model_swarm import (
    INSTALL_RECOVERY_OPTIONS,
    llm_model_swarm,
    register_llm_model_swarm_tools,
)


@pytest.mark.asyncio
async def test_status_ready_with_uncached_index() -> None:
    """Status succeeds even when no magnet index has been synced yet."""
    mock_run = AsyncMock(
        side_effect=[
            {"ok": True, "stdout": "pf 0.2.37", "stderr": "", "binary": "pf"},
            {
                "ok": False,
                "exit_code": 1,
                "stdout": "no cached index yet: run `pf index --sync` once",
                "stderr": "",
            },
        ]
    )
    with patch("llm_mcp.tools.portmanteau_model_swarm._run_pf", mock_run):
        res = await llm_model_swarm(operation="status")

    assert res["success"] is True
    assert res["version"] == "pf 0.2.37"
    assert res["index_cached"] is False
    assert "not cached yet" in res["message"]


@pytest.mark.asyncio
async def test_status_cli_missing() -> None:
    """Status returns actionable recovery options when pf is not installed."""
    mock_run = AsyncMock(
        return_value={
            "ok": False,
            "error": "pf CLI not found",
            "error_type": "cli_not_found",
            "recovery_options": INSTALL_RECOVERY_OPTIONS,
        }
    )
    with patch("llm_mcp.tools.portmanteau_model_swarm._run_pf", mock_run):
        res = await llm_model_swarm(operation="status")

    assert res["success"] is False
    assert res["error_type"] == "cli_not_found"
    assert res["recovery_options"] == INSTALL_RECOVERY_OPTIONS


@pytest.mark.asyncio
async def test_index_info_uncached_is_non_fatal() -> None:
    """index_info handles uncached state gracefully."""
    mock_run = AsyncMock(
        return_value={
            "ok": False,
            "exit_code": 1,
            "stdout": "no cached index yet",
            "stderr": "",
        }
    )
    with patch("llm_mcp.tools.portmanteau_model_swarm._run_pf", mock_run):
        res = await llm_model_swarm(operation="index_info")

    assert res["success"] is True
    assert res["index_cached"] is False


@pytest.mark.asyncio
async def test_download_builds_expected_args() -> None:
    """download passes revision, local_dir, hf_first, and repo_id cleanly."""
    mock_run = AsyncMock(return_value={"ok": True, "stdout": "downloaded", "stderr": ""})
    with patch("llm_mcp.tools.portmanteau_model_swarm._run_pf", mock_run):
        res = await llm_model_swarm(
            operation="download",
            repo_id="Qwen/Qwen4-35B-A3B",
            revision="main",
            local_dir="D:/Models/qwen4",
            hf_first=True,
        )

    assert res["success"] is True
    mock_run.assert_awaited_once_with(
        [
            "download",
            "--revision",
            "main",
            "--local-dir",
            "D:/Models/qwen4",
            "--hf-first",
            "Qwen/Qwen4-35B-A3B",
        ],
        timeout=600,
    )


@pytest.mark.asyncio
async def test_download_requires_repo_id() -> None:
    """download rejects missing repo_id."""
    res = await llm_model_swarm(operation="download")
    assert res["success"] is False
    assert res["error_type"] == "validation"


@pytest.mark.asyncio
async def test_seed_requires_confirm() -> None:
    """seed enforces confirm=True guardrail."""
    res = await llm_model_swarm(operation="seed", repo_id="Qwen/Qwen4-35B-A3B", confirm=False)
    assert res["success"] is False
    assert res["error_type"] == "confirmation_required"


@pytest.mark.asyncio
async def test_seed_with_confirm_passes_yes_flag() -> None:
    """seed passes -y and target flags when confirm=True."""
    mock_run = AsyncMock(return_value={"ok": True, "stdout": "seeding", "stderr": ""})
    with patch("llm_mcp.tools.portmanteau_model_swarm._run_pf", mock_run):
        res = await llm_model_swarm(
            operation="seed",
            repo_id="Qwen/Qwen4-35B-A3B",
            confirm=True,
        )

    assert res["success"] is True
    mock_run.assert_awaited_once_with(["seed", "-y", "Qwen/Qwen4-35B-A3B"], timeout=600)


@pytest.mark.asyncio
async def test_resolve_extracts_magnets() -> None:
    """resolve parses magnet URIs from stdout."""
    mock_run = AsyncMock(
        return_value={
            "ok": True,
            "stdout": "info line\nmagnet:?xt=urn:btih:abc123\nmagnet:?xt=urn:btih:def456\n",
            "stderr": "",
        }
    )
    with patch("llm_mcp.tools.portmanteau_model_swarm._run_pf", mock_run):
        res = await llm_model_swarm(operation="resolve", repo_id="org/model")

    assert res["success"] is True
    assert res["magnet_count"] == 2
    assert res["magnets"] == ["magnet:?xt=urn:btih:abc123", "magnet:?xt=urn:btih:def456"]


@pytest.mark.asyncio
async def test_dedupe_guardrail_and_dry_run() -> None:
    """dedupe defaults to dry-run and requires confirm=True for apply=True."""
    res_blocked = await llm_model_swarm(operation="dedupe", apply=True, confirm=False)
    assert res_blocked["success"] is False
    assert res_blocked["error_type"] == "confirmation_required"

    mock_run = AsyncMock(return_value={"ok": True, "stdout": "0 duplicates", "stderr": ""})
    with patch("llm_mcp.tools.portmanteau_model_swarm._run_pf", mock_run):
        res_dry = await llm_model_swarm(operation="dedupe")
        assert res_dry["success"] is True
        assert res_dry["applied"] is False
        mock_run.assert_awaited_with(["dedupe"], timeout=180)

        res_apply = await llm_model_swarm(operation="dedupe", apply=True, confirm=True)
        assert res_apply["success"] is True
        assert res_apply["applied"] is True
        mock_run.assert_awaited_with(["dedupe", "--apply"], timeout=180)


@pytest.mark.asyncio
async def test_timeout_bounds_validation() -> None:
    """Out-of-bounds timeout values are rejected."""
    res = await llm_model_swarm(operation="status", timeout=5)
    assert res["success"] is False
    assert res["error_type"] == "validation"


def test_register_llm_model_swarm_tools() -> None:
    """Tool registers cleanly on a FastMCP instance."""
    mcp = FastMCP(name="Test Swarm MCP")
    result = register_llm_model_swarm_tools(mcp)
    assert result is mcp
