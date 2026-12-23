"""Small helpers around optional local command-line tools."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass

from .contract import IngestError


@dataclass(frozen=True)
class ToolResult:
    returncode: int
    stdout: str
    stderr: str


def tool_path(name: str) -> str | None:
    return shutil.which(name)


def require_tool(name: str, purpose: str) -> str:
    path = tool_path(name)
    if path is None:
        raise IngestError(
            f"para {purpose} se necesita la herramienta local '{name}', que no está instalada o no está en PATH."
        )
    return path


def run_tool(
    command: list[str],
    *,
    timeout: int = 300,
    check: bool = True,
    cwd: str | None = None,
) -> ToolResult:
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise IngestError(f"no se encontró el ejecutable '{command[0]}'.") from exc
    except subprocess.TimeoutExpired as exc:
        raise IngestError(f"'{command[0]}' superó el tiempo límite de {timeout} segundos.") from exc
    stdout = completed.stdout.decode("utf-8", errors="replace")
    stderr = completed.stderr.decode("utf-8", errors="replace")
    result = ToolResult(completed.returncode, stdout, stderr)
    if check and result.returncode != 0:
        detail = stderr.strip().splitlines()[-1] if stderr.strip() else f"código {result.returncode}"
        raise IngestError(f"falló '{command[0]}': {detail}")
    return result
