"""/control 與 /cloud 的前端接線（實作測試在 lib/screen_control/）。"""
import ast
import subprocess
from pathlib import Path

from lib.components import control_tools
from lib.screen_control.cloud_computer import ACTIONS


def test_help_and_command_line(monkeypatch):
    assert control_tools.run_control("").startswith("用法") and control_tools.run_control("help").startswith("用法")
    seen = {}

    def run(command, **kwargs):
        seen["command"] = command
        return subprocess.CompletedProcess(command, 1, "", "Traceback: boom")
    monkeypatch.setattr(control_tools.subprocess, "run", run)
    assert "boom" in control_tools.run_control("preview 點擊 --json")
    assert seen["command"][-3:] == ["--preview", "--", "點擊 --json"]  # 使用者文字不會變成參數


def test_cli_registration():
    from lib.components import cli
    assert cli._arg_suggestions("control") == control_tools.CONTROL_ACTIONS
    assert cli._arg_suggestions("cloud") == ACTIONS
    assert {"control", "cloud"} <= set(cli._slash_commands())


def test_gui_registration():
    tree = ast.parse(Path(__file__).with_name("command.py").read_text(encoding="utf-8"))
    values = {t.id: node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
              for t in node.targets if isinstance(t, ast.Name)}
    assert {"control", "cloud"} <= set(ast.literal_eval(values["BUILTIN_COMMANDS"]))
    options = {k.value: v for k, v in zip(values["ARG_SUGGESTIONS"].keys, values["ARG_SUGGESTIONS"].values)}
    assert ast.literal_eval(options["control"]) == control_tools.CONTROL_ACTIONS
    assert ast.literal_eval(options["cloud"]) == ACTIONS


def test_web_backend_cannot_control_the_desktop():
    backend = Path(__file__).resolve().parents[2] / "web" / "backend"
    assert not [p.name for p in backend.rglob("*.py") if "screen_control" in p.read_text(encoding="utf-8", errors="ignore")]
