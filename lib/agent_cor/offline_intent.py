"""A subprocess-only, optional Gemma intent parser. Never executes model output."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile

INSTRUCTION = ("將以下明確的中文需求分到 add、list、today、prepare、unsupported。"
               "只能輸出一行 JSON，兩個欄位依序為 op 和 task，op 是上述值。"
               "add 的 task 為待辦標題，可先帶『今天 19:00』、『明天 19:00』、"
               "『後天 19:00』或者 YYYY-MM-DD HH:MM；照使用者原文保留時間，不猜日期。"
               "其餘把 task 設成空字串。新增或查詢以外的事情、混合多個動作、"
               "要求操作其他程式、讀檔、刪檔、傳送、買賣、登入、發布，全部 unsupported。"
               "不要在 JSON 外加解釋。使用者文字：")
RESTRICTED_REQUEST=re.compile(r"寄信|發信|传送|傳送|發送|發佈|發布|上傳|刪除|刪掉|下單|付款|"
                              r"執行命令|執行指令|串接|登入|取消約|ignore.+instruction",re.I)
def decode(output):
    candidates=[]
    for line in output.splitlines():
        val=line.strip()
        if not val.startswith("{") or not val.endswith("}"): continue
        try:
            def unique(pairs):
                result=dict(pairs)
                if len(result)!=len(pairs): raise ValueError("duplicate field")
                return result
            obj=json.loads(val,object_pairs_hook=unique)
        except ValueError:
            continue
        if type(obj) is dict and set(obj)=={"op","task"}:
            candidates.append(obj)
    if len(candidates)!=1:
        return None
    item=candidates[0]
    if not isinstance(item["op"],str) or not isinstance(item["task"],str):
        return None
    if item["op"]=="add" and 1<=len(item["task"])<=160:
        return item["op"],item["task"]
    if item["op"] in ("list","today","prepare","unsupported") and not item["task"]:
        return item["op"],""
    return None

def configured_runner(root):
    exe=(root/"lib"/"agent_cor"/"_local_state"/"llama-b13077-win-vulkan"/"llama-cli.exe")
    model=os.environ.get("AI_MODULE_DESK_GEMMA_GGUF")
    if not exe.is_file() or not model:
        return None
    model_path=Path(model)
    if not model_path.is_file() or model_path.name!="gemma-3-4b-it-Q4_K_M.gguf":
        return None
    def interpret(text):
        if RESTRICTED_REQUEST.search(text):
            return None
        path=None
        try:
            with NamedTemporaryFile(mode="w",encoding="utf-8",newline="\n",
                                    prefix="intent_",suffix=".txt",dir=exe.parents[1],
                                    delete=False) as temp:
                path=Path(temp.name)
                temp.write(INSTRUCTION+json.dumps(text,ensure_ascii=False))
            args=[str(exe),"--offline","-m",str(model_path),"--device","Vulkan0","-ngl","99","-c","2048","-n","110",
                  "--no-warmup","--simple-io","--single-turn","--no-display-prompt",
                  "--temp","0","-f",str(path)]
            run=subprocess.run(args,cwd=exe.parent,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE,encoding="utf-8",errors="replace",
                               timeout=75,check=False)
            if run.returncode!=0: return None
            return decode(run.stdout)
        except (OSError,subprocess.TimeoutExpired):
            return None
        finally:
            if path is not None:
                path.unlink(missing_ok=True)
    return interpret
