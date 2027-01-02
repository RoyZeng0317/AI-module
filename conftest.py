"""整個專案共用的測試設定。

很多工具規定輸出一定要在專案裡（規則 01），但 pytest 預設把暫存資料夾放在系統的 Temp，
這些測試就會全部失敗。這裡改放在專案內的 .pytest_tmp/，跑完自動刪掉。
"""
import os
import shutil
from pathlib import Path

_TEMP = Path(__file__).resolve().parent / ".pytest_tmp"


def pytest_configure(config):
    # 平行執行（pytest-xdist）的子程序會從主程序拿到自己的資料夾，不用再設
    if config.option.basetemp is None and not hasattr(config, "workerinput"):
        _TEMP.mkdir(exist_ok=True)
        config.option.basetemp = str(_TEMP / str(os.getpid()))
        config.add_cleanup(_clean)


def _clean():
    shutil.rmtree(_TEMP / str(os.getpid()), ignore_errors=True)
    try:
        _TEMP.rmdir()      # 還有別的測試在跑就不是空的，留給最後一個刪
    except OSError:
        pass
