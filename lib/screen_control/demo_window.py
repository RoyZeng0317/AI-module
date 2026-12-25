"""測試與練習用的假視窗：python -m lib.screen_control.demo_window [--log 事件檔]。按什麼都不會有真的後果。"""
import argparse
import tkinter as tk


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log")
    parser.add_argument("--moving", action="store_true", help="讓「逃跑」按鈕一直移動")
    args = parser.parse_args()

    def record(text: str):
        status.configure(text=f"事件：{text}")
        if args.log:
            with open(args.log, "a", encoding="utf-8") as f:
                f.write(text + "\n")

    root = tk.Tk(className="demo-window")
    root.title("練習視窗")
    root.geometry("900x560+60+120")
    font = ("Microsoft JhengHei UI", 12) if root.tk.call("tk", "windowingsystem") == "win32" else ("WenQuanYi Zen Hei", 12)
    root.option_add("*Font", font)
    top = tk.Frame(root)
    top.pack(anchor="w", padx=20, pady=12)
    for name in ("登入", "登出", "開始", "刪除檔案", "傳送", "不要儲存", "Settings"):
        tk.Button(top, text=name, command=lambda n=name: record(f"click {n}")).pack(side="left", padx=8)
    form = tk.Frame(root)
    form.pack(anchor="w", padx=20, pady=12)
    for row, name in enumerate(("姓名", "搜尋內容", "密碼")):
        tk.Label(form, text=name).grid(row=row, column=0, padx=6, pady=8)
        entry = tk.Entry(form, width=34, relief="solid", bd=1, highlightthickness=0, show="*" if name == "密碼" else "")
        entry.grid(row=row, column=1)
        entry.bind("<Return>", lambda _e, n=name, en=entry: record(f"enter {n}={en.get()}"))
        entry.bind("<KeyRelease>", lambda _e, n=name, en=entry: record(f"text {n}={en.get()}"))
    twins = tk.Frame(root)
    twins.pack(anchor="w", padx=20, pady=12)
    for i in (1, 2):
        tk.Button(twins, text="下載", command=lambda n=i: record(f"click 下載{n}")).pack(side="left", padx=60)
    late = tk.Button(twins, text="完成了", command=lambda: record("click 完成了"))
    tk.Button(twins, text="稍後出現", command=lambda: root.after(1500, lambda: late.pack(side="left"))).pack(side="left")
    text = tk.Text(root, height=5, width=60)
    text.insert("1.0", "\n".join(f"第 {i} 行內容" for i in range(60)))
    text.pack(anchor="w", padx=20)
    text.bind("<Button-4>", lambda _e: record("scroll up"))
    text.bind("<Button-5>", lambda _e: record("scroll down"))
    status = tk.Label(root, text="事件：無")
    status.pack(anchor="w", padx=20, pady=8)
    if args.moving:
        runner = tk.Button(root, text="逃跑", command=lambda: record("click 逃跑"))
        state = {"x": 20}

        def step():
            state["x"] = 20 + (state["x"] + 60) % 700
            runner.place(x=state["x"], y=500)
            root.after(60, step)
        step()
    root.mainloop()


if __name__ == "__main__":
    main()
