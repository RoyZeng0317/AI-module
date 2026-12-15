"""Local circuit workbench: deterministic, low-voltage examples, no model execution."""
import html
import ipaddress
import json
import math

from circuit_catalog import CAT, choose
from circuit_kicad import bundle
from base64 import b64encode
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

KINDS = {
    "rc_lowpass": ("RC 低通", "R", "C"),
    "rc_highpass": ("RC 高通", "C", "R"),
    "divider": ("電阻分壓", "R", "R"),
}
FIELDS = {
    "rc_lowpass": {"kind", "r_ohm", "c_f", "target_hz"},
    "rc_highpass": {"kind", "r_ohm", "c_f", "target_hz"},
    "divider": {"kind", "r_top_ohm", "r_bottom_ohm", "vin_v"},
}
E24 = (10, 11, 12, 13, 15, 16, 18, 20, 22, 24, 27, 30, 33, 36, 39, 43,
       47, 51, 56, 62, 68, 75, 82, 91)
TYPES = {"R": ("Ω", 1, 10_000_000), "C": ("F", 1e-12, .01),
         "V": ("V", .001, 24), "F": ("Hz", .01, 10_000_000)}
NOTICE = "理想元件；假設訊號源阻抗可忽略、輸出接高阻抗負載。僅供低壓電路草圖，不是實物驗證。"
PROMPT = """你是低壓電路規格轉換器，只輸出一個 JSON 物件，不要 Markdown、解釋或程式碼。
僅支援：
- RC 低通：{"kind":"rc_lowpass","r_ohm":10000,"c_f":1e-7} 或 {"kind":"rc_lowpass","target_hz":160}
- RC 高通：同欄位，kind 為 rc_highpass。
- 電阻分壓：{"kind":"divider","r_top_ohm":10000,"r_bottom_ohm":10000,"vin_v":5}
所有數值使用 SI 基本單位和 JSON 數字。RC 未指定 R/C 時可用 target_hz；指定一個元件和頻率時可同時輸出這兩個欄位。兩個元件都指定時不要加入頻率，除非使用者同時有指定。
未提供足夠資料、混用拓撲或不支援：{"kind":"unsupported"}。不要猜缺值，不得加入額外欄位。
使用者需求："""

def num(value, key):
    unit, lo, hi = TYPES[key]
    if type(value) not in (float, int) or not (lo <= value <= hi):
        raise ValueError(f"數值需介於 {lo:g} 至 {hi:g} {unit}。")
    return float(value)

def e24_resistor(ideal):
    return min((v * 10.0 ** exp for v in E24 for exp in range(-1, 7)
                if 1 <= v * 10.0 ** exp <= 10_000_000), key=lambda x: abs(x - ideal))

def spec(value):
    if not isinstance(value, dict) or not isinstance(value.get("kind"), str):
        raise ValueError("JSON 必須包含 kind 欄位。")
    kind = value["kind"]
    if kind in CAT:
        if value.keys() != {"kind"}:
            raise ValueError("此電路是固定參考設計，不能用額外參數改線。")
        return CAT[kind]
    if kind not in FIELDS:
        raise ValueError("目前只支援 RC 低通、高通與電阻分壓。")
    if value.keys() - FIELDS[kind]:
        raise ValueError("JSON 包含不支援的欄位，沒有畫圖。")
    values = {}
    if kind == "divider":
        if not FIELDS[kind] <= value.keys():
            raise ValueError("請提供輸入電壓、上臂電阻與下臂電阻。")
        r1, r2, vin = (num(value[k], t) for k, t in
                       (("r_top_ohm","R"), ("r_bottom_ohm","R"), ("vin_v","V")))
        values = {"R1": r1, "R2": r2}
        current = vin / (r1 + r2)
        metrics = {"vin_v":vin, "vout_v":current*r2, "current_ma":current*1000,
                   "r1_power_w":current**2*r1, "r2_power_w":current**2*r2}
    else:
        r = num(value["r_ohm"],"R") if "r_ohm" in value else None
        c = num(value["c_f"],"C") if "c_f" in value else None
        target = num(value["target_hz"],"F") if "target_hz" in value else None
        notes = []
        if target is not None and r is None and c is None:
            c = 1e-7
            notes.append("未指定電容，先採 100 nF。")
        if target is not None and r is None:
            ideal = num(1 / (2 * math.pi * target * c),"R")
            r = e24_resistor(ideal)
            notes.append("電阻取最接近的 E24 阻值。")
        elif target is not None and c is None:
            c = num(1 / (2 * math.pi * target * r),"C")
            notes.append("電容為計算值，選購時須另確認標準值與容差。")
        if r is None or c is None:
            raise ValueError("請提供 R 和 C，或指定截止頻率。")
        values = {"R1":r, "C1":c}
        fc = 1 / (2 * math.pi * r * c)
        metrics = {"cutoff_hz":fc, "tau_ms":r*c*1000}
        if target is not None:
            metrics.update(target_hz=target, deviation_pct=(fc/target-1)*100)
            if abs(metrics["deviation_pct"]) > 10:
                notes.append("實際與目標截止頻率相差超過 10%。")
        metrics["notes"] = notes
    title, a, b = KINDS[kind]
    refs = (("R1","R2") if kind == "divider" else
            ("R1","C1") if a == "R" else ("C1","R1"))
    parts = [{"ref":ref, "value_si":values[ref], "unit":TYPES[ref[0]][0], "nodes":nodes}
             for ref, nodes in zip(refs, (["VIN","VOUT"],["VOUT","GND"]))]
    for p in parts: p["formatted_value"] = part_label(p).split("  ",1)[1]
    return {"kind":kind, "title":title, "parts":parts, "metrics":metrics,
            "assumptions":NOTICE}

UNIT_PATTERN = {
    "R": r"(mΩ|MΩ|[kK]Ω|Ω|[kK]ohm|Mohm|ohms?|[kK]歐姆|兆歐姆|歐姆)",
    "C": r"(p[Ff]|n[Ff]|[uµμ][Ff]|m[Ff]|[Ff])",
    "V": r"(伏特|伏|[Vv])",
    "F": r"([kK]Hz|MHz|[Hh][Zz])",
}
UNIT_FACTOR = {"mΩ":.001,"MΩ":1e6,"Mohm":1e6,"兆歐姆":1e6,"MHz":1e6,
               "pf":1e-12,"nf":1e-9,"uf":1e-6,"µf":1e-6,"μf":1e-6,"mf":1e-3}

def read_units(text, kind):
    matches = re.findall(r"(?<![\w.+-])([+-]?\d+(?:\.\d+)?)\s*" +
                         UNIT_PATTERN[kind] + r"(?![A-Za-z])", text, re.ASCII)
    def factor(unit):
        if unit[:1] in ("k","K"):
            return 1e3
        return UNIT_FACTOR.get(unit, UNIT_FACTOR.get(unit.lower(), 1))
    return [float(value)*factor(unit) for value, unit in matches]

def from_text(text):
    if k := choose(text): return {"kind":k}
    t = text.lower()
    hits = [k for k, aliases in (
        ("rc_lowpass",("低通","low pass","low-pass","lowpass")),
        ("rc_highpass",("高通","high pass","high-pass","highpass")),
        ("divider",("分壓","分压","voltage divider")),
    ) if any(name in t for name in aliases)]
    if len(hits) != 1:
        raise ValueError("請只指定一種電路：RC 低通、RC 高通或電阻分壓。")
    if re.search(r"二階|三階|四階|2\s*階|3\s*階|4\s*階|運放|主動式|市電|變壓器|真空管|sallen|second.order|op.amp", t):
        raise ValueError("這個工作台只支援一階被動 RC 或低壓兩電阻分壓。")
    k = hits[0]
    groups = {t:read_units(text,t) for t in TYPES}
    r,c,v,f = (groups[t] for t in ("R","C","V","F"))
    if k == "divider":
        if len(r) != 2 or len(v) != 1 or c or f:
            raise ValueError("分壓請依序提供輸入電壓、上臂電阻、下臂電阻。")
        if "下臂" in text and ("上臂" not in text or text.index("下臂") < text.index("上臂")):
            raise ValueError("請先寫上臂電阻，再寫下臂電阻，避免接反。")
        return {"kind":k,"r_top_ohm":r[0],"r_bottom_ohm":r[1],"vin_v":v[0]}
    if any(len(x) > 1 for x in (r,c,f)) or v:
        raise ValueError("RC 請單獨指定最多一組電阻、電容或截止頻率，不含電壓。")
    return {"kind":k, **{name:x[0] for name,x in
            (("r_ohm",r),("c_f",c),("target_hz",f)) if x}}

def load_model_json(text):
    # Accept a bare JSON object or one JSON code fence, never extract a fragment from prose.
    match = re.fullmatch(r"\s*```(?:json)?\s*([\s\S]*?)\s*```\s*",text,re.I)
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj: raise ValueError("JSON 欄位重複。")
            obj[key] = value
        return obj
    try:
        return json.loads(match.group(1) if match else text, object_pairs_hook=unique)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("請貼上單一 JSON 物件。") from exc

def part_label(part):
    value, unit = part["value_si"], part["unit"]
    scales = ((1e6,"M"),(1e3,"k"),(1,""),(1e-3,"m"),(1e-6,"µ"),
              (1e-9,"n"),(1e-12,"p"))
    scale, prefix = next(((s,p) for s,p in scales if value >= s), scales[-1])
    return f'{part["ref"]}  {value/scale:.5g} {prefix}{unit}'

def render(result):
    if result["kind"] in CAT:
        return render_blocks(result)
    a, b = result["parts"]
    defs = {
        "R": '<path d="M-70 0h35l6-9l12 18l12-18l12 18l12-18l12 18l6-9h33"/>',
        "C": '<path d="M-70 0h64M6 0h64M-6-16v32M6-16v32"/>',
    }
    g = ''.join(f'<g transform="{transform}">{defs[part["ref"][0]]}</g>'
                for part,transform in [(a,"translate(190 102)"),
                                       (b,"translate(330 172) rotate(90)")])
    safe = lambda part: html.escape(part_label(part))
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 550 308" role="img"
 aria-label="{result["title"]}">
 <rect width="550" height="308" rx="14" fill="#f4f8fb"/>
 <g fill="none" stroke="#123849" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">
 {g}<path d="M62 102h58m140 0h175M330 242v12m-15 0h30m-25 7h20m-15 7h10"/>
 <circle cx="60" cy="102" r="4" fill="#f4f8fb"/><circle cx="439" cy="102" r="4" fill="#f4f8fb"/>
 <circle cx="330" cy="102" r="4" fill="#123849"/></g>
 <g fill="#123849" font-family="sans-serif" font-size="17" font-weight="bold">
 <text x="60" y="80" text-anchor="middle">VIN</text>
 <text x="439" y="80" text-anchor="middle">VOUT</text>
 <text x="190" y="74" text-anchor="middle">{safe(a)}</text>
 <text x="355" y="178">{safe(b)}</text><text x="330" y="292" text-anchor="middle">GND</text>
 </g></svg>'''

def render_blocks(result):
    parts=result["parts"]
    num_cols=2 if len(parts)>1 else 1
    w=660 if num_cols==2 else 330
    cards=[]
    for p in parts:
        size=max(84,48+17*len(p["nodes"]))
        cards.append(size)
    y=42
    esc=lambda x:html.escape(str(x))
    items=[]
    for row in range(0,len(parts),num_cols):
        for j,p in enumerate(parts[row:row+num_cols]):
            x=16+330*j
            h=cards[row+j]
            items.append(f'<g transform="translate({x},{y})"><rect width="312" height="{h}" rx="9" fill="#fff" stroke="#a9c4d7"/>')
            items.append(f'<text x="12" y="23" font-weight="bold">{esc(p["ref"])}：{esc(p["value"])}</text>')
            for k,(pin,net) in enumerate(zip(p["pin_names"],p["nodes"]),1):
                yy=40+17*k-8
                items.append(f'<text x="12" y="{yy}">{k}  {esc(pin)}</text><path d="M112 {yy-4}h18" stroke="#477085"/><text x="138" y="{yy}" fill="#087963">{esc(net if net is not None else "NC（不接）")}</text>')
            items.append('</g>')
        y+=max(cards[row:row+num_cols])+12
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {y}" role="img">'
            f'<rect width="{w}" height="{y}" rx="12" fill="#f4f8fb"/><g fill="#193849" font-family="sans-serif" font-size="13">'
            f'<text x="16" y="25" font-size="14">腳位預覽｜同名網路表示相連；正式原理圖請下載 KiCad</text>{"".join(items)}</g></svg>')


def eligible(request):
    try:
        peer = ipaddress.ip_address(request.client.host)
    except (AttributeError, ValueError):
        return False
    return peer.is_loopback and request.url.hostname in ("localhost","127.0.0.1","::1") and not any(
        n in request.headers for n in ("forwarded","x-forwarded-for","x-forwarded-host","x-real-ip"))

class Input(BaseModel):
    source: str = Field(max_length=16)
    content: str = Field(min_length=1, max_length=4000)

def extra_prompt():
    return "下列固定模板只須輸出 kind，不得自行改線：" + "；".join(f'{v["title"]} → {k}' for k,v in CAT.items())

def register(router: APIRouter, gate=None, desk_nav=False):
    def guard(request, write=False):
        if gate is not None:
            gate(request,write)
        elif not eligible(request):
            raise HTTPException(404)
    @router.get("/circuit", include_in_schema=False)
    def page(request: Request):
        guard(request)
        if desk_nav:
            page=Path(__file__).with_name("circuit_workbench.html").read_text(encoding="utf-8")
            bar='<p><a href="/assistant">回私人助理</a></p>'
            return HTMLResponse(page.replace("<main>",bar+"<main>",1),headers={"Cache-Control":"no-store","X-Frame-Options":"DENY","Referrer-Policy":"no-referrer"})
        return FileResponse(Path(__file__).with_name("circuit_workbench.html"),
                            headers={"Cache-Control":"no-store"})

    @router.post("/api/circuit", include_in_schema=False)
    def generate(payload: Input, request: Request):
        guard(request,write=True)
        try:
            if payload.source == "prompt":
                return {"prompt":PROMPT.replace("使用者需求：", extra_prompt()+"\n使用者需求：") + "\n" + payload.content}
            if payload.source not in ("text","json"):
                raise ValueError("請選擇文字需求或模型 JSON。")
            result = spec(from_text(payload.content) if payload.source == "text"
                          else load_model_json(payload.content))
            kicad, project = bundle(result)
            return {"result":result, "svg":render(result), "kicad":kicad,
                    "project_zip":b64encode(project).decode("ascii")}
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from exc

if __name__ == "__main__":
    from fastapi import FastAPI
    import uvicorn
    app = FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
    router = APIRouter()
    register(router)
    app.include_router(router)
    uvicorn.run(app,host="127.0.0.1",port=8097,proxy_headers=False)
