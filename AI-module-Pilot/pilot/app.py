"""Standalone engineering pilot. Does not import AI-module's research backend."""
import json
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

app = FastAPI(title="AI-module 工程助理試用版", docs_url=None, redoc_url=None, openapi_url=None)
STATIC = Path(__file__).parent / "static"
FIELDS = {
    "ohm": ("voltage", "resistance"),
    "divider": ("voltage", "r_top", "r_bottom"),
    "rc": ("resistance", "capacitance_uf"),
}

@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers.update({
        "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
        "Cache-Control": "no-store",
    })
    return response

@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")

@app.get("/assets/app.js")
def script():
    return FileResponse(STATIC / "app.js", media_type="text/javascript")

@app.get("/assets/style.css")
def stylesheet():
    return FileResponse(STATIC / "style.css", media_type="text/css")

@app.get("/healthz")
def health():
    return {"status": "ok"}

def number(value, *, positive):
    if not isinstance(value, str) or not 1 <= len(value) <= 32:
        raise ValueError
    try:
        number = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError from exc
    if not number.is_finite() or number.copy_abs() > Decimal("1e12"):
        raise ValueError
    if (positive and number <= 0) or (number != 0 and number.copy_abs() < Decimal("1e-12")):
        raise ValueError
    return number

def solve(payload):
    if not isinstance(payload, dict) or set(payload) != {"tool", "values"}:
        raise ValueError
    tool, raw = payload["tool"], payload["values"]
    if not isinstance(tool, str) or tool not in FIELDS or not isinstance(raw, dict) or set(raw) != set(FIELDS[tool]):
        raise ValueError
    v = {k: number(i, positive=k != "voltage") for k, i in raw.items()}
    with localcontext() as ctx:
        ctx.prec = 28
        if tool == "ohm":
            value = v["voltage"] / v["resistance"]
            formula, unit, scope = "I = V / R", "A", "單一理想電阻；負值表示電流方向與選定參考方向相反。"
        elif tool == "divider":
            value = v["voltage"] * v["r_bottom"] / (v["r_top"] + v["r_bottom"])
            formula, unit, scope = "Vout = Vin × R下 / (R上 + R下)", "V", "兩個電阻串聯、從下方電阻取樣，假設取樣端無負載。"
        else:
            value = v["resistance"] * v["capacitance_uf"] * Decimal("1e-6")
            formula, unit, scope = "τ = R × C，µF × 10⁻⁶ = F", "s", "單一時間常數的一階 RC；不是所有含電容電路都適用。"
    return {"tool": tool, "value": format(value, ".8g"), "unit": unit, "formula": formula, "scope": scope, "engine": "deterministic"}

@app.post("/api/solve")
async def calculate(request: Request):
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        raise HTTPException(415, "只接受 JSON。")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 1024:
            raise HTTPException(413, "輸入太長。")
        body.extend(chunk)
    try:
        return solve(json.loads(body))
    except (ValueError, UnicodeError, RecursionError):
        raise HTTPException(422, "請檢查欄位、單位及數值。") from None
