"use strict";
const get = (id) => document.getElementById(id);
const specs = {
  ohm: [["voltage", "電壓 V（V）", "20"], ["resistance", "電阻 R（Ω）", "100"]],
  divider: [["voltage", "輸入電壓 Vin（V）", "12"], ["r_top", "上方電阻（Ω）", "1000"], ["r_bottom", "下方電阻（Ω）", "2000"]],
  rc: [["resistance", "電阻 R（Ω）", "10000"], ["capacitance_uf", "電容 C（µF）", "100"]],
};
let busy = false;
function renderFields() {
  get("fields").replaceChildren(...specs[get("tool").value].map(([name, caption, example]) => {
    const label = document.createElement("label");
    label.textContent = caption;
    const input = document.createElement("input");
    Object.assign(input, { name, required: true, maxLength: 32, inputMode: "decimal", placeholder: example });
    label.append(input);
    return label;
  }));
  get("result").textContent = "請輸入數值後按計算。";
}
get("tool").addEventListener("change", renderFields);
renderFields();
get("calc-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy) return;
  busy = true;
  const tool = get("tool").value;
  const values = Object.fromEntries(new FormData(event.currentTarget));
  get("solve-btn").disabled = get("tool").disabled = true;
  try {
    const res = await fetch("/api/solve", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({tool, values}), signal: AbortSignal.timeout(10000),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "計算失敗。");
    get("result").textContent = `${data.formula}\n結果：${data.value} ${data.unit}\n適用條件：${data.scope}`;
  } catch (error) {
    get("result").textContent = error.name === "TimeoutError" ? "服務逾時，請稍後再試。" : error.message;
  } finally {
    busy = false;
    get("solve-btn").disabled = get("tool").disabled = false;
  }
});
const key = "ai-module.pilot.note.v1";
try { get("note").value = localStorage.getItem(key) || ""; } catch { get("note-status").textContent = "瀏覽器未提供儲存空間。"; }
get("save").addEventListener("click", () => {
  try { localStorage.setItem(key, get("note").value); get("note-status").textContent = "已儲存在此瀏覽器。"; }
  catch { get("note-status").textContent = "無法儲存，請確認瀏覽器設定。"; }
});
get("clear").addEventListener("click", () => {
  if (!confirm("確定清除此瀏覽器中的專案筆記？")) return;
  try { localStorage.removeItem(key); get("note").value = ""; get("note-status").textContent = "已清除。"; }
  catch { get("note-status").textContent = "無法清除，請確認瀏覽器設定。"; }
});
