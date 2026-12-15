from pathlib import Path
import re
import sys
from fastapi.testclient import TestClient
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from personal_agent_web import create_app
from lib.agent_cor.personal_agent import Desk

HOST="http://127.0.0.1"

@pytest.fixture()
def client(tmp_path):
    app=create_app(lambda: Desk(tmp_path/"fixture.sqlite3"))
    return TestClient(app,base_url=HOST,client=("127.0.0.1",10001))

def token(c):
    page=c.get("/assistant")
    assert page.status_code==200
    return re.search(r'name="csrf" value="([^"]+)"',page.text)[1]

def post(c,csrf,**v):
    return c.post("/assistant",headers={"origin":HOST},data={"csrf":csrf,**v})

def test_page_secure_headers(client):
    t=client.get("/assistant")
    assert t.status_code==200 and "私人助理" in t.text
    assert t.headers["cache-control"]=="no-store"
    assert "frame-ancestors 'none'" in t.headers["content-security-policy"]

def test_preview_confirm_and_read(client):
    t=token(client)
    p=post(client,t,action="ask",request="新增待辦 明天 19:00 複習電路學")
    assert "預覽，尚未變更待辦" in p.text
    ticket=re.search(r'name="ticket" value="([^"]+)"',p.text)[1]
    assert "目前沒有" in post(client,t,action="tasks").text
    assert "已新增待辦" in post(client,t,action="confirm",ticket=ticket).text
    assert "複習電路學" in post(client,t,action="tasks").text
    assert "找不到有效提案" in post(client,t,action="confirm",ticket=ticket).text

def test_cancel_and_html_rendering(client):
    t=token(client)
    p=post(client,t,action="ask",request="新增待辦 <安全測試>")
    assert "&lt;安全測試&gt;" in p.text and "<安全測試>" not in p.text
    ticket=re.search(r'name="ticket" value="([^"]+)"',p.text)[1]
    assert "沒有變更" in post(client,t,action="cancel",ticket=ticket).text

def test_foreign_browser_and_bad_tokens(client):
    t=token(client)
    assert client.get("/assistant",headers={"origin":"http://elsewhere.test"}).status_code==403
    assert client.get("/assistant",headers={"sec-fetch-site":"same-site"}).status_code==403
    assert client.get("/assistant",headers={"host":"example.test"}).status_code==404
    assert client.get("/assistant",headers={"x-forwarded-for":"127.0.0.1"}).status_code==404
    assert client.post("/assistant",data={"csrf":t,"action":"tasks"}).status_code==403
    assert post(client,"x",action="tasks").status_code==403
    assert post(client,t,action="ask",request="a"*600).status_code==200

def test_tail_owner_only(client,monkeypatch):
    remote="example.tail.test:8443"
    base="https://"+remote
    monkeypatch.setenv("AI_MODULE_DESK_TAIL_HOST",remote)
    monkeypatch.setenv("AI_MODULE_DESK_TAIL_OWNER","owner@example.test")
    h={"host":remote,"x-forwarded-proto":"https","tailscale-user-login":"owner@example.test"}
    snap=client.get("/assistant",headers=h)
    assert snap.status_code==200
    t=re.search(r'name="csrf" value="([^"]+)"',snap.text)[1]
    assert client.post("/assistant",headers=h|{"origin":base},data={"csrf":t,"action":"today"}).status_code==200
    assert client.get("/assistant",headers=h|{"tailscale-user-login":"peer@example.test"}).status_code==403
    assert client.get("/assistant",headers=h|{"tailscale-user-login":""}).status_code==403
    assert client.get("/assistant",headers=h|{"host":"someone.test","x-forwarded-host":"someone.test"}).status_code==404
    assert client.post("/assistant",headers=h|{"origin":"https://bad.test"},data={"csrf":t,"action":"today"}).status_code==403

def test_circuit_design_from_same_web(client):
    with client as c:
        header={"origin":HOST}
        assert c.get("/circuit").status_code==200
        r=c.post("/api/circuit",headers=header,json={"source":"text","content":"請幫我設計 160 Hz 的 RC 低通濾波器"})
        assert r.status_code==200,r.text
        assert r.json()["result"]["metrics"]["cutoff_hz"]==pytest.approx(159.15494)
        assert "(kicad_sch" in r.json()["kicad"]
        assert r.json()["project_zip"]
        assert c.post("/api/circuit",headers={"origin":"https://bad.test"},json={"source":"text","content":"7447"}).status_code==403
