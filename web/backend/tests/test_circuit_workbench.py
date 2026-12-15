import math
import sys
from pathlib import Path

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient
from xml.etree import ElementTree

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from circuit_catalog import CAT
from circuit_workbench import from_text, load_model_json, register, spec

def payload(phrase):
    return spec(from_text(phrase))

def test_lowpass_nominal_and_reported_target():
    r=payload("RC 低通 160 Hz")
    assert r["parts"][0]["value_si"] == 10_000
    assert r["parts"][0]["nodes"] == ["VIN","VOUT"]
    assert r["parts"][1]["nodes"] == ["VOUT","GND"]
    assert r["metrics"]["cutoff_hz"] == pytest.approx(159.1549431)
    assert r["metrics"]["deviation_pct"] == pytest.approx(-.52816056)

def test_highpass_orientation_and_units():
    r=payload("RC 高通，R 10 kΩ，C 100 nF")
    assert [p["ref"] for p in r["parts"]] == ["C1","R1"]
    assert r["metrics"]["cutoff_hz"] == pytest.approx(159.1549431)

def test_divider_and_power():
    r=payload("5 V 電阻分壓，上臂 10 kΩ，下臂 10 kΩ")
    assert r["metrics"]["vout_v"] == 2.5
    assert r["metrics"]["r1_power_w"] == .000625

def test_conflicting_target_is_reported():
    r=payload("RC 低通 1 kHz，R 10 kΩ，C 100 nF")
    assert abs(r["metrics"]["deviation_pct"]) > 10
    assert len(r["metrics"]["notes"]) == 1

@pytest.mark.parametrize("text",["RC 低通", "主動式低通 160 Hz", "RC 高通 1 Hz 或 4 Hz",
   "5 V 電阻分壓 下臂 10 kΩ，上臂 20 kΩ", "12 V RC 低通 1 kHz", "7447 和 7442",
   "RC 低通 -160 Hz", "RC 低通 0.01 Hz","設計第二階低通 160 Hz"])
def test_does_not_draw_unsupported_or_missing(text):
    with pytest.raises(ValueError):
        payload(text)

@pytest.mark.parametrize("raw",['{"kind":"divider","kind":"rc_lowpass"}',
    '{"kind":"rc_lowpass","r_ohm":true,"c_f":1e-7}',
    '{"kind":"rc_lowpass","r_ohm":1e300,"c_f":1e-7}',
    '{"kind":"rc_lowpass","target_hz":NaN}',
    '{"kind":"ic_7447","pin":13}',
    '{"kind":"rc_lowpass","target_hz":160,"wire":"R1→GND"}',
    'answer: {"kind":"rc_lowpass","target_hz":160}'])
def test_declines_invalid_model_output(raw):
    with pytest.raises(ValueError):
        spec(load_model_json(raw))

@pytest.fixture()
def app():
    application=FastAPI()
    router=APIRouter(prefix="/trial")
    register(router)
    application.include_router(router)
    return application

def test_web_endpoints(app):
    client=TestClient(app,base_url="http://127.0.0.1",client=("127.0.0.1",1234))
    page=client.get("/trial/circuit")
    assert page.status_code==200 and "電路工作台" in page.text
    r=client.post("/trial/api/circuit",json={"source":"json","content":'```json\n{"kind":"ic_7447"}\n```'})
    assert r.status_code==200
    assert "(kicad_sch" in r.json()["kicad"]
    assert ElementTree.fromstring(r.json()["svg"]).tag.endswith("svg")
    assert client.post("/trial/api/circuit",json={"source":"text","content":"猜一張圖"}).status_code==422
    assert "固定模板" in client.post("/trial/api/circuit",json={"source":"prompt","content":"7447"}).json()["prompt"]

@pytest.mark.parametrize(
    "host,headers,peer", [("example.org",{},"127.0.0.1"),("127.0.0.1",{},"192.168.1.10"),
    ("127.0.0.1",{"x-forwarded-for":"127.0.0.1"},"127.0.0.1")])
def test_endpoint_not_public(app,host,headers,peer):
    client=TestClient(app,base_url="http://"+host,headers=headers,client=(peer,1234))
    assert client.get("/trial/circuit").status_code==404

def pin(kind,ref,n):
    return next(p["nodes"][n-1] for p in CAT[kind]["parts"] if p["ref"]==ref)

def test_7447_a_through_g_and_dual_common_anode():
    for i,(u,d) in enumerate(zip((13,12,11,10,9,15,14),(7,6,4,2,1,9,10)),1):
        assert pin("ic_7447","U1",u)==pin("ic_7447",f"R{i}",2)
        assert pin("ic_7447","DS1",d)==pin("ic_7447",f"R{i}",1)
    assert [pin("ic_7447","DS1",n) for n in (3,8,5)]==["VCC","VCC",None]
    assert pin("ic_7447","U1",4)==pin("ic_7447","R8",2)
    assert "1001→abcfg" in str(CAT["ic_7447"]["metrics"])

def test_7442_pin_order():
    assert [pin("ic_7442","U1",n) for n in (15,14,13,12)]==list("ABCD")
    assert [pin("ic_7442","U1",n) for n in (1,2,3,4,5,6,7,9,10,11)]==[f"Y{k}_N" for k in range(10)]

def test_7432_7404_unused_inputs():
    assert [pin("ic_7432","U1",n) for n in (1,2,3)]==["A","B","Y"]
    assert [pin("ic_7432","U1",n) for n in (4,5,9,10,12,13)]==["GND"]*6
    assert [pin("ic_7404","U1",n) for n in (1,2)]==["A","Y"]
    assert [pin("ic_7404","U1",n) for n in (3,5,9,11,13)]==["GND"]*5

def test_jk_and_latch_connections_and_power():
    assert [pin("jk_flipflop","U1",n) for n in (4,5,16,13)]==["VCC","VCC","VCC","GND"]
    assert [pin("sr_latch","U1",n) for n in (1,2,3,4,5,6)]==["Q","R","Q_N","Q_N","S","Q"]

def test_timers_and_quartz_connections():
    assert pin("ne555_mono","U1",6)==pin("ne555_mono","U1",7)=="TIMING"
    assert pin("ne555_astable","U1",2)==pin("ne555_astable","U1",6)=="TIMING"
    assert pin("ne555_astable","U1",7)=="DISCH"
    assert CAT["ne555_mono"]["metrics"]["pulse_ms"]==pytest.approx(1000*math.log(3),abs=.001)
    assert pin("quartz","U1",1)==pin("quartz","Y1",1)
    assert pin("quartz","U1",2)==pin("quartz","U1",3)
    assert pin("quartz","Y1",2)==pin("quartz","C2",1)
