"""Checked educational reference circuits. Pin order is physical pin number."""
from collections import Counter

def part(ref, value, nets, pins=None):
    return {"ref":ref,"value":value,"nodes":list(nets),
            "pin_names":list(pins or map(str,range(1,len(nets)+1)))}

def ic(value, spec, ref="U1"):
    pairs = [tuple(s.split(":")) for s in spec.split()]
    return part(ref,value,[None if net=="-" else net for _,net in pairs],
                [pin for pin,_ in pairs])

def cap(ref, value, vcc="VCC"):
    return part(ref,value,[vcc,"GND"])

def ref(name, title, parts, brief, checks, limits, sources, extras=None):
    counts=Counter(n for p in parts for n in p["nodes"] if n)
    return {"kind":name,"title":title,"parts":parts,"assumptions":limits,
            "metrics":{"notes":[brief, *checks], **(extras or {})},
            "ports":[n for n,c in counts.items() if c==1], "sources":sources}

TI=lambda p:f"https://www.ti.com/lit/ds/symlink/{p}.pdf"
BC="https://www.onsemi.com/download/data-sheet/pdf/bc550-d.pdf"
CAT={}
def add(*args,**kwargs):
    v=ref(*args,**kwargs);CAT[v["kind"]]=v

add("emitter_follower","共集極放大器（射極跟隨器）",
    [ic("BC547B","C:VCC B:BASE E:VOUT","Q1"),part("R1","47 kΩ",("VCC","BASE")),
     part("R2","47 kΩ",("BASE","GND")),part("R3","2.2 kΩ",("VOUT","GND")),
     part("R4","1 kΩ",("VIN","IN_AC")),part("C1","100 nF",("IN_AC","BASE")),cap("C2","100 nF")],
    "9 V 供電。晶體管集極接 VCC，輸出由射極取出。輸入經電容耦合。",
    ["空載分壓 Vth=4.5 V、Rth=23.5 kΩ。假設 β=200、VBE=0.70 V，IE≈1.64 mA、VE≈3.61 V。",
     "直流輸出不是零。若後端不接受偏壓，可另設輸出耦合與負載回路。"],
    "計算是名義偏壓；增益、輸出擺幅與頻率響應尚未以實物或 SPICE 驗證。PNP 或其他腳序不可直接替代。",
    [BC],{"estimate_vout_v":3.8/(1+23500/(201*2200))})

add("ldr_bc547","BC547 光感應（亮時點亮）",
    [ic("BC547B","C:LED_K B:BASE E:GND","Q1"),part("R1","680 Ω",("VCC","LED_A")),
     part("D1","紅色 LED",("LED_A","LED_K"),("A","K")),
     part("LDR1","光敏電阻",("VCC","SENSE")),part("R2","10 kΩ",("SENSE","GND")),
     part("R3","4.7 kΩ",("SENSE","BASE")),cap("C1","100 nF")],
    "5 V 供電。亮時 LDR 阻值變小，感測節點升高，NPN 下拉 LED 電流。",
    ["若 VF=2.0 V、VCE(sat)=0.2 V，紅 LED 名義電流約 4.1 mA。",
     "若 LDR=2 kΩ，依 VBE≈0.8 V 算得 IB≈0.53 mA；若 LDR=100 kΩ，在不導通近似下 SENSE≈0.45 V。"],
    "LDR 的阻值和光照度依型號與個體而變；這是亮暗示範，不是精密門檻或實測照度。", [BC])

add("ne555_mono","NE555 單穩態計時",
    [ic("NE555P","GND:GND TRIG:TRIG_N OUT:OUT RESET:VCC CONT:CTRL THRES:TIMING DISCH:TIMING VCC:VCC"),
     part("R1","100 kΩ",("VCC","TIMING")),part("C1","10 µF",("TIMING","GND"),("+","−")),
     part("C2","10 nF",("CTRL","GND")),cap("C3","100 nF"),
     part("R2","10 kΩ",("VCC","TRIG_N"))],
    "5 V 供電；TRIG 平常拉高，以短暫的低脈衝觸發。THRES 與 DISCH 共用定時節點。",
    ["t=ln(3)RC≈1.099 s（R=100 kΩ、C=10 µF）。",
     "TRIG 低脈衝應在定時結束前回到高位。10 µF 若使用極性電容，正端接 TIMING。"],
    "電容漏電、容差及按鍵彈跳會影響實測。此為單穩態，不是 555 無穩態振盪器。",
    [TI("ne555")],{"pulse_ms":1098.612})

add("jk_flipflop","JK 邊緣觸發正反器（除二範例）",
    [ic("SN74LS76AN","CLK1:CLK PRE1_N:VCC CLR1_N:RESET_N J1:VCC VCC:VCC CLK2:GND PRE2_N:VCC CLR2_N:VCC J2:GND Q2_N:- Q2:- K2:GND GND:GND Q1_N:Q_N Q1:Q K1:VCC"),
     cap("C1","100 nF"),part("R1","4.7 kΩ",("VCC","RESET_N"))],
    "第一組 J=K=1，PRE 保持高，CLR 以短暫低電位初始化；之後每個時脈下降緣翻轉 Q。",
    ["J,K=00 保持、01 清除、10 設定、11 翻轉。適用於 PRE/CLR 皆為非作用時。",
     "在連續 3 kHz 時脈下，穩態 Q 為 1.5 kHz。第二組輸入固定，輸出不接。"],
    "不要讓 PRE 與 CLR 同時為低；外部時脈須符合 TTL 電位和時序。機械按鍵時脈先去彈跳。",
    [TI("sn54ls76a")])

add("sr_latch","SR 鎖存器（兩個 NOR，非同步）",
    [ic("SN74LS02N","1Y:Q 1A:R 1B:Q_N 2Y:Q_N 2A:S 2B:Q GND:GND 3A:GND 3B:GND 3Y:- 4A:GND 4B:GND 4Y:- VCC:VCC"),
     cap("C1","100 nF")],
    "兩個 NOR 交叉回授：Q=¬(R∨Q̅)，Q̅=¬(S∨Q)。",
    ["S,R=00 保持、10 設定、01 清除、11 禁止（兩輸出同為低）。",
     "它是非同步 SR latch，不是加時脈的邊緣觸發 flip-flop。未使用的 NOR 輸入接低。"],
    "上電狀態未指定；實作先給一次 R 脈衝初始化。禁止狀態退出後不能保證結果。",
    [TI("sn74ls02")])

add("quartz","Quartz 石英晶體振盪器（Pierce）",
    [ic("74HCU04N","1A:XIN 1Y:RAW 2A:RAW 2Y:CLK 3A:GND 3Y:- GND:GND 4Y:- 4A:GND 5Y:- 5A:GND 6Y:- 6A:GND VCC:VCC"),
     part("R1","1 MΩ（起始值）",("RAW","XIN")),part("R2","330 Ω（起始值）",("RAW","XOUT")),
     part("Y1","8 MHz，CL=12 pF，並聯基頻",("XIN","XOUT")),
     part("C1","18 pF",("XIN","GND")),part("C2","18 pF",("XOUT","GND")),cap("C3","100 nF")],
    "5 V 供電，採非緩衝 74HCU04。第一級作反相放大；第二級隔離外部負載。不可改用 74LS04。",
    ["假設外部總雜散電容 3 pF，CL≈C1C2/(C1+C2)+3 pF=12 pF。",
     "8 MHz 是晶體標稱頻率，不是計算保證值。回授與串聯電阻是原型起始值，非通用規格。"],
    "依選定晶體確認最大 ESR、驅動功率和負阻裕度；必測起振、頻率及不同電壓／溫度，不能當量產設計。",
    ["https://assets.nexperia.com/documents/data-sheet/74HCU04.pdf",
     "https://www.st.com/resource/en/application_note/an2867-oscillator-design-guide-for-stm8afals-stm32-mcus-and-mpus-stmicroelectronics.pdf"],{"load_pf":12})

SEGMENTS="ABCDEFG"
add("ic_7447","7447｜SN74LS47 共陽七段解碼",
    [ic("SN74LS47N","B:B C:C LT_N:VCC BI_RBO_N:BLANK_N RBI_N:VCC D:D A:A GND:GND e:DRV_E d:DRV_D c:DRV_C b:DRV_B a:DRV_A g:DRV_G f:DRV_F VCC:VCC"),
     ic("SA56-11EWA","e:SEG_E d:SEG_D COM:VCC c:SEG_C DP:- b:SEG_B a:SEG_A COM:VCC f:SEG_F g:SEG_G","DS1"),
     *[part(f"R{i}","470 Ω",(f"SEG_{s}",f"DRV_{s}")) for i,s in enumerate(SEGMENTS,1)],
     part("R8","4.7 kΩ",("VCC","BLANK_N")),cap("C1","100 nF")],
    "輸出低有效、開集極。SA56-11EWA 兩個共陽腳（3、8）都接 +5 V，各段各用一顆電阻。",
    ["BCD 0000→abcdef、0001→bc、1000→abcdefg、1001→abcfg。A 是最低有效位。",
     "若 VF≈1.9 V、VOL≈0.3 V，各段約 6.0 mA；這是典型估算，不是保證值。",
     "LT/RBI 為高，BI/RBO 為輸入／輸出共用腳，用電阻上拉，避免強制相接。"],
    "供電名義 5 V。若改共陰極顯示器或不同腳位封裝，不可照接；DP 不使用。",
    [TI("sn74ls47"),"https://www.kingbrightusa.com/images/catalog/SPEC/SA56-11EWA.pdf"])

add("ic_7442","7442｜SN74LS42 BCD 十進位解碼",
    [ic("SN74LS42N","Y0_N:Y0_N Y1_N:Y1_N Y2_N:Y2_N Y3_N:Y3_N Y4_N:Y4_N Y5_N:Y5_N Y6_N:Y6_N GND:GND Y7_N:Y7_N Y8_N:Y8_N Y9_N:Y9_N D:D C:C B:B A:A VCC:VCC"),
     cap("C1","100 nF")],
    "5 V 供電；A 是最低有效位，Yn_N 被選中時為低。",
    ["0000 只有 Y0_N 低；0101 只有 Y5_N 低；1001 只有 Y9_N 低。1010～1111 全高。",
     "用邏輯探棒驗證，若加 LED，LED 與個別限流電阻從 +5 V 接到輸出，使用低有效汲電流。"],
    "A–D 須有明確驅動，不能浮接。與 7447 不同，本電路不直接輸出七段碼。",
    [TI("sn74ls42")])

add("ic_7432","7432｜SN74LS32 OR 閘",
    [ic("SN74LS32N","1A:A 1B:B 1Y:Y 2A:GND 2B:GND 2Y:- GND:GND 3Y:- 3A:GND 3B:GND 4Y:- 4A:GND 4B:GND VCC:VCC"),
     cap("C1","100 nF")],
    "5 V 供電。第一組 OR：A/B 接第 1、2 腳，Y 從第 3 腳取出。",
    ["00→0、01→1、10→1、11→1。其餘三組輸入接地，輸出用不接標記表示。"],
    "實作以邏輯探棒驗證。不要把兩個推挽輸出相接，也不要用 LS 高態直接驅動較重 LED 負載。",
    [TI("sn74ls32")])

add("ic_7404","7404｜SN74LS04 反相器",
    [ic("SN74LS04N","1A:A 1Y:Y 2A:GND 2Y:- 3A:GND 3Y:- GND:GND 4Y:- 4A:GND 5Y:- 5A:GND 6Y:- 6A:GND VCC:VCC"),
     cap("C1","100 nF")],
    "5 V 供電。第一組反相器：輸入 A 接第 1 腳，輸出 Y 從第 2 腳取出。",
    ["A=0→Y=1、A=1→Y=0。其餘五組輸入接地，輸出不接。"],
    "這裡是 74LS04 數位反相器，不是 Quartz 範例用的 74HCU04 線性起振接法。",
    [TI("sn74ls04")])

ALIASES={
 "共集極":"emitter_follower","射極跟隨器":"emitter_follower","bc547 光感應":"ldr_bc547",
 "bc547光感應":"ldr_bc547","ne555 單穩態":"ne555_mono","555 計時":"ne555_mono",
 "jk 正反器":"jk_flipflop","sr 鎖存器":"sr_latch","rs 正反器":"sr_latch",
 "sr 正反器":"sr_latch","quartz 晶體振盪器":"quartz","石英晶體振盪器":"quartz",
 **{n:"ic_"+n for n in ("7447","7442","7432","7404")},
}
def choose(text):
    import re
    text=" ".join(text.strip().lower().split()).strip("。！")
    text=re.sub(r"^(請)?(幫我|给我|給我)?(設計|畫|繪製)(一個|一張)?\s*", "", text)
    return ALIASES.get(text)

add("ne555_astable","NE555 無穩態振盪",
    [ic("NE555P","GND:GND TRIG:TIMING OUT:OUT RESET:VCC CONT:CTRL THRES:TIMING DISCH:DISCH VCC:VCC"),
     part("R1","10 kΩ",("VCC","DISCH")),part("R2","47 kΩ",("DISCH","TIMING")),
     part("C1","10 µF",("TIMING","GND"),("+","−")),part("C2","10 nF",("CTRL","GND")),cap("C3","100 nF")],
    "5 V 供電。TRIG 與 THRES 相接，DISCH 位在兩電阻間；電容反覆充放電。",
    ["高位 tH=ln(2)(RA+RB)C≈395 ms；低位 tL=ln(2)RB C≈326 ms。",
     "週期約 721 ms，頻率 1.39 Hz，高位占空比約 54.8%。"],
    "使用極性電容時正端接定時節點。實測值受容差及晶片閾值影響。",
    [TI("ne555")])
ALIASES["ne555 無穩態"]="ne555_astable"
