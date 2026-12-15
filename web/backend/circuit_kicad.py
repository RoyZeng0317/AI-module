"""Self-contained KiCad schematics: symbols embedded; no external library at export."""
import json
import uuid

def q(x):
    return json.dumps(str(x),ensure_ascii=False)

def uid():
    return str(uuid.uuid4())

def xy(x,y):
    return f"{x:.4f} {y:.4f}"

def label(net,x,y,angle=0):
    align="left" if angle==0 else "right"
    return f'(label {q(net)} (at {xy(x,y)} {angle}) (effects (font (size 1.0 1.0)) (justify {align} bottom)) (uuid {uid()}))'

def wire(x,y,xx,yy):
    return f'(wire (pts (xy {xy(x,y)}) (xy {xy(xx,yy)})) (stroke (width 0) (type default)) (uuid {uid()}))'

def stroke():
    return "(stroke (width 0.254) (type default))"

def line(*pts):
    return "(polyline (pts " + " ".join(f"(xy {xy(*p)})" for p in pts) + ") "+stroke()+" (fill (type none)))"

def box(x,y,w,h):
    return f"(rectangle (start {xy(x,y)}) (end {xy(x+w,y+h)}) {stroke()} (fill (type background)))"

def layout(part,native=False):
    ref=part["ref"]
    names=part["pin_names"]
    n=len(names)
    if n==2 and (ref.startswith(("R","C","Y","LDR","D"))):
        ends=[(-5.08,0,0),(5.08,0,180)]
        show_numbers=False
        if ref.startswith(("R","LDR")):
            ink=box(-2.54,1.27,5.08,-2.54)
            if ref.startswith("LDR"):
                ink+=line((-2.54,4),(-1,2.3))+line((0,4),(1.54,2.3))
        elif ref.startswith("C"):
            ink=line((-.8,2.54),(-.8,-2.54))+line((.8,2.54),(.8,-2.54))
        elif ref.startswith("Y"):
            ink=line((-2.2,2.54),(-2.2,-2.54))+line((2.2,2.54),(2.2,-2.54))+box(-1.27,1.27,2.54,-2.54)
        else:
            ink=line((-1.3,1.35),(-1.3,-1.35),(1.3,0),(-1.3,1.35))+line((1.3,1.4),(1.3,-1.4))
        end_body=2.54 if ref.startswith(("R","LDR")) else .8 if ref.startswith("C") else 2.2 if ref.startswith("Y") else 1.3
        lengths=[5.08-end_body]*2
        return ends, lengths, ink, show_numbers, 2.54
    left=(n+1)//2
    h=(left-1)*1.27+2.54
    ends=[(-10.16,(left-1)*1.27-i*2.54,0) if i<left else
          (10.16,(left-1)*1.27-(n-1-i)*2.54,180) for i in range(n)]
    return ends, [2.54]*n, box(-7.62,h,15.24,-2*h), True, h

def pin_type(part, name):
    if part["ref"]=="J1":
        return ("power_out" if name in ("VCC","GND") else
                "output" if name in ("VIN","A","B","C","D","CLK_IN","TRIG_N","RESET_N","S","R") else "passive")
    ref=part["ref"]
    val=part["value"]
    if not ref.startswith("U"): return "passive"
    if name in ("VCC","GND"): return "power_in"
    if "LS47" in val and (name in "abcdefg" or name=="BI_RBO_N"):
        return "open_collector" if name in "abcdefg" else "bidirectional"
    if name in ("OUT","DISCH","Q1","Q1_N","Q2","Q2_N") or name.startswith("Y") or name.endswith("Y"):
        return "open_collector" if name=="DISCH" else "output"
    return "input"

def make_symbol(part, lib, layout_):
    ends,lens,ink,shown,h=layout_
    name=lib.split(":")[1]
    pin_elements=[]
    for i,((xx,yy,aa),ll,nn) in enumerate(zip(ends,lens,part["pin_names"]),1):
        pin_elements.append(f'(pin {pin_type(part,nn)} line (at {xy(xx,yy)} {aa}) (length {ll:.4f}) '
                            f'(name {q(nn)} (effects (font (size .85 .85)))) '
                            f'(number {q(i)} (effects (font (size .8 .8)))))')
    hid="" if shown else "(pin_numbers hide) (pin_names (offset .55) hide)"
    if shown: hid="(pin_names (offset .55))"
    prefix="".join(i for i in part["ref"] if not i.isdigit())
    return f'''(symbol {q(lib)} {hid} (in_bom yes) (on_board yes)
      (property "Reference" {q(prefix)} (at 0 {h+3:.4f} 0) (effects (font (size 1.27 1.27))))
      (property "Value" {q(part["value"])} (at 0 {h+1:.4f} 0) (effects (font (size 1 1))))
      (symbol {q(name+"_0_1")} {ink})
      (symbol {q(name+"_1_1")} {"".join(pin_elements)}))'''

def build_schematic(result):
    simple=result["kind"] in ("rc_lowpass","rc_highpass","divider")
    root=uid()
    libs, symbols, elements=[],[],[]
    parts=result["parts"]
    if simple:
        local=[dict(p,value=p["formatted_value"],pin_names=["P1","P2"]) for p in parts]
        local.append({"ref":"J1","value":"External interface",
                      "nodes":["VIN","VOUT","GND"],"pin_names":["VIN","VOUT","GND"]})
    else:
        input_extra={"jk_flipflop":{"CLK","RESET_N"},"ne555_mono":{"TRIG_N"}}
        ports=list(dict.fromkeys(["VCC","GND", *result.get("ports",[]),
                    *sorted(input_extra.get(result["kind"],set()))]))
        connector={"ref":"J1","value":"External supply / signals","nodes":ports,
                   "pin_names":["CLK_IN" if n=="CLK" and result["kind"]=="jk_flipflop" else n for n in ports]}
        local=parts+[connector]
    key=result["kind"]
    for i,p in enumerate(local):
        lib=f"AI_Module:{key}_{p['ref']}"
        data=layout(p)
        libs.append(make_symbol(p,lib,data))
        if simple and i < 2:
            x,y,angle=(76.2,50.8,0) if i==0 else (101.6,76.2,270)
        elif simple:
            x,y,angle=165.10,63.50,0
        else:
            x,y,angle=50.8+(i%3)*88.9, 43.18+(i//3)*35.56,0
        h=data[-1]
        props_y=y-h-2.54 if angle==0 else y
        props_x=x if angle==0 else x+10.16
        elem=f'''(symbol (lib_id {q(lib)}) (at {xy(x,y)} {angle}) (unit 1) (in_bom yes) (on_board yes)
          (dnp no) (uuid {uid()})
          (property "Reference" {q(p["ref"])} (at {xy(props_x,props_y)} {90 if angle else 0}) (effects (font (size 1.27 1.27))))
          (property "Value" {q(p["value"])} (at {xy(props_x,props_y-2.54)} {90 if angle else 0}) (effects (font (size 1 1))))
          {"".join(f'(pin {q(k)} (uuid {uid()}))' for k in range(1,len(p["nodes"])+1))}
          (instances (project {q(result["kind"])} (path {q("/"+root)} (reference {q(p["ref"])}) (unit 1)))))'''
        symbols.append(elem)
        if simple and i < 2:
            continue
        for (px,py,aa), net in zip(data[0],p["nodes"]):
            ax,ay=x+px,y-py
            if net is None:
                elements.append(f"(no_connect (at {xy(ax,ay)}) (uuid {uid()}))")
            else:
                bx=ax+(-7.62 if aa==0 else 7.62)
                elements += [wire(ax,ay,bx,ay),label(net,bx,ay,0)]
    if simple:
        elements += [
            wire(55.88,50.8,71.12,50.8),label("VIN",55.88,50.8),
            wire(81.28,50.8,101.6,50.8),wire(101.6,50.8,116.84,50.8),label("VOUT",116.84,50.8),
            wire(101.6,50.8,101.6,71.12),f"(junction (at 101.6 50.8) (diameter 0) (color 0 0 0 0) (uuid {uid()}))",
            wire(101.6,81.28,101.6,91.44),label("GND",101.6,91.44),
        ]
    title=q(result["title"])
    document=f'''(kicad_sch (version 20231120) (generator "ai_module_circuit") (uuid {root}) (paper "{'A4' if len(local)<=9 else 'A3'}")
      (title_block (title {title}))
      (lib_symbols {"".join(libs)})
      {"".join(elements)}{"".join(symbols)}
      (sheet_instances (path "/" (page "1"))))
    '''

    return document,libs

def schematic(result):
    return build_schematic(result)[0]

def symbol_library(symbols):
    entries=[e.replace('(symbol "AI_Module:', '(symbol "',1) for e in symbols]
    return '(kicad_symbol_lib (version 20231120) (generator "ai_module_circuit") '+''.join(entries)+')'

SYMLIB_TABLE='''(sym_lib_table
  (version 7)
  (lib (name "AI_Module")(type "KiCad")(uri "${KIPRJMOD}/AI_Module.kicad_sym")(options "")(descr "AI-module reference symbols"))
)
'''

def bundle(result):
    """Return the native KiCad document and a reproducible project folder ZIP."""
    from io import BytesIO
    from zipfile import ZipFile, ZIP_DEFLATED
    name=result["kind"]
    document,symbols=build_schematic(result)
    handle=BytesIO()
    with ZipFile(handle,"w",compression=ZIP_DEFLATED) as z:
        z.writestr(name+".kicad_sch",document)
        z.writestr(name+".kicad_pro","{}\n")
        z.writestr("AI_Module.kicad_sym",symbol_library(symbols))
        z.writestr("sym-lib-table",SYMLIB_TABLE)
    return document,handle.getvalue()
