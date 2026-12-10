"""BrailleScan-R: reconstrucción experimental de páginas (desarrollo v4.3).
No entrenamiento, no test, no calibración. Usa exclusivamente la corrida sellada.
Python 3.12 y dependencias de la .venv existente.
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import random
import statistics as st
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["WANDB_MODE"] = "disabled"
os.environ["COMET_MODE"] = "DISABLED"
import pandas as pd
from PIL import Image, ImageDraw

DATASET_ID = "20261209T173121Z_3750c5"
WEIGHTS_SHA = "2e35afb8ada027ba47c7cda465b3e1036c1df1bedaa5707aad6005af0c4dd49e"
TRAIN_INT = "cae86ad8a8aa7d19a8ec17d457638ae11416a96be3c64d82328c11d59f00efc8"
PHASE1 = "20261208T182034Z_28163e"
PHASE1_INT = "578529903413316dc57175227abf56b4fee06e4eabae49ebeb1696540919106a"
ORIGINAL = PurePosixPath("/content/drive/MyDrive/BrailleScan-R")
TILE = 512
PAGE_WIDTH = 1536
STRIDE = round(TILE * .65)
CONF = .25  # Umbral fijo exploratorio; NO calibrado.
NMS_IOU = .45
VERSION = "8.4.219"

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))

def write(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

def safe(base, rel):
    p = PurePosixPath(str(rel))
    require(p.parts and not p.is_absolute() and ".." not in p.parts and not any(":" in z or chr(92) in z for z in p.parts), "Ruta insegura")
    dest = Path(base).joinpath(*p.parts)
    require(dest.resolve().is_relative_to(Path(base).resolve()), "Ruta fuera de origen")
    return dest

def verify(work, root):
    train = work / "02_Entrenamiento" / "desarrollo_v43" / (DATASET_ID + "_s42_e20")
    data = work / "04_Consolidacion_v43" / "desarrollo" / DATASET_ID
    status = read(train / "DEVELOPMENT_TRAINING_COMPLETE.json")
    require(status["status"] == "DEVELOPMENT_TRAINING_COMPLETE" and status["dataset_id"] == DATASET_ID and status["epochs_executed"] == 20 and status["ready_for_reconstruction_development"] is True, "Entrenamiento no confirmado")
    require(status["weights_sha256"] == WEIGHTS_SHA and status["integrity_sha256"] == TRAIN_INT, "Corrida distinta")
    require(sha(train / "integrity_sha256.json") == TRAIN_INT, "Sello de entrenamiento distinto")
    for rel, digest in read(train / "integrity_sha256.json").items():
        require(sha(safe(train, rel)) == digest, "Artefacto modificado: " + rel)
    weights = train / "yolo" / "weights" / "best.pt"
    require(sha(weights) == WEIGHTS_SHA, "Pesos inesperados")
    ds = read(data / "DEV_DATASET_READY.json")
    contract = read(train / "training_contract.json")
    require(ds["status"] == "DEV_DATASET_READY" and ds["integrity_sha256"] == contract["dataset_integrity_sha256"], "Dataset diferente")
    require(sha(data / "integrity.json") == ds["integrity_sha256"], "Sello dataset distinto")
    for rel, digest in read(data / "integrity.json").items():
        require(sha(safe(data, rel)) == digest, "Insumo modificado: " + rel)
    m = pd.read_csv(data / "manifest.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    require(m.id.is_unique, "IDs duplicados")
    selected = m[m.split.isin(["val", "diagnostic"])].copy()
    require(selected.groupby(["split", "source"]).size().to_dict() == {
        ("val", "Sintetico_Espanol_v4"):60, ("val", "Sintetico_Patrones_v41"):4,
        ("diagnostic", "Filipino_Grade1_Braille"):5}, "Selección no autorizada")
    p1 = root / "01_Datasets" / "processed_v41" / "runs" / PHASE1
    require(sha(p1 / "integrity_sha256.json") == PHASE1_INT, "Sello de origen distinto")
    require(sha(p1 / "pilot_boxes.json") == read(p1 / "integrity_sha256.json")["pilot_boxes.json"], "Anotaciones piloto modificadas")
    all_pilot = read(p1 / "pilot_boxes.json")  # Exclusivamente train/val piloto, no roles reservados.
    boxes = {i:all_pilot[i] for i in selected.id}
    del all_pilot
    for r in selected.itertuples(index=False):
        require(len(boxes[r.id]) == int(r.num_boxes), "Cantidad de cajas distinta")
    return weights, selected, boxes

def intervals(n):
    return [0] if n <= TILE else sorted(set(list(range(0, n-TILE+1, STRIDE)) + [n-TILE]))

def view_images(im, whole):
    if whole:
        scale = min(TILE/im.width, TILE/im.height)
        w, h = max(1, round(im.width*scale)), max(1, round(im.height*scale))
        ox, oy = (TILE-w)//2, (TILE-h)//2
        patch = Image.new("RGB", (TILE,TILE), (230,230,230))
        patch.paste(im.resize((w,h), Image.Resampling.LANCZOS), (ox,oy))
        yield patch, (ox,oy,w,h), (0,0,w,h), (False,False,False,False)
    else:
        w, h = PAGE_WIDTH, max(1, round(im.height*PAGE_WIDTH/im.width))
        scaled = im.resize((w,h), Image.Resampling.LANCZOS)
        for y in intervals(h):
            for x in intervals(w):
                x2,y2 = min(x+TILE,w),min(y+TILE,h)
                patch = Image.new("RGB",(TILE,TILE),(230,230,230))
                patch.paste(scaled.crop((x,y,x2,y2)))
                yield patch, (0,0,w,h), (x,y,x2,y2), (x>0,y>0,x2<w,y2<h)

def project_box(box, geom, rect, internal):
    a,b,c,d = box
    ox,oy,w,h = geom
    x,y,x2,y2 = rect
    rw,rh = x2-x,y2-y
    if c<=ox or d<=oy or a>=ox+rw or b>=oy+rh:
        return None
    # Descartar truncamientos en bordes internos; el solapamiento da otra vista completa.
    if any(flag and dist<=3 for flag,dist in zip(internal,(a-ox,b-oy,ox+rw-c,oy+rh-d))):
        return None
    q = (max(0,x+a-ox)/w,max(0,y+b-oy)/h,min(w,x+c-ox)/w,min(h,y+d-oy)/h)
    return q if q[0]<q[2] and q[1]<q[3] else None

def iou(a,b):
    inter = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union else 0

def merge(cells):
    kept = []
    for c in sorted(cells, key=lambda q:(-q["confidence"],q["view"],q["mask"])):
        hit = next((k for k in kept if iou(c["box"],k["box"])>=NMS_IOU),None)
        if hit is None:
            kept.append({**c,"alternative_masks":[]})
        elif c["mask"] != hit["mask"]:
            hit["alternative_masks"] = sorted(set(hit["alternative_masks"]+[c["mask"]]))
    return kept

def infer(model, im, whole):
    cells = []
    views = list(view_images(im,whole))
    for start in range(0,len(views),4):
        group = views[start:start+4]
        results = model.predict([v[0] for v in group],imgsz=768,batch=4,device=0,
                                conf=CONF,iou=.5,max_det=2000,verbose=False)
        require(len(results)==len(group),"Cantidad de resultados inesperada")
        for j,(result,(_,geom,rect,internal)) in enumerate(zip(results,group)):
            for box,score,cls in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist(),result.boxes.cls.cpu().tolist()):
                mask=int(cls)+1
                require(1<=mask<=63,"Clase fuera del mapa")
                q=project_box(box,geom,rect,internal)
                if q:
                    cells.append(dict(box=list(q),mask=mask,confidence=float(score),view=start+j))
    return merge(cells),len(views),len(cells)

def layout(cells, width, height):
    if not cells:
        return []
    def pos(c):
        a,b,d,e=c["box"]
        return ((a+d)*width/2,(b+e)*height/2,(d-a)*width,(e-b)*height)
    points=[(c,*pos(c)) for c in cells]
    mh=st.median(p[4] for p in points)
    mw=st.median(p[3] for p in points)
    # Estimar inclinación local sin usar etiquetas; robusto a perspectiva suave.
    slopes=[]
    for i,p in enumerate(points):
        candidates=[q for q in points if .7*mw<=q[1]-p[1]<=2.8*mw and abs(q[2]-p[2])<.35*mh]
        if candidates:
            q=min(candidates,key=lambda q:q[1]-p[1])
            slopes.append((q[2]-p[2])/(q[1]-p[1]))
    slope=max(-.25,min(.25,st.median(slopes))) if slopes else 0
    ordered=sorted(points,key=lambda p:(p[2]-slope*p[1],p[1]))
    lines=[]
    for p in ordered:
        y=p[2]-slope*p[1]
        eligible=[(abs(y-st.median(q[2]-slope*q[1] for q in line)),i) for i,line in enumerate(lines)]
        if eligible and min(eligible)[0]<=.45*mh:
            lines[min(eligible)[1]].append(p)
        else:
            lines.append([p])
    lines.sort(key=lambda line:st.median(p[2]-slope*p[1] for p in line))
    for line in lines:
        line.sort(key=lambda p:p[1])
    gaps=[b[1]-a[1] for line in lines for a,b in zip(line,line[1:]) if .7*mw<=b[1]-a[1]<=2.6*mw]
    pitch=st.median(gaps) if gaps else 1.3*mw
    out=[]
    for line in lines:
        row=[]
        for i,p in enumerate(line):
            if i and p[1]-line[i-1][1]>1.55*pitch:
                row.append(None)  # Espacio estimado, puede corresponder a celdas omitidas.
            row.append(p[0])
        out.append(row)
    return out

def unicode_rows(rows):
    return "\n".join("".join(chr(0x2800+c["mask"]) if c else " " for c in row) for row in rows)

def mask_sequence(rows):
    return [c["mask"] for row in rows for c in row if c]

def dm(s): return sum(1<<(int(x)-1) for x in s)
LETTERS=dict(zip("abcdefghijklmnopqrstuvwxyz",("1","12","14","145","15","124","1245","125","24","245","13","123","134","1345","135","1234","12345","1235","234","2345","136","1236","2456","1346","13456","1356")))
ES={**LETTERS,"ñ":"12456","á":"12356","é":"2346","í":"34","ó":"346","ú":"23456","ü":"1256",
    ".":"3",",":"2",";":"23",":":"25","-":"36","(":"126",")":"345"}
BACK={dm(v):k for k,v in ES.items()}
DIGITS={dm(LETTERS[k]):str(i) for k,i in zip("abcdefghij",(1,2,3,4,5,6,7,8,9,0))}
CAP,NUM=dm("46"),dm("3456")
QUESTION,EXCLAM,QUOTE=dm("26"),dm("235"),dm("236")

def decode_es(rows):
    # Reproduce sólo la signografía básica del generador v4.1; no traductor oficial.
    out=[]; cap=False; numeric=False; question=False; exclam=False; quote=False
    warnings=[]
    for ri,row in enumerate(rows):
        if ri and out and out[-1]!=" ":
            out.append(" ")
            if cap: warnings.append("Prefijo de mayúscula sin letra al fin de línea");out.append("�")
            cap=False;numeric=False
        for c in row:
            if c is None:
                if cap: warnings.append("Prefijo de mayúscula sin letra antes de espacio");out.append("�")
                out.append(" ");cap=False;numeric=False;continue
            m=c["mask"]
            if c.get("alternative_masks"):
                warnings.append(f"Máscaras alternativas: {m} / {c['alternative_masks']}")
            if m==CAP:
                if cap: warnings.append("Prefijo de mayúscula repetido");out.append("�")
                cap=True;numeric=False;continue
            if m==NUM:
                if numeric or cap: warnings.append("Prefijo numérico ambiguo");out.append("�")
                numeric=True;cap=False;continue
            if numeric and m in DIGITS:
                out.append(DIGITS[m]);continue
            numeric=False
            if m==QUESTION:
                ch="?" if question else "¿";question=not question
            elif m==EXCLAM:
                ch="!" if exclam else "¡";exclam=not exclam
            elif m==QUOTE:
                ch="»" if quote else "«";quote=not quote
                warnings.append("Comilla ambigua")
            else:
                ch=BACK.get(m,"�")
                if ch=="�":warnings.append(f"Máscara sin decodificación: {m}")
            if cap:
                if not ch.isalpha():warnings.append("Mayúscula antes de signo");out.append("�")
                ch=ch.upper();cap=False
            out.append(ch)
    if cap: warnings.append("Prefijo de mayúscula al final");out.append("�")
    if question or exclam or quote: warnings.append("Signos de apertura/cierre no emparejados")
    return "".join(out),warnings

def val_texts():
    # Se reproduce SOLO val del generador v4.1, nunca se materializan textos test.
    subjects=["La huerta","El mercado","La cooperativa","El puerto","El aula"]
    actions=["distribuye productos","prepara un recorrido"]
    extras=["El azúcar se guarda en frascos.","La brújula indica el norte.","¿Dónde está el balcón?","El césped crece junto al río."]
    combos=list(itertools.product(subjects,actions))
    random.Random(43).shuffle(combos)
    return {f"Sintetico_Espanol_v4/val_{j:03d}":f"{s} {a}. "+" ".join(extras[(j+i)%4] for i in range(4))+f" Número {j+1}." for j,(s,a) in enumerate(combos)}

def distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):
            cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+int(x!=y)))
        prev=cur
    return prev[-1]

def annotate(im,rows):
    canvas=im.copy()
    draw=ImageDraw.Draw(canvas)
    for row in rows:
        for c in row:
            if not c:continue
            a,b,d,e=c["box"]
            box=(a*im.width,b*im.height,d*im.width,e*im.height)
            color="orange" if c["alternative_masks"] or c["confidence"]<.5 else "lime"
            draw.rectangle(box,outline=color,width=max(1,round(im.width/800)))
            draw.text((box[0],max(0,box[1]-11)),str(c["mask"]),fill="red",stroke_width=1,stroke_fill="white")
    return canvas

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-root",type=Path,default=Path.home()/"BrailleScan_R_local")
    ap.add_argument("--root",type=Path,default=Path(r"H:\Mi unidad\BrailleScan-R"))
    ap.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    if args.self_test:
        self_test();return
    work,root=args.work_root.resolve(),args.root.resolve()
    weights,selected,gt=verify(work,root)
    texts=val_texts()
    # Contrastar las referencias generadas con las huellas existentes antes de inferir.
    for r in selected[selected.source=="Sintetico_Espanol_v4"].itertuples(index=False):
        require(r.group_id in texts and hashlib.sha256(texts[r.group_id].encode()).hexdigest()==r.text_sha256,"Referencia sintética no coincide: "+r.id)
    import torch,ultralytics
    from ultralytics import YOLO
    require(ultralytics.__version__==VERSION and torch.cuda.is_available(),"Usa entorno CUDA original")
    model=YOLO(str(weights))
    require(model.names=={i:f"mask_{i+1:02d}" for i in range(63)},"Mapa del modelo distinto")
    out=work/"05_Reconstruccion_v43"/"runs"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:6])
    out.mkdir(parents=True,exist_ok=False)
    (out/"pages").mkdir()
    records=[]
    for idx,r in enumerate(selected.itertuples(index=False),1):
        old=PurePosixPath(r.abs_path)
        require(old.is_relative_to(ORIGINAL),"Ruta ajena al repositorio")
        path=safe(root,old.relative_to(ORIGINAL).as_posix())
        require(sha(path)==r.sha256,"Original cambiado: "+r.id)
        with Image.open(path) as raw:
            require(raw.getexif().get(274,1) in (None,1),"Orientación inesperada")
            im=raw.convert("RGB")
        require(im.size==(int(r.width),int(r.height)) and hashlib.sha256(im.tobytes()).hexdigest()==r.rgb_sha256,"Píxeles distintos")
        diagnostic=r.split=="diagnostic"
        cells,views,raw_count=infer(model,im,diagnostic)
        lines=layout(cells,*im.size)
        seq=mask_sequence(lines)
        truth=gt[r.id]
        # El generador guarda cajas en orden exacto de lectura. Para recortes físicos,
        # referencias geométricas (no transcripción humana ni documento independiente).
        ref_seq=([int(b[4]) for b in truth] if not diagnostic else
                 mask_sequence(layout([dict(box=b[:4],mask=int(b[4])) for b in truth],*im.size)))
        err=distance(ref_seq,seq)
        filename=f"{idx:03d}_{hashlib.sha256(r.id.encode()).hexdigest()[:10]}"
        page=out/"pages"/filename;page.mkdir()
        (page/"braille_unicode.txt").write_text(unicode_rows(lines),encoding="utf-8")
        annotate(im,lines).save(page/"detecciones.jpg",quality=90)
        write(page/"cells.json",dict(id=r.id,source=r.source,split=r.split,width=im.width,height=im.height,
                                     lines=lines,reference_nonblank=ref_seq))
        rec=dict(id=r.id,source=r.source,split=r.split,group_id=r.group_id,page_folder=filename,views=views,
                 raw_detections=raw_count,predicted_cells=len(seq),reference_cells=len(ref_seq),
                 mask_edits=err,mask_error_rate=err/len(ref_seq),spanish_chars=None,spanish_edits=None,spanish_words=None,spanish_word_edits=None)
        if r.source=="Sintetico_Espanol_v4":
            pred,warnings=decode_es(lines);ref=texts[r.group_id]
            (page/"texto_es_experimental.txt").write_text(pred,encoding="utf-8")
            (page/"referencia_es_sintetica.txt").write_text(ref,encoding="utf-8")
            write(page/"decoder_warnings.json",warnings)
            rec.update(spanish_chars=len(ref),spanish_edits=distance(ref,pred),
                       spanish_words=len(ref.split()),spanish_word_edits=distance(ref.split(),pred.split()))
        records.append(rec)
        print(f"[{idx}/69] {r.source} | celdas {len(seq)}/{len(ref_seq)} | error máscaras {err/len(ref_seq):.1%}",flush=True)
        pd.DataFrame(records).to_csv(out/"page_metrics.csv",index=False,encoding="utf-8-sig")
    df=pd.DataFrame(records)
    summary=[]
    for source,g in df.groupby("source"):
        s=dict(source=source,originals=len(g),groups=g.group_id.nunique(),reference_cells=int(g.reference_cells.sum()),
               predicted_cells=int(g.predicted_cells.sum()),mask_edits=int(g.mask_edits.sum()),
               mask_error_rate=float(g.mask_edits.sum()/g.reference_cells.sum()),spanish_CER=None,spanish_WER=None)
        if g.spanish_chars.notna().any():
            s.update(spanish_CER=float(g.spanish_edits.sum()/g.spanish_chars.sum()),
                     spanish_WER=float(g.spanish_word_edits.sum()/g.spanish_words.sum()))
        summary.append(s)
    pd.DataFrame(summary).to_csv(out/"reconstruction_metrics.csv",index=False,encoding="utf-8-sig")
    write(out/"RECONSTRUCTION_DEVELOPMENT_COMPLETE.json",dict(status="RECONSTRUCTION_DEVELOPMENT_COMPLETE",dataset_id=DATASET_ID,weights_sha256=WEIGHTS_SHA,
         pages=len(df),confidence=CONF,nms_iou=NMS_IOU,ready_for_final_evaluation=False,ready_for_risk=False,ready_for_publication=False,
         limitations=["Sólo desarrollo; datos previamente expuestos al piloto.","64 sintéticos y 5 recortes físicos; no evalúa generalización física.",
                      "Orden y espacios estimados; sin corrección lingüística ni calibración.","CER/WER sólo sobre textos sintéticos; patrones físicos sin referencias textuales.",
                      "Las capturas sintéticas comparten documentos; métricas por captura, no muestras independientes.",
                      "Decodificador limitado al alfabeto y signos básicos del generador; no conformidad braille integral."],
         metrics=summary))
    print(pd.DataFrame(summary).to_string(index=False))
    print("SALIDA:",out)

def self_test():
    assert intervals(1536)==[0,333,666,999,1024]
    assert project_box((10,20,30,40),(0,0,1536,2048),(333,0,845,512),(True,False,True,True))==(343/1536,20/2048,363/1536,40/2048)
    assert project_box((1,20,30,40),(0,0,1536,2048),(333,0,845,512),(True,False,True,True)) is None
    c=lambda m,x,y,score=.9:dict(mask=m,box=[x,y,x+.02,y+.04],confidence=score,view=0)
    data=[c(dm("1"),.1,.1),c(dm("12"),.13,.1),c(dm("14"),.19,.1),c(dm("145"),.1,.18)]
    assert mask_sequence(layout(data,1000,1000))==[dm("1"),dm("12"),dm("14"),dm("145")]
    assert len(merge([data[0],c(2,.1,.1,.8)]))==1
    assert merge([data[0],c(2,.1,.1,.8)])[0]["alternative_masks"]==[2]
    assert decode_es([[{"mask":CAP},{"mask":dm("1")},None,{"mask":NUM},{"mask":dm("1")},{"mask":dm("245")} ]])[0]=="A 10"
    assert decode_es([[{"mask":QUESTION},{"mask":dm("1")},{"mask":QUESTION}]])[0]=="¿a?"
    assert distance("abc","adc")==1
    print("PASS: geometría, combinación de mosaicos, orden, Unicode, decodificador y distancia.")

if __name__=="__main__":
    try: main()
    except Exception as e:
        print("DETENIDO:",e,file=sys.stderr);sys.exit(1)
