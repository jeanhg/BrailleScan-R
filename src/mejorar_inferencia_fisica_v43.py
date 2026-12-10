"""BrailleScan-R | Fase 06: comparación exploratoria de inferencia física.
Conserva pesos y datos. Sólo los cinco recortes diagnósticos ya abiertos.
Requiere reconstruir_documentos_v43.py en la misma carpeta.
No es calibración, prueba final ni evidencia de generalización.
"""
import argparse
import gc
import hashlib
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import sys
import uuid

import pandas as pd
from PIL import Image, ImageDraw, ImageOps
import reconstruir_documentos_v43 as r

PILOT_ID = "20261209T050932Z_e4e59e"
PILOT_HASH = "ffaf6dfb0b2a30e4802013b386a27b55b3fd3b6de685dfca8d489f001f6e6264"
PILOT_INTEGRITY = "b7b8f95016944a17502d66186ae2f91cb9cc95579e064d36138781839d3b7c86"
PHASE5_ID = "20261209T225255Z_a09442"
SCALES = (1.0, .75, .5, .25, .125)
PREPROCESS = ("original", "autocontrast")
THRESHOLDS = (.25, .10)
MATCH_IOU = .5

def verify_pilot(work, root):
    rel = Path("02_Entrenamiento")/"pilot_v41_windows"/PILOT_ID
    pilot = work/rel
    if not (pilot/"PILOT_COMPLETE.json").is_file():
        pilot = root/rel
    s = r.read(pilot/"PILOT_COMPLETE.json")
    r.require(s["status"]=="PILOT_COMPLETE" and s["run_id"]==PILOT_ID and s["weights_sha256"]==PILOT_HASH and s["integrity_sha256"]==PILOT_INTEGRITY, "Piloto no coincide")
    r.require(r.sha(pilot/"integrity_sha256.json")==PILOT_INTEGRITY,"Sello piloto distinto")
    hashes = r.read(pilot/"integrity_sha256.json")
    w = pilot/"yolo"/"weights"/"best.pt"
    r.require(hashes["yolo/weights/best.pt"]==PILOT_HASH and r.sha(w)==PILOT_HASH, "Pesos piloto distintos")
    return w

def read_cases(work, root):
    w, manifest, gt = r.verify(work,root)
    p5=work/"05_Reconstruccion_v43"/"runs"/PHASE5_ID/"RECONSTRUCTION_DEVELOPMENT_COMPLETE.json"
    e=r.read(p5)
    r.require(e["status"]=="RECONSTRUCTION_DEVELOPMENT_COMPLETE" and e["dataset_id"]==r.DATASET_ID and e["weights_sha256"]==r.WEIGHTS_SHA and e["pages"]==69, "Fase 05 distinta o incompleta")
    cases=[]
    d=manifest[manifest.split=="diagnostic"]
    r.require(len(d)==5 and set(d.source)=={"Filipino_Grade1_Braille"},"Diagnóstico no autorizado")
    for i,row in enumerate(d.itertuples(index=False),1):
        old=PurePosixPath(row.abs_path)
        r.require(old.is_relative_to(r.ORIGINAL),"Ruta inesperada")
        p=r.safe(root,old.relative_to(r.ORIGINAL).as_posix())
        r.require(r.sha(p)==row.sha256,"Imagen alterada: "+row.id)
        with Image.open(p) as raw:
            r.require(raw.getexif().get(274,1) in (None,1),"Orientación inesperada")
            im=raw.convert("RGB")
        r.require(im.size==(int(row.width),int(row.height)) and hashlib.sha256(im.tobytes()).hexdigest()==row.rgb_sha256,"Píxeles alterados")
        boxes=gt[row.id]
        r.require(all(0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1 and 1<=int(b[4])<=63 for b in boxes),"Caja de referencia inválida")
        cases.append(dict(case=i,id=row.id,im=im,gt=[dict(box=b[:4],mask=int(b[4])) for b in boxes]))
    r.require(sum(len(c["gt"]) for c in cases)==8,"Número de celdas distinto")
    return w,cases

def prepare(im, scale, preprocess):
    # Todo el original se conserva; no se recorta usando la anotación.
    # Reducir sobre lienzo 512 permite probar si el objeto era demasiado grande.
    r.require(scale in SCALES and preprocess in PREPROCESS,"Configuración no prevista")
    if preprocess=="autocontrast":
        y,cb,cr=im.convert("YCbCr").split()
        im=Image.merge("YCbCr",(ImageOps.autocontrast(y,cutoff=1),cb,cr)).convert("RGB")
    ratio=r.TILE*scale/max(im.size)
    w,h=max(1,round(im.width*ratio)),max(1,round(im.height*ratio))
    ox,oy=(r.TILE-w)//2,(r.TILE-h)//2
    canvas=Image.new("RGB",(r.TILE,r.TILE),(230,230,230))
    canvas.paste(im.resize((w,h),Image.Resampling.LANCZOS),(ox,oy))
    return canvas,(ox,oy,w,h)

def backproject(b,geom):
    a,y,c,d=map(float,b);ox,oy,w,h=geom
    if c<=ox or d<=oy or a>=ox+w or y>=oy+h:return None
    q=[max(0,(a-ox)/w),max(0,(y-oy)/h),min(1,(c-ox)/w),min(1,(d-oy)/h)]
    return q if q[0]<q[2] and q[1]<q[3] else None

def infer(model,im,scale,preprocess,conf):
    image,geom=prepare(im,scale,preprocess)
    result=model.predict(image,imgsz=768,device=0,conf=conf,iou=.5,max_det=2000,verbose=False)[0]
    cells=[]
    for box,score,cls in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist(),result.boxes.cls.cpu().tolist()):
        mask=int(cls)+1
        r.require(1<=mask<=63,"Clase inesperada")
        q=backproject(box,geom)
        if q:cells.append(dict(box=q,mask=mask,confidence=float(score),view=0))
    return r.merge(cells)

def max_matches(pred,gt,match_mask=True):
    # Emparejamiento uno a uno por cardinalidad máxima, sin dobles aciertos.
    graph=[]
    for p in pred:
        opts=[(r.iou(p["box"],g["box"]),j) for j,g in enumerate(gt)
              if (not match_mask or p["mask"]==g["mask"]) and r.iou(p["box"],g["box"])>=MATCH_IOU]
        graph.append([j for _,j in sorted(opts,reverse=True)])
    matched={}
    def augment(i,visited):
        for j in graph[i]:
            if j in visited:continue
            visited.add(j)
            if j not in matched or augment(matched[j],visited):
                matched[j]=i
                return True
        return False
    for i in range(len(pred)):augment(i,set())
    return len(matched)

def metrics(case,pred):
    gt=case["gt"]
    ref=r.mask_sequence(r.layout(gt,*case["im"].size))
    obs=r.mask_sequence(r.layout(pred,*case["im"].size))
    tp=max_matches(pred,gt)
    loc=max_matches(pred,gt,False)
    return dict(case=case["case"],id=case["id"],reference=len(gt),predicted=len(pred),
                TP=tp,FP=len(pred)-tp,FN=len(gt)-tp,localized=loc,
                mask_edits=r.distance(ref,obs),exact_sequence=int(ref==obs),
                reference_masks=" ".join(map(str,ref)),predicted_masks=" ".join(map(str,obs)))

def preview(case,pred,path):
    im=case["im"].copy()
    d=ImageDraw.Draw(im)
    for g in case["gt"]:
        a,b,c,e=g["box"];box=(a*im.width,b*im.height,c*im.width,e*im.height)
        d.rectangle(box,outline="#00bd46",width=3)
        d.text((box[0],max(0,box[1]-14)),str(g["mask"]),fill="black",stroke_width=2,stroke_fill="white")
    second=r.annotate(case["im"],r.layout(pred,*case["im"].size))
    # Normalizar sólo tamaño de visualización, no entradas a YOLO.
    im.thumbnail((480,480));second.thumbnail((480,480))
    combined=Image.new("RGB",(im.width+second.width,max(im.height,second.height)+26),"white")
    combined.paste(im,(0,26));combined.paste(second,(im.width,26))
    draw=ImageDraw.Draw(combined);draw.text((8,5),"Referencia",fill="black");draw.text((im.width+8,5),"Prediccion",fill="black")
    combined.save(path,quality=90)

def summarize(df):
    records=[]
    for (model,scale,preprocess,conf),g in df.groupby(["model","scale","preprocess","confidence"],sort=False):
        tp,fp,fn=(int(g[c].sum()) for c in ("TP","FP","FN"))
        n=int(g.reference.sum());pred=int(g.predicted.sum())
        records.append(dict(model=model,scale=scale,preprocess=preprocess,confidence=conf,images=len(g),reference=n,predicted=pred,
            TP=tp,FP=fp,FN=fn,localized=int(g.localized.sum()),
            precision=tp/pred if pred else 0,recall=tp/n,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
            mask_edits=int(g.mask_edits.sum()),mask_error_rate=float(g.mask_edits.sum()/n),exact_sequences=int(g.exact_sequence.sum())))
    return pd.DataFrame(records).sort_values(["f1","mask_error_rate","FP","confidence","scale","preprocess","model"],
                                               ascending=[False,True,True,False,False,False,True]).reset_index(drop=True)

def self_test():
    im=Image.new("RGB",(800,400),"gray")
    canvas,geom=prepare(im,.5,"original")
    assert canvas.size==(512,512) and geom==(128,192,256,128)
    assert backproject([128,192,384,320],geom)==[0,0,1,1]
    assert backproject([1,1,10,10],geom) is None
    p=dict(box=[.1,.1,.2,.2],mask=1,confidence=.8,view=0)
    q=dict(box=[.1,.1,.2,.2],mask=2,confidence=.9,view=0)
    assert max_matches([p,p],[p])==1
    assert max_matches([q],[p])==0 and max_matches([q],[p],False)==1
    case=dict(case=1,id="test",im=im,gt=[p])
    m=metrics(case,[p]); assert m["TP"]==1 and m["mask_edits"]==0
    assert metrics(case,[])["FN"]==1
    assert prepare(im,.25,"autocontrast")[0].size==(512,512)
    print("PASS: escala, geometría, contraste, emparejamiento y métricas.")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-root",type=Path,default=Path.home()/"BrailleScan_R_local")
    ap.add_argument("--root",type=Path,default=Path(r"H:\Mi unidad\BrailleScan-R"))
    ap.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    if args.self_test:self_test();return
    work,root=args.work_root.resolve(),args.root.resolve()
    w,cases=read_cases(work,root)
    pilot=verify_pilot(work,root)
    from ultralytics import YOLO
    import ultralytics,torch
    r.require(ultralytics.__version__==r.VERSION and torch.cuda.is_available(),"Entorno CUDA original requerido")
    out=work/"06_Mejora_Fisica_v43"/"runs"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:6])
    out.mkdir(parents=True,exist_ok=False)
    previews=out/"previews";previews.mkdir()
    results=[];predictions={}
    models={"desarrollo_v43":w,"piloto_v41":pilot}
    for name,weights in models.items():
        model=YOLO(str(weights))
        r.require(model.names=={i:f"mask_{i+1:02d}" for i in range(63)},"Mapa de clases distinto")
        for scale,process,conf in itertools.product(SCALES,PREPROCESS,THRESHOLDS):
            key=(name,scale,process,conf)
            predictions[key]=[]
            for case in cases:
                pred=infer(model,case["im"],scale,process,conf)
                predictions[key].append(pred)
                results.append(dict(model=name,scale=scale,preprocess=process,confidence=conf,**metrics(case,pred)))
            print(f"{name:17s} escala={scale:.3f} {process:8s} conf={conf:.2f} | aciertos {sum(z['TP'] for z in results[-5:])}/8",flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
    df=pd.DataFrame(results)
    summary=summarize(df)
    r.require(len(df)==200 and len(summary)==40,"Experimentos incompletos")
    base=summary[(summary.model=="desarrollo_v43")&(summary.scale==1)&(summary.preprocess=="original")&(summary.confidence==.25)].iloc[0]
    compatible=int(base.predicted)==3 and int(base.mask_edits)==8
    top=summary.iloc[0]
    df.to_csv(out/"physical_cases.csv",index=False,encoding="utf-8-sig")
    summary.to_csv(out/"physical_comparison.csv",index=False,encoding="utf-8-sig")
    detail={}
    # Baseline y mejor combinación por modelo, además de la candidata global.
    top_keys=[("baseline",base),("candidate",top)]
    for name in models:
        top_keys.append((name,summary[summary.model==name].iloc[0]))
    for label,row in top_keys:
        key=(str(row.model),float(row.scale),str(row.preprocess),float(row.confidence))
        d=previews/label;d.mkdir()
        detail[label]=[]
        for case,pred in zip(cases,predictions[key]):
            preview(case,pred,d/f"case_{case['case']:02d}.jpg")
            detail[label].append(dict(case=case["case"],id=case["id"],reference=case["gt"],predictions=pred))
    r.write(out/"selected_predictions.json",detail)
    def record(row):
        return json.loads(row.to_json())
    improved=bool(compatible and top.f1>base.f1)
    r.write(out/"PHYSICAL_DEVELOPMENT_COMPLETE.json",dict(status="PHYSICAL_DEVELOPMENT_COMPLETE",phase5_run=PHASE5_ID,
        dataset_id=r.DATASET_ID,experiments=40,crops=5,reference_cells=8,baseline_reproduced=compatible,
        baseline=record(base),exploratory_candidate=record(top),improved_on_diagnostic_only=improved,
        weights_sha256={"piloto_v41":PILOT_HASH,"desarrollo_v43":r.WEIGHTS_SHA},
        ready_for_final_evaluation=False,ready_for_risk=False,ready_for_publication=False,
        limitations=["Configuración seleccionada sobre los mismos cinco recortes; no es validación independiente.",
        "No demuestra generalización a páginas físicas ni a otros dispositivos.",
        "No estima riesgo calibrado ni permite afirmar superioridad científica. No se abrieron particiones reservadas.",
        "Si la línea base no coincide con fase 05, revisar diferencia de entorno antes de interpretar mejoras."]))
    print("\nMEJORES CONFIGURACIONES (desarrollo):")
    print(summary.head(8).to_string(index=False))
    print("Baseline fase 05 reproducida:",compatible)
    print("SALIDA:",out)

if __name__=="__main__":
    try:main()
    except Exception as e:
        print("DETENIDO:",e,file=sys.stderr);sys.exit(1)
