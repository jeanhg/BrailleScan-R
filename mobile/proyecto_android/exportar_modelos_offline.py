"""Exportación local v4.3: dos pesos sellados -> ONNX FP32, assets privados Android.
No reentrena ni abre test, calibración, riesgo o evaluación externa.
Ejecutar con .venv existente, después de instalar las dos dependencias ONNX.
"""
import argparse, hashlib, json, os, shutil, sys, tempfile, time
from pathlib import Path, PurePosixPath
os.environ["YOLO_AUTOINSTALL"]="false"
os.environ["WANDB_MODE"]="disabled"
os.environ["COMET_MODE"]="DISABLED"

DATASET="20261209T173121Z_3750c5"
MODEL_HASHES={
    "desarrollo_v43":"2e35afb8ada027ba47c7cda465b3e1036c1df1bedaa5707aad6005af0c4dd49e",
    "piloto_v41":"ffaf6dfb0b2a30e4802013b386a27b55b3fd3b6de685dfca8d489f001f6e6264",
}
MANIFEST_SHA="46cd7775f2319dca153c1be18cb30c1d49239dc5ee07fb01bacd27656afddac1"
ORT_VERSION="1.23.2"
SHAPE=[1,67,12096]
def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
def dump(p,obj):
    Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def verified_existing(target):
    d=read(target/"models.json")
    check(d["status"]=="OFFLINE_EXPORT_READY" and d["dataset_id"]==DATASET and d["ort_version"]==ORT_VERSION,"Assets previos incompatibles; conserva esa carpeta y usa una copia nueva del proyecto.")
    for name,h in MODEL_HASHES.items():
        check(d["models"][name]["source_sha256"]==h and sha(target/(name+".onnx"))==d["models"][name]["onnx_sha256"],"ONNX previo modificado.")
    for e in d["examples"]:
        check(sha(target/e["file"])==e["sha256"],"Ejemplo anterior modificado.")
    for k in ("file","rgb"):
        check(sha(target/f"reserved_{k}_sha256.txt")==d[f"reserved_{k}_sha256_sha"],"Lista de exclusión modificada.")
    print("Assets anteriores intactos; no se repite la exportación.")

def manual_decode(raw, r, view):
    import numpy as np
    check(list(raw.shape)==SHAPE and np.isfinite(raw).all(),"Tensor ONNX inesperado")
    a=raw[0]
    masks=np.argmax(a[4:],axis=0)
    scores=a[4+masks,np.arange(a.shape[1])]
    idx=np.flatnonzero(scores>.25)
    idx=idx[np.argsort(-scores[idx],kind="stable")]
    kept=[]
    for i in idx:
        x,y,w,h=map(float,a[:4,i])
        if w<=0 or h<=0:continue
        box=[x-w/2,y-h/2,x+w/2,y+h/2]
        m=int(masks[i])+1
        if any(m==k["mask"] and r.iou(box,k["box"])>.5 for k in kept):continue
        kept.append(dict(box=box,mask=m,confidence=float(scores[i]),view=view))
        if len(kept)>=2000:break
    for k in kept:
        k["box"]=[min(512,max(0,z/1.5)) for z in k["box"]]
    return [k for k in kept if k["box"][0]<k["box"][2] and k["box"][1]<k["box"][3]]

def run_onnx(sess, im, profile, r, f):
    import cv2, numpy as np
    if profile=="crop":
        patch,geom=f.prepare(im,1.0,"original")
        views=[(patch,geom,None,None)]
    else:views=list(r.view_images(im,False))
    cells=[]
    for j,(patch,geom,rect,internal) in enumerate(views):
        x=cv2.resize(np.asarray(patch),(768,768),interpolation=cv2.INTER_LINEAR)
        x=np.ascontiguousarray(x.transpose(2,0,1)[None],dtype=np.float32)/255
        raw=sess.run(None,{sess.get_inputs()[0].name:x})[0]
        for c in manual_decode(raw,r,j):
            q=f.backproject(c["box"],geom) if profile=="crop" else r.project_box(c["box"],geom,rect,internal)
            if q:c["box"]=list(q);cells.append(c)
    return r.merge(cells),len(views)

def compare(a,b,r,f):
    matches=f.max_matches(a,b)
    n=len(a)+len(b)
    return dict(pt_cells=len(a),onnx_cells=len(b),matched=matches,agreement_f1=2*matches/n if n else 1.0)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-root",type=Path,default=Path.home()/"BrailleScan_R_local")
    p.add_argument("--root",type=Path,default=Path(r"H:\Mi unidad\BrailleScan-R"))
    args=p.parse_args()
    project=Path(__file__).resolve().parent
    work=args.work_root.resolve(); root=args.root.resolve()
    sys.path.insert(0,str(work))
    import reconstruir_documentos_v43 as r
    import mejorar_inferencia_fisica_v43 as f
    import onnx, onnxruntime as ort, ultralytics, torch, pandas as pd, numpy as np
    from PIL import Image
    from ultralytics import YOLO
    check(ultralytics.__version__==r.VERSION,"Usa la .venv original de Ultralytics.")
    check(ort.__version__==ORT_VERSION,"Instala la versión ONNX Runtime indicada.")
    target=project/"app/src/main/assets/offline"
    if target.exists():
        verified_existing(target);return
    dev, selected, _=r.verify(work,root)
    pilot=f.verify_pilot(work,root)
    check(sha(dev)==MODEL_HASHES["desarrollo_v43"] and sha(pilot)==MODEL_HASHES["piloto_v41"],"Pesos incorrectos")
    phase6=r.read(work/"06_Mejora_Fisica_v43"/"runs"/"20261209T225835Z_bd9d26"/"PHYSICAL_DEVELOPMENT_COMPLETE.json")
    check(phase6["status"]=="PHYSICAL_DEVELOPMENT_COMPLETE" and phase6["dataset_id"]==DATASET and phase6["baseline_reproduced"] and phase6["weights_sha256"]==MODEL_HASHES,"Fase física no coincide.")
    cand=phase6["exploratory_candidate"]
    check(cand["model"]=="piloto_v41" and cand["scale"]==1.0 and cand["confidence"]==.25 and cand["preprocess"]=="original","Perfil físico no coincide.")
    # Únicamente muestras de desarrollo ya utilizadas. Nada de test.
    synthetic=selected[(selected.source=="Sintetico_Espanol_v4") & selected.abs_path.map(lambda x:PurePosixPath(x).name=="val_009_00.jpg")]
    check(len(synthetic)==1,"No se encontró el ejemplo sintético exacto.")
    diagnostic=selected[selected.split=="diagnostic"]
    check(len(diagnostic)==5,"Diagnósticos distintos")
    cases=[]
    for i,row in enumerate(pd.concat([synthetic,diagnostic]).itertuples(index=False)):
        old=PurePosixPath(row.abs_path)
        check(old.is_relative_to(r.ORIGINAL),"Ruta inesperada")
        path=r.safe(root,old.relative_to(r.ORIGINAL).as_posix())
        check(sha(path)==row.sha256,"Archivo de desarrollo modificado: "+row.id)
        with Image.open(path) as im:
            check(im.getexif().get(274,1) in (None,1),"Orientación inesperada")
            rgb=im.convert("RGB")
        check(hashlib.sha256(rgb.tobytes()).hexdigest()==row.rgb_sha256,"Píxeles distintos")
        check(path.stat().st_size<=12*1024*1024 and rgb.width*rgb.height<=16_000_000 and min(rgb.size)>=32 and max(rgb.size)/min(rgb.size)<=5,"Ejemplo fuera de límites móviles.")
        cases.append((row,path,rgb,"synthetic" if i==0 else "crop",i))
    target.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=".offline_stage_",dir=target.parent))
    try:
        meta=dict(status="OFFLINE_EXPORT_READY",dataset_id=DATASET,ort_version=ort.__version__,
                  onnx_version=onnx.__version__,ultralytics=ultralytics.__version__,torch=str(torch.__version__),
                  input_shape=[1,3,768,768],output_shape=SHAPE,format="ONNX opset17 FP32 sin NMS",models={},examples=[],
                  scope="desarrollo no independiente",ready_for_final_evaluation=False,ready_for_risk=False,ready_for_publication=False)
        for name,weight,profile in [("desarrollo_v43",dev,"synthetic"),("piloto_v41",pilot,"crop")]:
            print(f"Exportando {name} a ONNX FP32...",flush=True)
            pt=stage/(name+".pt")
            shutil.copyfile(weight,pt)
            model=YOLO(str(pt))
            check(model.names=={i:f"mask_{i+1:02d}" for i in range(63)},"Clases incorrectas")
            # Exporta desde copia: jamás escribe al lado de pesos originales.
            exported=Path(model.export(format="onnx",imgsz=768,batch=1,dynamic=False,simplify=False,opset=17,
                                       nms=False,half=False,device="cpu"))
            actual=stage/(name+".onnx")
            if exported.resolve()!=actual.resolve():shutil.move(str(exported),str(actual))
            onnx.checker.check_model(str(actual))
            graph=onnx.load(str(actual))
            check(not any(t.data_location==onnx.TensorProto.EXTERNAL for t in graph.graph.initializer),"ONNX externo no admitido")
            opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
            sess=ort.InferenceSession(str(actual),sess_options=opts,providers=["CPUExecutionProvider"])
            check(len(sess.get_inputs())==len(sess.get_outputs())==1 and sess.get_inputs()[0].shape==[1,3,768,768] and sess.get_outputs()[0].shape==SHAPE and sess.get_inputs()[0].type==sess.get_outputs()[0].type=="tensor(float)","Contrato ONNX no compatible")
            meta["models"][name]=dict(source_sha256=sha(weight),onnx_sha256=sha(actual),bytes=actual.stat().st_size)
            # Reload independent original because export mutates model state. Baseline fixed original pipeline.
            baseline=YOLO(str(weight))
            check(torch.cuda.is_available(),"Se requiere CUDA para reproducir la inferencia original; no se entrena.")
            for row,path,im,pr,i in cases:
                if pr!=profile:continue
                print(f"Comprobando {row.id}...",flush=True)
                ref=r.infer(baseline,im,False)[0] if pr=="synthetic" else f.infer(baseline,im,1.0,"original",.25)
                start=time.perf_counter();obs,views=run_onnx(sess,im,pr,r,f)
                report=compare(ref,obs,r,f);report["onnx_cpu_seconds"]=round(time.perf_counter()-start,3)
                refrows=r.layout(ref,*im.size);obsrows=r.layout(obs,*im.size)
                refbraille=r.unicode_rows(refrows);obsbraille=r.unicode_rows(obsrows)
                report["mask_edits_vs_pt"]=r.distance(r.mask_sequence(refrows),r.mask_sequence(obsrows))
                report["exact_braille_vs_pt"]=refbraille==obsbraille
                print(json.dumps(report,ensure_ascii=False),flush=True)
                # Technical conversion check only, no test promotion / no parameter tuning.
                check(report["agreement_f1"]>=.98 and report["pt_cells"]>0 and report["mask_edits_vs_pt"]<=max(0,int(.02*len(ref))),"Diferencia de conversión superior a tolerancia; no empaquetar pesos sin revisión.")
                fname=f"example_{i:02d}{path.suffix.lower()}"
                shutil.copyfile(path,stage/fname)
                meta["examples"].append(dict(id=str(i+1),label=("Español sintético · " if i==0 else "Recorte físico conocido · ")+path.name,
                    profile=pr,file=fname,sha256=sha(stage/fname),onnx_braille=obsbraille,onnx_text=r.decode_es(obsrows)[0],**report))
            del model,baseline,sess,graph
            pt.unlink()
            torch.cuda.empty_cache()
        meta["examples"].sort(key=lambda e:int(e["id"]))
        manifest=root/"01_Datasets"/"processed_v41"/"runs"/r.PHASE1/"manifest_maestro.csv"
        check(sha(manifest)==MANIFEST_SHA,"Manifiesto de exclusión distinto")
        frame=pd.read_csv(manifest,dtype=str,keep_default_na=False,encoding="utf-8-sig")
        locked=frame[~frame.split.isin(["train","val"])]
        for k,col in [("file","sha256"),("rgb","rgb_sha256")]:
            values=sorted(set(locked[col])-{""})
            check(all(len(v)==64 and all(c in "0123456789abcdef" for c in v) for v in values),"Hash inválido")
            if k=="file":check(not any(e["sha256"] in values for e in meta["examples"]),"Un ejemplo coincide con una huella reservada.")
            else:check(not any(row.rgb_sha256 in values for row,_,_,_,_ in cases),"Un ejemplo coincide con píxeles reservados.")
            dest=stage/f"reserved_{k}_sha256.txt"
            dest.write_text("\n".join(values)+"\n",encoding="utf-8")
            meta[f"reserved_{k}_sha256_sha"]=sha(dest)
        dump(stage/"models.json",meta)
        check(len(meta["examples"])==6 and set(meta["models"])==set(MODEL_HASHES),"Exportación incompleta")
        stage.rename(target)
        print("OFFLINE_EXPORT_READY:",target,flush=True)
    finally:
        if stage.exists():shutil.rmtree(stage)
if __name__=="__main__":
    try:main()
    except Exception as e:
        print("DETENIDO:",e,file=sys.stderr)
        raise
