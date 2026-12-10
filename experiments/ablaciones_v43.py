"""Ablaciones de desarrollo BrailleScan-R. No entrena ni abre test reservado."""
import argparse, hashlib, inspect, os, random, sys, time, uuid
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
import pandas as pd
from PIL import Image

# Importar las funciones originales, sin editar sus archivos.
def modules(work):
    for folder in [work/'05_Reconstruccion_v43', work/'06_Mejora_Fisica_v43', Path.home()/'BrailleScan-R_Final'/'05_Codigo_Fuente']:
        if folder.is_dir(): sys.path.append(str(folder))
    import reconstruir_documentos_v43 as r
    import mejorar_inferencia_fisica_v43 as f
    return r,f

def layout_variant(r,cells,size,slope=True,spaces=True):
    # Derivar exactamente la función original, cambiando sólo el componente estudiado.
    src=inspect.getsource(r.layout)
    if not slope:
        old='slope=max(-.25,min(.25,st.median(slopes))) if slopes else 0'
        assert src.count(old)==1
        src=src.replace(old,'slope=0')
    if not spaces:
        old='if i and p[1]-line[i-1][1]>1.55*pitch:'
        assert src.count(old)==1
        src=src.replace(old,'if False:')
    ns=dict(vars(r));exec(compile(src,'layout_variant','exec'),ns)
    return ns['layout'](cells,*size)

def raw_predict(r,model,im,whole,conf,device):
    views=list(r.view_images(im,whole)); cells=[]
    for start in range(0,len(views),4):
        group=views[start:start+4]
        results=model.predict([v[0] for v in group],imgsz=768,batch=4,device=device,conf=conf,iou=.5,max_det=2000,verbose=False)
        r.require(len(results)==len(group),'Cantidad de resultados inesperada')
        for j,(result,(_,geom,rect,internal)) in enumerate(zip(results,group)):
            for box,score,cls in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist(),result.boxes.cls.cpu().tolist()):
                mask=int(cls)+1;r.require(1<=mask<=63,'Clase inesperada')
                q=r.project_box(box,geom,rect,internal)
                if q: cells.append(dict(box=list(q),mask=mask,confidence=float(score),view=start+j))
    return cells,len(views)

def evaluate(r,f,row,im,truth,cells,variant,seconds,views,texts):
    gt=[dict(box=b[:4],mask=int(b[4])) for b in truth]
    ref=r.mask_sequence(r.layout(gt,*im.size)) if row.split=='diagnostic' else [int(b[4]) for b in truth]
    lines=layout_variant(r,cells,im.size,variant!='sin_inclinacion',variant!='sin_espacios')
    seq=r.mask_sequence(lines);tp=f.max_matches(cells,gt)
    rec=dict(id=row.id,source=row.source,split=row.split,group_id=row.group_id,variant=variant,views=views,seconds=seconds,TP=tp,FP=len(cells)-tp,FN=len(gt)-tp,reference_cells=len(ref),mask_edits=r.distance(ref,seq),spanish_chars=0,spanish_edits=0,spanish_words=0,spanish_word_edits=0)
    if row.source=='Sintetico_Espanol_v4':
        text=texts[row.group_id];pred,_=r.decode_es(lines)
        rec.update(spanish_chars=len(text),spanish_edits=r.distance(text,pred),spanish_words=len(text.split()),spanish_word_edits=r.distance(text.split(),pred.split()))
    return rec

def rates(g):
    tp,fp,fn=(g[k].sum() for k in ['TP','FP','FN'])
    def div(a,b): return float(a/b) if b else None
    return dict(precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn),mask_error_rate=div(g.mask_edits.sum(),g.reference_cells.sum()),CER=div(g.spanish_edits.sum(),g.spanish_chars.sum()),WER=div(g.spanish_word_edits.sum(),g.spanish_words.sum()))

def summarize(df,out):
    import numpy as np
    records=[]; intervals=[]
    for (source,variant),g in df.groupby(['source','variant']):
        records.append(dict(source=source,variant=variant,images=len(g),groups=g.group_id.nunique(),**rates(g)))
        if source=='Filipino_Grade1_Braille': continue # No independencia física demostrada.
        baseline=df[(df.source==source)&(df.variant=='completo')]
        cols=['TP','FP','FN','reference_cells','mask_edits','spanish_chars','spanish_edits','spanish_words','spanish_word_edits']
        a=g.groupby('group_id')[cols].sum().sort_index(); b=baseline.groupby('group_id')[cols].sum().sort_index()
        if len(a)<2 or not a.index.equals(b.index):continue
        rng=np.random.default_rng(42); av=a.to_numpy();bv=b.to_numpy(); draws={k:[] for k in rates(g)}
        for _ in range(1000):
            idx=rng.integers(0,len(a),len(a)); x=rates(pd.DataFrame([av[idx].sum(axis=0)],columns=cols)); y=rates(pd.DataFrame([bv[idx].sum(axis=0)],columns=cols))
            for k in draws:
                if x[k] is not None and y[k] is not None:draws[k].append(x[k]-y[k])
        for k,v in draws.items():
            if v:intervals.append(dict(source=source,variant=variant,metric=k,groups=len(a),delta_vs_baseline=rates(g)[k]-rates(baseline)[k],ci_low=float(np.quantile(v,.025)),ci_high=float(np.quantile(v,.975)),replicates=len(v)))
    pd.DataFrame(records).to_csv(out/'resumen.csv',index=False,encoding='utf-8-sig');pd.DataFrame(intervals).to_csv(out/'bootstrap_pareado.csv',index=False,encoding='utf-8-sig')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work-root',type=Path,default=Path.home()/'BrailleScan_R_local');p.add_argument('--root',type=Path,default=Path(r'H:\Mi unidad\BrailleScan-R'));p.add_argument('--device',default='cpu');p.add_argument('--self-test',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--scope',choices=['synthetic','physical','all'],default='synthetic');a=p.parse_args()
    r,f=modules(a.work_root)
    if a.self_test:
        r.self_test();f.self_test(); c=[dict(box=[.1,.1,.12,.14],mask=1,confidence=.9,view=0),dict(box=[.2,.1,.22,.14],mask=3,confidence=.9,view=0)];assert r.mask_sequence(layout_variant(r,c,(1000,1000),False,False))==[1,3];print('PASS ablaciones');return
    import ultralytics,torch
    from ultralytics import YOLO
    r.require(ultralytics.__version__==r.VERSION,'Versión Ultralytics distinta')
    device=int(a.device) if a.device.isdigit() else a.device
    if device=='cpu':torch.set_num_threads(min(4,os.cpu_count() or 1))
    weights,manifest,gt=r.verify(a.work_root,a.root);texts=r.val_texts()
    selected=manifest[manifest.split=='val'] if a.scope=='synthetic' else manifest[manifest.split=='diagnostic'] if a.scope=='physical' else manifest
    if a.smoke:selected=selected.groupby('source',sort=False).head(1)
    out=a.work_root/'Experimentos_BrailleScan-R'/'ablaciones'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:6]);out.mkdir(parents=True)
    models={};records=[]
    for i,row in enumerate(selected.itertuples(index=False),1):
        physical=row.split=='diagnostic'; name='piloto_v41' if physical else 'desarrollo_v43'
        if name not in models:
            w=f.verify_pilot(a.work_root,a.root) if physical else weights;models[name]=YOLO(str(w));r.require(models[name].names=={j:f'mask_{j+1:02d}' for j in range(63)},'Mapa de clases distinto')
        model=models[name];old=PurePosixPath(row.abs_path);r.require(old.is_relative_to(r.ORIGINAL),'Ruta ajena');path=r.safe(a.root,old.relative_to(r.ORIGINAL).as_posix());r.require(r.sha(path)==row.sha256,'Imagen alterada')
        with Image.open(path) as raw:
            r.require(raw.getexif().get(274,1) in (None,1),'Orientación inesperada');im=raw.convert('RGB')
        r.require(im.size==(int(row.width),int(row.height)) and hashlib.sha256(im.tobytes()).hexdigest()==row.rgb_sha256,'Píxeles alterados')
        if row.source=='Sintetico_Espanol_v4':r.require(hashlib.sha256(texts[row.group_id].encode()).hexdigest()==row.text_sha256,'Texto alterado')
        # Inferencias reutilizadas sólo para ablaciones posteriores al detector.
        start=time.perf_counter();raw,views=raw_predict(r,model,im,physical,.25,device);elapsed=time.perf_counter()-start
        variants=[('completo',r.merge(raw),views,elapsed),('sin_fusion',raw,views,elapsed),('sin_inclinacion',r.merge(raw),views,elapsed),('sin_espacios',r.merge(raw),views,elapsed)]
        if not physical:
            start=time.perf_counter();q,n=raw_predict(r,model,im,True,.25,device);variants.append(('sin_tiling',r.merge(q),n,time.perf_counter()-start))
        for conf in (.10,.40,.50):
            start=time.perf_counter();q,n=raw_predict(r,model,im,physical,conf,device);variants.append((f'conf_{conf:.2f}',r.merge(q),n,time.perf_counter()-start))
        for variant,cells,n,t in variants:
            rec=evaluate(r,f,row,im,gt[row.id],cells,variant,t,n,texts);rec['model']=name;records.append(rec)
        pd.DataFrame(records).to_csv(out/'por_imagen.csv',index=False,encoding='utf-8-sig');print(f'[{i}/{len(selected)}] {row.source}',flush=True)
    summarize(pd.DataFrame(records),out)
    r.write(out/'STATUS.json',dict(status='SMOKE_COMPLETE' if a.smoke else 'DEVELOPMENT_ABLATIONS_COMPLETE',dataset_id=r.DATASET_ID,scope=a.scope,device=str(device),weights_sha256=r.WEIGHTS_SHA,physical_weights_sha256=f.PILOT_HASH if a.scope!='synthetic' else None,images=len(selected),ready_for_final_evaluation=False,limitations=['Datos de desarrollo previamente expuestos; no test independiente.','Perfil físico: piloto v4.1, cinco recortes conocidos, sin CER/WER ni IC físico.','Tiempo registrado sólo de inferencia y proyección, reutilizado en variantes de reconstrucción.','Sin preprocesamiento no aplica: perfil original no usa autocontraste.','Sin riesgo no aplica: no existe estimador calibrado actual.','Bootstrap pareado por grupos sintéticos, no por capturas; IC exploratorios.','Implementación Python, no medición Android.']))
    print('SALIDA:',out)
if __name__=='__main__':main()
