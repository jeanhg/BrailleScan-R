"""Repetibilidad del detector de desarrollo, con ablación BrailleLens.
No abre las particiones reservadas ni modifica pesos originales o la app.
"""
import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path
from collections import Counter
import pandas as pd
import yaml
import base_desarrollo_v43 as base

DATASET='20261209T173121Z_3750c5'
DATA_SHA='c9aef35acbd64f67f04f0cf93efec020ffa9ec7c9e2ce26a0baa05db280331fa'
TILE_SHA='d92c641ae491069943139e099c83a625bb07d8994e7e8bfe5608f767a3f79f67'
BASE_SEAL='cae86ad8a8aa7d19a8ec17d457638ae11416a96be3c64d82328c11d59f00efc8'
BASE_WEIGHT='2e35afb8ada027ba47c7cda465b3e1036c1df1bedaa5707aad6005af0c4dd49e'
SEEDS=(42,7,123)
ARMS=('mixto','solo_sintetico')
METRICS=('precision','recall','mAP50','mAP50_95')
LIMITS=['Validación sintética de desarrollo ya consultada; no es un test independiente.',
        'Ablación de BrailleLens sobre el conjunto de desarrollo, NO Angelina vs Angelina+BrailleLens.',
        'No se estiman CER físico, riesgo, calibración, ni generalización; no autoriza publicación final.',
        'Tres semillas del mismo dataset: desviación entre corridas, no intervalo de confianza poblacional.']
require,sha,read,write=base.require,base.sha,base.read,base.write

def csvwrite(df,p):
    p=Path(p); temp=p.with_name(p.name+'.tmp')
    df.to_csv(temp,index=False,encoding='utf-8-sig'); temp.replace(p)

def sealed(path,obj):
    if path.exists():require(read(path)==obj,'Contrato incompatible: '+str(path))
    else:write(path,obj)

def copy_checked(src,dst,digest):
    if not dst.exists():
        dst.parent.mkdir(parents=True,exist_ok=True)
        temp=dst.with_name(dst.name+'.tmp')
        shutil.copy2(src,temp)
        require(sha(temp)==digest,'Copia no íntegra: '+str(src))
        temp.replace(dst)
    else:require(sha(dst)==digest,'Archivo existente distinto: '+str(dst))

def subset(t,arm):
    q=t[t.split.isin(['train','val'])].copy()
    if arm=='solo_sintetico':q=q[~((q.split=='train') & (q.source=='BrailleLens'))].copy()
    require(set(q.split)=={'train','val'},'Partición incompleta')
    require(set(q[q.split=='val'].view)==set(t[t.split=='val'].view),'Validación alterada')
    require(set(q[q.split=='train'].source)==({'Sintetico_Espanol_v4','Sintetico_Patrones_v41','BrailleLens'} if arm=='mixto' else {'Sintetico_Espanol_v4','Sintetico_Patrones_v41'}),'Fuentes inesperadas')
    return q

def prepare(root,data_run,t,arm):
    out=root/'datasets'/arm; out.mkdir(parents=True,exist_ok=True)
    ds=out/'dataset_yolo'; src=data_run/'dataset_yolo'; q=subset(t,arm)
    manifest=out/'tile_manifest.csv'
    if manifest.exists():require(base.csv(manifest).equals(q.reset_index(drop=True)),'Manifiesto de brazo distinto')
    else:csvwrite(q,manifest)
    contract={'arm':arm,'dataset_id':DATASET,'dataset_integrity_sha256':DATA_SHA,
              'tile_manifest_sha256':sha(manifest),'source_tile_manifest_sha256':TILE_SHA}
    sealed(out/'contract.json',contract)
    rows=list(q.itertuples(index=False)); files=[]
    for r in rows:
        files.extend([(f'images/{r.split}/{r.view}.jpg',r.image_sha256),(f'labels/{r.split}/{r.view}.txt',r.label_sha256)])
    expected=set(rel for rel,_ in files)
    for split in ('train','val'):
        for kind in ('images','labels'):
            p=ds/kind/split
            if p.exists():require(all(f.is_file() and f.relative_to(ds).as_posix() in expected for f in p.iterdir()),'Archivos extra en '+str(p))
    missing=sum((src/rel).stat().st_size for rel,_ in files if not (ds/rel).exists())
    require(shutil.disk_usage(root).free>=missing+3*2**30,'Espacio insuficiente para copiar el dataset y entrenar')
    support={sp:Counter() for sp in ('train','val')}
    for i,(rel,h) in enumerate(files,1):
        copy_checked(src/rel,ds/rel,h)
        if rel.startswith('labels/'):
            sp=rel.split('/')[1]
            for line in (ds/rel).read_text(encoding='utf-8').splitlines():
                if line.strip():support[sp][int(line.split()[0])]+=1
        if i%5000==0 or i==len(files):print(f'{arm}: archivos {i}/{len(files)}',flush=True)
    require(len(support['val'])==63 and sum(support['val'].values())==17278,'Validación no coincide con la original')
    require(len(q[q.split=='val'])==1920 and q[q.split=='val'].parent_id.nunique()==64,'Validación inesperada')
    spec={'path':str(ds.resolve()),'train':'images/train','val':'images/val','nc':63,'names':{i:f'mask_{i+1:02d}' for i in range(63)}}
    y=ds/'data.yaml'
    if y.exists():require(yaml.safe_load(y.read_text(encoding='utf-8'))==spec,'YAML alterado')
    else:y.write_text(yaml.safe_dump(spec,sort_keys=False),encoding='utf-8')
    contract.update(data_yaml_sha256=sha(y))
    counts=q.groupby(['split','source']).agg(views=('view','size'),originals=('parent_id','nunique')).reset_index()
    csvwrite(counts,out/'distribution.csv')
    csvwrite(pd.DataFrame([{'split':sp,'mask':k+1,'n_boxes':support[sp][k]} for sp in support for k in range(63)]),out/'class_support.csv')
    print(counts.to_string(index=False),flush=True)
    return y,contract,support,counts

def baseline(work,data_run):
    p=work/'02_Entrenamiento'/'desarrollo_v43'/(DATASET+'_s42_e20')
    f=read(p/'DEVELOPMENT_TRAINING_COMPLETE.json')
    require(f['status']=='DEVELOPMENT_TRAINING_COMPLETE' and f['dataset_id']==DATASET and f['seed']==42 and f['epochs_executed']==20,'Línea base no coincide')
    require(f['weights_sha256']==BASE_WEIGHT and f['integrity_sha256']==BASE_SEAL and sha(p/'integrity_sha256.json')==BASE_SEAL,'Sello de línea base inesperado')
    for rel,h in read(p/'integrity_sha256.json').items():require(sha(base.safe(p,rel))==h,'Artefacto base alterado: '+rel)
    contract=read(p/'training_contract.json')
    require(contract==dict(dataset_id=DATASET,dataset_integrity_sha256=DATA_SHA,dataset_tile_manifest_sha256=TILE_SHA,initial_sha256=base.INITIAL_SHA,config=base.CONFIG,ultralytics=base.VERSION,scope='controlled_development_only'),'Contrato base distinto')
    require(base.history_count(p/'yolo')==20,'Historial base distinto')
    return p,read(p/'environment.json')

def metrics_row(path):
    df=pd.read_csv(path)
    require(len(df[df.subset=='val'])==1,'Fila val no única')
    row=df[df.subset=='val'].iloc[0]
    require(int(row.views)==1920 and int(row.originals)==64 and int(row.boxes)==17278 and int(row.supported_masks)==63,'Muestra de validación distinta')
    vals={k:float(row[k]) for k in METRICS}
    require(all(math.isfinite(v) and 0<=v<=1 for v in vals.values()),'Métrica inválida')
    return vals

def run_one(root,arm,seed,prepared,p0,env,YOLO,torch):
    data,dscontract,support,counts=prepared
    p=root/'runs'/f'{arm}_s{seed}';p.mkdir(parents=True,exist_ok=True)
    config=dict(base.CONFIG,seed=seed)
    ct=dict(dataset=dscontract,config=config,initial_sha256=base.INITIAL_SHA,environment=env)
    sealed(p/'contract.json',ct)
    done=p/'COMPLETE.json'
    if done.exists():
        rec=read(done)
        require(rec['contract_sha256']==sha(p/'contract.json'),'Contrato cambiado')
        for rel,h in rec['artifacts'].items():require(sha(base.safe(p,rel))==h,'Artefacto cambiado: '+rel)
        metrics_row(p/'validation_metrics.csv')
        return rec
    require(shutil.disk_usage(root).free>=3*2**30,'Libera al menos 3 GiB')
    initial=root/'initial_yolov8n.pt';copy_checked(p0/'initial_yolov8n.pt',initial,base.INITIAL_SHA)
    yd=p/'yolo'; best=yd/'weights'/'best.pt';last=yd/'weights'/'last.pt'
    td=p/'TRAINING_DONE.json'
    if td.exists():
        tr=read(td);require(sha(best)==tr['best_sha256'] and sha(last)==tr['last_sha256'] and base.history_count(yd)==tr['epochs'],'Checkpoint alterado')
    else:
        require(torch.cuda.mem_get_info(0)[0]>=3*2**30,'Libera VRAM y vuelve a ejecutar')
        if last.exists():
            model=YOLO(str(last));ck=model.ckpt or {}
            if ck.get('optimizer') is not None and int(ck.get('epoch',-1))>=0:
                args=ck.get('train_args',{})
                require(all(args.get(k)==v for k,v in config.items() if k not in ('device',)), 'Checkpoint de parámetros incompatibles')
                require(Path(args['data']).resolve()==data.resolve() and Path(args['project']).resolve()==p.resolve() and args['name']=='yolo','Checkpoint de otra corrida')
                print('Reanudando',p.name,flush=True)
                model.train(resume=True,device=0,workers=0)
            else:
                require(best.exists() and base.history_count(yd)==20,'Checkpoint no reanudable e incompleto; conserva archivos y consulta antes de reiniciar')
        else:
            require(not best.exists() and base.history_count(yd)==0,'Run parcial sin last.pt; no sobrescribir')
            print('Entrenando',p.name,flush=True)
            model=YOLO(str(initial));model.train(data=str(data),project=str(p),name='yolo',exist_ok=True,**config)
        n=base.history_count(yd)
        require(best.exists() and last.exists() and 1<=n<=20,'Entrenamiento no confirmado')
        # Un retorno normal puede representar early stopping, no una interrupción.
        tr=dict(epochs=n,best_sha256=sha(best),last_sha256=sha(last))
        write(td,tr)
        if 'model' in locals():del model
        torch.cuda.empty_cache()
    met=YOLO(str(best)).val(data=str(data),split='val',imgsz=768,batch=4,device=0,workers=0,max_det=2000,plots=True,project=str(p/'validation'),name='val',exist_ok=True)
    values=dict(precision=float(met.box.mp),recall=float(met.box.mr),mAP50=float(met.box.map50),mAP50_95=float(met.box.map))
    csvwrite(pd.DataFrame([dict(subset='val',scope='synthetic_development_validation',views=1920,originals=64,boxes=17278,supported_masks=63,**values)]),p/'validation_metrics.csv')
    ind={int(k):i for i,k in enumerate(met.box.ap_class_index)}
    per=[]
    for k in range(63):
        r=dict(subset='val',mask=k+1,class_id=k,n_boxes=support['val'][k],precision=None,recall=None,AP50=None,AP50_95=None)
        if k in ind:
            j=ind[k];r.update(precision=float(met.box.p[j]),recall=float(met.box.r[j]),AP50=float(met.box.ap50[j]),AP50_95=float(met.box.ap[j]))
        per.append(r)
    csvwrite(pd.DataFrame(per),p/'validation_per_class.csv')
    files=['contract.json','TRAINING_DONE.json','validation_metrics.csv','validation_per_class.csv','yolo/weights/best.pt','yolo/weights/last.pt','yolo/results.csv','yolo/args.yaml']
    rec=dict(arm=arm,seed=seed,epochs=tr['epochs'],contract_sha256=sha(p/'contract.json'),artifacts={f:sha(p/f) for f in files},**metrics_row(p/'validation_metrics.csv'))
    write(done,rec)
    del met
    torch.cuda.empty_cache()
    return rec

def summarize(root,p0):
    rows=[dict(arm='mixto',seed=42,epochs=20,reused=True,**metrics_row(p0/'validation_metrics.csv'))]
    per_sources=[('mixto',42,p0/'validation_per_class.csv')]
    for arm in ARMS:
        for seed in SEEDS:
            if (arm,seed)==('mixto',42):continue
            p=root/'runs'/f'{arm}_s{seed}'
            if not (p/'COMPLETE.json').exists():continue
            r=read(p/'COMPLETE.json')
            require(r['arm']==arm and r['seed']==seed,'Identidad de corrida distinta')
            require(sha(p/'contract.json')==r['contract_sha256'],'Contrato alterado')
            for rel,h in r['artifacts'].items():require(sha(base.safe(p,rel))==h,'Artefacto alterado: '+rel)
            rows.append(dict(arm=arm,seed=seed,epochs=r['epochs'],reused=False,**metrics_row(p/'validation_metrics.csv')))
            per_sources.append((arm,seed,p/'validation_per_class.csv'))
    df=pd.DataFrame(rows);csvwrite(df,root/'metricas_por_semilla.csv')
    per=[]
    for arm,seed,path in per_sources:
        v=pd.read_csv(path);v=v[v.subset=='val'].copy()
        require(set(v['mask'])==set(range(1,64)) and len(v)==63 and v.n_boxes.sum()==17278,'Tabla de clases no coincide')
        v.insert(0,'seed',seed);v.insert(0,'arm',arm);per.append(v)
    csvwrite(pd.concat(per,ignore_index=True),root/'metricas_por_clase_y_semilla.csv')
    agg=[]
    for arm,g in df.groupby('arm'):
        for k in METRICS:
            agg.append(dict(arm=arm,metric=k,n_seeds=len(g),mean=g[k].mean(),std_sample=g[k].std(ddof=1) if len(g)>1 else None))
    csvwrite(pd.DataFrame(agg),root/'media_desviacion.csv')
    paired=df[df.arm=='mixto'].merge(df[df.arm=='solo_sintetico'],on='seed',suffixes=('_mixed','_synthetic'))
    d=pd.DataFrame({'seed':paired.seed})
    for k in METRICS:d[k+'_delta_pp']=100*(paired[k+'_mixed']-paired[k+'_synthetic'])
    csvwrite(d,root/'diferencias_pareadas_pp.csv')
    deltas=[{'metric':k,'n_pairs':len(d),'mean_delta_pp':d[k+'_delta_pp'].mean() if len(d) else None,'std_sample_pp':d[k+'_delta_pp'].std(ddof=1) if len(d)>1 else None} for k in METRICS]
    csvwrite(pd.DataFrame(deltas),root/'resumen_diferencias_pp.csv')
    complete=len(df)==6
    write(root/'EXPERIMENTS_STATUS.json',dict(status='DEVELOPMENT_EXPERIMENTS_COMPLETE' if complete else 'DEVELOPMENT_EXPERIMENTS_IN_PROGRESS',dataset_id=DATASET,planned_runs=6,completed_runs=len(df),paired_seeds=len(d),seeds=list(SEEDS),arms=list(ARMS),ready_for_final_evaluation=False,ready_for_risk=False,ready_for_publication=False,angelina_only_ablation_complete=False,limitations=LIMITS))
    print(df.to_string(index=False),flush=True)
    print('SALIDA:',root,flush=True)

def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--work-root',type=Path,default=Path.home()/'BrailleScan_R_local')
    pa.add_argument('--arm',choices=ARMS)
    pa.add_argument('--seed',type=int,choices=SEEDS)
    pa.add_argument('--max-new',type=int,default=5)
    pa.add_argument('--prepare-only',action='store_true')
    pa.add_argument('--report-only',action='store_true')
    a=pa.parse_args();require(a.max_new>=0,'max-new negativo')
    w=a.work_root.resolve();data_run=w/'04_Consolidacion_v43'/'desarrollo'/DATASET
    p0,env0=baseline(w,data_run)
    root=w/'07_Experimentos_v43'/DATASET;root.mkdir(parents=True,exist_ok=True)
    sealed(root/'protocol.json',dict(dataset_id=DATASET,dataset_integrity_sha256=DATA_SHA,source_tile_manifest_sha256=TILE_SHA,baseline_integrity=BASE_SEAL,seeds=list(SEEDS),arms=list(ARMS),training_config=base.CONFIG,limitations=LIMITS))
    if a.report_only:summarize(root,p0);return
    status,scope,m,t,support=base.dataset_check(data_run)
    require(status['integrity_sha256']==DATA_SHA and sha(data_run/'tile_manifest.csv')==TILE_SHA,'Dataset de otra versión')
    prepared={arm:prepare(root,data_run,t,arm) for arm in ARMS if a.arm in (None,arm)}
    summarize(root,p0)
    if a.prepare_only:return
    import torch,ultralytics
    from ultralytics import YOLO,settings
    require(sys.version_info[:2]==(3,12) and ultralytics.__version__==base.VERSION and torch.cuda.is_available(),'Usa el entorno CUDA original')
    env=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,ultralytics=ultralytics.__version__,gpu=torch.cuda.get_device_name(0))
    require(env==env0,'Entorno distinto de línea base: '+str(env))
    settings.update({'sync':False,'wandb':False,'comet':False,'mlflow':False,'tensorboard':False})
    n=0
    # Primero estabilidad del mixto; luego ablación emparejada.
    for arm in ARMS:
        for seed in SEEDS:
            if arm not in prepared or a.seed not in (None,seed) or (arm,seed)==('mixto',42):continue
            if (root/'runs'/f'{arm}_s{seed}'/'COMPLETE.json').exists():continue
            if n>=a.max_new:return
            run_one(root,arm,seed,prepared[arm],p0,env,YOLO,torch);n+=1
            summarize(root,p0)
    summarize(root,p0)

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:print('\nInterrumpido; conserva checkpoints. Repite el comando para reanudar.',file=sys.stderr);sys.exit(130)
    except Exception as e:print('DETENIDO:',e,file=sys.stderr);sys.exit(1)
