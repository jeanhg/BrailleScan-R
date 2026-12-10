"""BrailleScan-R: entrenamiento de desarrollo controlado; no evaluación final.
Ejecutar desde BrailleScan_R_local con el entorno .venv existente.
No modifica el dataset ni el piloto. Repite el comando para reanudar.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from collections import Counter
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone

os.environ['YOLO_AUTOINSTALL']='false'
os.environ['WANDB_MODE']='disabled'
os.environ['COMET_MODE']='DISABLED'
import pandas as pd
import yaml

VERSION='8.4.219'
INITIAL_SHA='f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36'
PILOT='20261209T050932Z_e4e59e'
PHASE1='20261208T182034Z_28163e'
V43='20261209T163611Z_370791'
SEED=42
EPOCHS=20
BATCH=4
IMGSZ=768
CONFIG=dict(epochs=EPOCHS,imgsz=IMGSZ,batch=BATCH,device=0,seed=SEED,deterministic=True,
            workers=0,optimizer='AdamW',lr0=.001,cos_lr=True,patience=10,max_det=2000,
            cache=False,amp=True,save=True,save_period=1,plots=True,close_mosaic=0,
            fliplr=0,flipud=0,mosaic=0,mixup=0,cutmix=0,copy_paste=0,degrees=4,
            translate=.03,scale=.15,perspective=.0003,hsv_h=0,hsv_s=.1,hsv_v=.25,bgr=0)

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,obj):
    p=Path(p); tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(p)
def csv(p):
    return pd.read_csv(p,dtype=str,keep_default_na=False,encoding='utf-8-sig')
def safe(base,relative):
    p=PurePosixPath(str(relative))
    require(p.parts and not p.is_absolute() and '..' not in p.parts and not any(':' in x or chr(92) in x for x in p.parts),'Ruta relativa inválida')
    dest=Path(base).joinpath(*p.parts)
    require(dest.resolve().is_relative_to(Path(base).resolve()),'Ruta fuera de la carpeta autorizada')
    return dest

def dataset_check(run):
    print('Verificando dataset:',run,flush=True)
    status=read(run/'DEV_DATASET_READY.json')
    require(status['status']=='DEV_DATASET_READY' and status['ready_for_development_training'] is True,'Exportación no terminada')
    for k in ('ready_for_detector_training','ready_for_training','ready_for_final_evaluation','ready_for_risk','ready_for_publication','ready_for_external_evaluation'):
        require(status[k] is False,'Alcance inesperado: '+k)
    require(sha(run/'integrity.json')==status['integrity_sha256'],'Huella de integridad distinta')
    hashes=read(run/'integrity.json')
    mandatory={'manifest.csv','tile_manifest.csv','coverage.csv','class_coverage.json','scope.json','dataset_yolo/data.yaml','dataset_yolo/diagnostic.yaml'}
    require(mandatory<=set(hashes),'Faltan archivos sellados')
    for rel,h in hashes.items(): require(sha(safe(run,rel))==h,'Archivo alterado: '+rel)
    scope=read(run/'scope.json')
    require(scope['scope']=='controlled_development_only' and scope['user_confirmed_internal_use'] is True and scope['user_confirmed_development_scope'] is True,'Falta alcance/confirmación')
    require(scope['phase1_run']==PHASE1 and scope['pilot_run']==PILOT and scope['v43_run']==V43,'Corrida inesperada')
    m=csv(run/'manifest.csv'); t=csv(run/'tile_manifest.csv'); c=csv(run/'coverage.csv')
    expected={('train','BrailleLens'):21,('train','Sintetico_Espanol_v4'):480,('train','Sintetico_Patrones_v41'):8,('val','Sintetico_Espanol_v4'):60,('val','Sintetico_Patrones_v41'):4,('diagnostic','Filipino_Grade1_Braille'):5}
    require(m.groupby(['split','source']).size().to_dict()==expected,'Distribución inesperada')
    require(m.id.is_unique and t.view.is_unique and c.id.is_unique,'IDs duplicados')
    require(len(t)==status['exported_views'] and set(t.parent_id)==set(m.id)==set(c.id),'Inventario incompleto')
    require(c.boxes.eq(c.covered).all(),'Cobertura incompleta')
    require(c.set_index('id').boxes.eq(m.set_index('id').loc[c.id,'num_boxes'].set_axis(c.id)).all(),'Conteo original de cajas distinto')
    mi=m.set_index('id')
    require(t.split.eq(t.parent_id.map(mi.split)).all() and t.source.eq(t.parent_id.map(mi.source)).all(),'Vistas cruzadas')
    for col in ('parent_id','component','image_sha256'):
        require(not (t.groupby(col).split.nunique()>1).any(),'Cruce de vistas: '+col)
    ds=run/'dataset_yolo'
    for name,split,key in [('data.yaml','val','data_yaml'),('diagnostic.yaml','diagnostic','diagnostic_yaml')]:
        q=ds/name; spec=yaml.safe_load(q.read_text(encoding='utf-8'))
        require(Path(spec['path']).resolve()==ds.resolve() and Path(status[key]).resolve()==q.resolve(),'Ruta YAML distinta')
        require(spec['train']=='images/train' and spec['val']=='images/'+split and 'test' not in spec and spec['nc']==63,'YAML incorrecto')
        require(spec['names']=={i:f'mask_{i+1:02d}' for i in range(63)},'Mapa de clases incorrecto')
    support={k:Counter() for k in ('train','val','diagnostic')}
    for sp in support:
        v=t[t.split==sp]
        require(set(p.name for p in (ds/'images'/sp).iterdir())==set(v.view+'.jpg'),'Imágenes extra o faltantes: '+sp)
        require(set(p.name for p in (ds/'labels'/sp).iterdir())==set(v.view+'.txt'),'Etiquetas extra o faltantes: '+sp)
    n=len(t)
    for j,r in enumerate(t.itertuples(index=False),1):
        require(len(r.view.split('_'))==2 and all(z in '0123456789abcdef_' for z in r.view),'Nombre de vista inválido')
        ip=safe(ds,f'images/{r.split}/{r.view}.jpg'); lp=safe(ds,f'labels/{r.split}/{r.view}.txt')
        require(sha(ip)==r.image_sha256 and sha(lp)==r.label_sha256,'Vista modificada: '+r.view)
        lines=[x for x in lp.read_text(encoding='utf-8').splitlines() if x.strip()]
        require(len(lines)==int(r.num_boxes),'Cantidad de etiquetas distinta')
        for line in lines:
            x=line.split();require(len(x)==5,'Etiqueta no YOLO')
            k=int(x[0]); a,b,w,h=map(float,x[1:])
            require(0<=k<63 and all(math.isfinite(q) for q in (a,b,w,h)) and 0<w<=1 and 0<h<=1 and 0<=a<=1 and 0<=b<=1,'Etiqueta inválida')
            support[r.split][k]+=1
        if j%2000==0 or j==n:print(f'Vistas verificadas: {j}/{n}',flush=True)
    require(len(support['train'])==len(support['val'])==63 and len(support['diagnostic'])==8 and sum(support['diagnostic'].values())==8,'Cobertura de máscaras distinta')
    print(t.groupby('split').size().to_string(),flush=True)
    print('PASS: Dataset de desarrollo sellado; test y calibración no accesibles desde YAML.',flush=True)
    return status,scope,m,t,support

def history_count(train_dir):
    p=train_dir/'results.csv'
    if not p.exists(): return 0
    df=pd.read_csv(p);df.columns=df.columns.str.strip()
    require('epoch' in df,'Historial sin epoch')
    ep=df.epoch.astype(int).tolist()
    require(ep==list(range(1,len(ep)+1)) and len(ep)<=EPOCHS,'Historial incompatible')
    return len(ep)

def main():
    pa=argparse.ArgumentParser()
    pa.add_argument('--work-root',type=Path,default=Path.home()/'BrailleScan_R_local')
    pa.add_argument('--dataset-id',default='',help='ID de exportación específico; vacío = última exportación sellada')
    pa.add_argument('--verify-only',action='store_true')
    args=pa.parse_args()
    work=args.work_root.resolve()
    base=work/'04_Consolidacion_v43'/'desarrollo'
    require(base.is_dir(),'No existe la exportación de desarrollo')
    if args.dataset_id:
        require('/' not in args.dataset_id and chr(92) not in args.dataset_id and '..' not in args.dataset_id,'ID inválido')
        data_run=base/args.dataset_id
    else:
        runs=sorted([d for d in base.iterdir() if d.is_dir() and (d/'DEV_DATASET_READY.json').is_file()],key=lambda d:d.name)
        require(runs,'No existe una corrida con DEV_DATASET_READY.json')
        data_run=runs[-1]
    status,scope,m,t,support=dataset_check(data_run)
    if args.verify_only:
        print(json.dumps(status,ensure_ascii=False,indent=2));return
    import torch, ultralytics
    from ultralytics import YOLO, settings
    require(sys.version_info[:2]==(3,12),'Usar Python 3.12 del entorno virtual original')
    require(ultralytics.__version__==VERSION,'Ultralytics distinto al piloto; no cambies dependencias')
    require(torch.cuda.is_available(),'CUDA no disponible; no se inicia entrenamiento CPU')
    require('3050' in torch.cuda.get_device_name(0),'GPU distinta de RTX 3050 configurada')
    free,total=torch.cuda.mem_get_info(0)
    print(f'GPU {torch.cuda.get_device_name(0)}; VRAM libre {free/2**30:.2f}/{total/2**30:.2f} GiB')
    require(free>=3*2**30,'Libera VRAM: cierra juegos u otras aplicaciones GPU.')
    settings.update({'sync':False,'wandb':False,'comet':False,'mlflow':False,'tensorboard':False})
    pilot=work/'02_Entrenamiento'/'pilot_v41_windows'/PILOT
    initial_source=pilot/'initial_yolov8n.pt'
    if not initial_source.is_file():
        initial_source=Path(r'H:\Mi unidad\BrailleScan-R')/'02_Entrenamiento'/'pilot_v41_windows'/PILOT/'initial_yolov8n.pt'
    require(initial_source.is_file() and sha(initial_source)==INITIAL_SHA,'No se encuentra el peso genérico original verificado del piloto (initial_yolov8n.pt).')
    out=work/'02_Entrenamiento'/'desarrollo_v43'/(data_run.name+'_s42_e20')
    out.mkdir(parents=True,exist_ok=True)
    done=out/'DEVELOPMENT_TRAINING_COMPLETE.json'
    train_done=out/'TRAINING_DONE.json'
    contract=dict(dataset_id=data_run.name,dataset_integrity_sha256=status['integrity_sha256'],dataset_tile_manifest_sha256=sha(data_run/'tile_manifest.csv'),initial_sha256=INITIAL_SHA,config=CONFIG,ultralytics=VERSION,scope='controlled_development_only')
    ct=out/'training_contract.json'
    initial=out/'initial_yolov8n.pt'
    if ct.exists(): require(read(ct)==contract,'Contrato cambió; no reanudar')
    else:
        require(not (out/'yolo'/'weights'/'last.pt').exists(),'Checkpoint sin contrato; no sobrescribir')
        write(ct,contract)
    if not initial.exists():shutil.copy2(initial_source,initial)
    require(sha(initial)==INITIAL_SHA,'Peso inicial local modificado')
    train_dir=out/'yolo'; last=train_dir/'weights'/'last.pt';best=train_dir/'weights'/'best.pt'
    if done.exists():
        finish=read(done)
        require(sha(out/'integrity_sha256.json')==finish['integrity_sha256'],'Sello final distinto')
        for path,h in read(out/'integrity_sha256.json').items():require(sha(safe(out,path))==h,'Artefacto final cambiado: '+path)
        print('Corrida ya completada:',out);print(json.dumps(finish,ensure_ascii=False,indent=2));return
    if train_done.exists():
        rec=read(train_done)
        require(sha(best)==rec['best_sha256'] and sha(last)==rec['last_sha256'] and history_count(train_dir)==rec['epochs_executed'],'Pesos o historial modificados')
    else:
        require(shutil.disk_usage(work).free>=3*2**30,'Libera al menos 3 GiB de espacio local')
        if last.exists():
            model=YOLO(str(last))
            ck=model.ckpt or {}
            if ck.get('optimizer') is not None and int(ck.get('epoch',-1))>=0:
                print('Reanudando checkpoint:',last,flush=True)
                model.train(resume=True,device=0,workers=0)
            else:
                require(best.is_file() and history_count(train_dir)==EPOCHS,'Checkpoint no reanudable y entrenamiento no confirmado; no reiniciar automáticamente')
                print('Historial completo; recuperando validación pendiente.')
        else:
            require(history_count(train_dir)==0 and not best.exists(),'Historial/peso parcial sin last.pt; no sobrescribir')
            print('Entrenando desde pesos genéricos, no desde best.pt del piloto',flush=True)
            model=YOLO(str(initial))
            model.train(data=str(data_run/'dataset_yolo'/'data.yaml'),project=str(out),name='yolo',exist_ok=True,**CONFIG)
        n=history_count(train_dir)
        require(best.is_file() and last.is_file() and 1<=n<=EPOCHS,'Entrenamiento incompleto')
        write(train_done,dict(epochs_executed=n,best_sha256=sha(best),last_sha256=sha(last)))
    # Validación sintética del best; diagnóstico físico separado, una sola vez, no selecciona pesos.
    model=YOLO(str(best))
    metrics_rows=[]; per=[]
    for sp,yaml_name in [('val','data.yaml'),('diagnostic','diagnostic.yaml')]:
        met=model.val(data=str(data_run/'dataset_yolo'/yaml_name),split='val',imgsz=IMGSZ,batch=BATCH,
                      device=0,workers=0,max_det=2000,plots=True,project=str(out/'validation'),name=sp,exist_ok=True)
        # Las métricas físicas son exclusivamente descriptivas de 5 recortes.
        su=support[sp]
        subset=t[t.split==sp]
        metrics_rows.append(dict(subset=sp,scope='synthetic_development_validation' if sp=='val' else 'exploratory_5_physical_crops_not_independent',
                                 views=len(subset),originals=subset.parent_id.nunique(),boxes=sum(su.values()),supported_masks=len(su),
                                 precision=float(met.box.mp),recall=float(met.box.mr),mAP50=float(met.box.map50),mAP50_95=float(met.box.map)))
        index={int(k):i for i,k in enumerate(met.box.ap_class_index)}
        for k in range(63):
            row=dict(subset=sp,mask=k+1,class_id=k,n_boxes=su[k],precision=None,recall=None,AP50=None,AP50_95=None)
            if su[k] and k in index:
                j=index[k];row.update(precision=float(met.box.p[j]),recall=float(met.box.r[j]),AP50=float(met.box.ap50[j]),AP50_95=float(met.box.ap[j]))
            per.append(row)
    pd.DataFrame(metrics_rows).to_csv(out/'validation_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(per).to_csv(out/'validation_per_class.csv',index=False,encoding='utf-8-sig')
    write(out/'environment.json',dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,ultralytics=ultralytics.__version__,gpu=torch.cuda.get_device_name(0)))
    files=['training_contract.json','initial_yolov8n.pt','TRAINING_DONE.json','validation_metrics.csv','validation_per_class.csv','environment.json','yolo/weights/best.pt','yolo/weights/last.pt','yolo/results.csv','yolo/args.yaml']
    write(out/'integrity_sha256.json',{p:sha(safe(out,p)) for p in files})
    finish=dict(status='DEVELOPMENT_TRAINING_COMPLETE',dataset_id=data_run.name,epochs_executed=history_count(train_dir),seed=SEED,weights_sha256=sha(best),integrity_sha256=sha(out/'integrity_sha256.json'),ready_for_reconstruction_development=True,ready_for_final_evaluation=False,ready_for_risk=False,ready_for_publication=False,ready_for_external_evaluation=False,allowed_evaluation=['val_synthetic_development','physical_diagnostic_only'],limitations=scope['limitations'])
    write(done,finish)
    print(pd.DataFrame(metrics_rows).to_string(index=False))
    print(json.dumps(finish,ensure_ascii=False,indent=2))
    print('SALIDA:',out)
if __name__=='__main__':
    try:main()
    except Exception as e:
        print('DETENIDO:',e,file=sys.stderr);sys.exit(1)
