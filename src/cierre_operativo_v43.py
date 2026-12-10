# BrailleScan-R | Cierre operativo v4.3, DESARROLLO CONTROLADO.
# No vuelve a auditar, no modifica originales, no emite DATASET_READY cientifico.
from pathlib import Path, PurePosixPath
import argparse, hashlib, json, math, shutil, uuid, sys
from datetime import datetime, timezone
from collections import Counter
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw
from io import BytesIO
try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, **kwargs): return iterable
import yaml

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
def rd(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csv(p): return pd.read_csv(p,dtype=str,keep_default_na=False,encoding='utf-8-sig')
def write(p,o): Path(p).write_text(json.dumps(o,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def tab(p,d): d.to_csv(p,index=False,encoding='utf-8-sig')
def safe(base,rel):
    q=PurePosixPath(str(rel))
    require(q.parts and not q.is_absolute() and '..' not in q.parts and not any(':' in x or chr(92) in x for x in q.parts),'Ruta insegura')
    p=Path(base).joinpath(*q.parts)
    require(p.resolve().is_relative_to(Path(base).resolve()),'Ruta fuera de base')
    return p
P1_ID='20261208T182034Z_28163e'
PILOT_ID='20261209T050932Z_e4e59e'
V43_ID='20261209T163611Z_370791'
P1_MAN='46cd7775f2319dca153c1be18cb30c1d49239dc5ee07fb01bacd27656afddac1'
P1_INT='578529903413316dc57175227abf56b4fee06e4eabae49ebeb1696540919106a'
ORIGINAL=PurePosixPath('/content/drive/MyDrive/BrailleScan-R')
LOCKED={'test','calibration','external_test','risk_fit'}
SYNTH={'Sintetico_Espanol_v4','Sintetico_Patrones_v41'}
HELD_CHARTS={'Sintetico_Patrones_v41/chart_04','Sintetico_Patrones_v41/chart_05'}
# Cinco recortes con celdas visibles y cajas contrastadas individualmente (no documentos independientes).
DIAG={'Filipino_Grade1_Braille/grade1_dataset_updated/test/images/400-p_jpg.rf.7e4a682cd157bf05393a011f555951a1.jpg': {'sha256': 'e0f93f72d38b0d3c46d9cbf54fcecb958daf7d7c2e4b4c718b33992b5e7b94bb', 'annotation_sha256': '491e20c92f1db2fd63f0c27b32b2b34003195531ab61b2f608f8b3972bc58b28', 'case': 29, 'boxes': [[0.434375, 0.37968749999999996, 0.565625, 0.5953125, 15]]}, 'Filipino_Grade1_Braille/grade1_dataset_updated/test/images/713-yaman_jpg.rf.626d24ad4e8a6223c86ebe4cb567d227.jpg': {'sha256': '3950499db2682f5ea7500b9d04a4e8128f11f67403747734e5e767d4f828648f', 'annotation_sha256': 'c1547511fccc6d0eee83a9d5c0dba65539c1bd54430321c3c224c973a80f2b22', 'case': 30, 'boxes': [[0.41328125000000004, 0.36796874999999996, 0.57265625, 0.63671875, 61]]}, 'Filipino_Grade1_Braille/grade1_dataset_updated/train/images/631-f_jpg.rf.2f8bd275c367ab8e226ab03f3b9b42c2.jpg': {'sha256': '4a63bcdf3fe31001c7645b962293b40b627eb1b0d3c0be80a17b8fcdb46201b4', 'annotation_sha256': '7d12cdee8dc0d282934d4a96d0fb0c9a28cb8049d64c200c82a9e71925ba2302', 'case': 33, 'boxes': [[0.402437940722452, 0.41325099638576274, 0.5628867340865414, 0.640731622652804, 11]]}, 'Filipino_Grade1_Braille/grade1_dataset_updated/train/images/428-D_jpg.rf.4120987d1f547738c25e23fcff9ad430.jpg': {'sha256': '0dd27432ea7088972092c4cdb71180cca06677a91983848f769e760f6a1319a1', 'annotation_sha256': '82593fb4672a375b384dabc9ee0771f8c0e4d4ca733363bb7ebca4734be6c96d', 'case': 41, 'boxes': [[0.4711342772517764, 0.37499507391791287, 0.6002421639481388, 0.5952177619350939, 25], [0.27818370858532193, 0.3756779686107753, 0.40729159528168424, 0.5959006566279563, 32]]}, 'Filipino_Grade1_Braille/grade1_dataset_updated/train/images/274_jpg.rf.2726f767e41df667128019f52af1efec.jpg': {'sha256': '6273e7bfed7b2bf71f8c9a0a4d61438f3a834c24b4f0daa11e5ffc47e17c54ac', 'annotation_sha256': 'b2bff321f0c4a4f5ab64ebf853417a30114dd0c50a497013281479d3caaa850a', 'case': 44, 'boxes': [[0.16015625, 0.46484375, 0.26015625, 0.60234375, 27], [0.44140625, 0.46171875000000007, 0.54140625, 0.59921875, 19], [0.7281249999999999, 0.45781250000000007, 0.828125, 0.5953125, 10]]}}

TILE=512
PAGE_WIDTH=1536
OVERLAP=.35
DENSE_FILIPINO_BOXES=25
from PIL import ImageDraw
def intervals(length):
    if length <= TILE: return [0]
    step = max(1, round(TILE*(1-OVERLAP)))
    return sorted(set(list(range(0, length-TILE+1, step)) + [length-TILE]))

def area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])

def intersection(a,b):
    return (max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3]))

def whole_view(im, bxs):
    scale = min(TILE/im.width,TILE/im.height)
    w,h = max(1,round(im.width*scale)),max(1,round(im.height*scale))
    ox,oy=(TILE-w)//2,(TILE-h)//2
    canvas=Image.new('RGB',(TILE,TILE),(230,230,230))
    canvas.paste(im.resize((w,h),Image.Resampling.LANCZOS),(ox,oy))
    labels=[(i,(a*w+ox,b*h+oy,c*w+ox,d*h+oy),int(k)) for i,(a,b,c,d,k) in enumerate(bxs)]
    return canvas, labels, {'mode':'whole','x':ox,'y':oy,'scaled_w':w,'scaled_h':h,'masked':0}

def make_views(im, bxs, source):
    if source=='Filipino_Grade1_Braille' and len(bxs)<DENSE_FILIPINO_BOXES:
        return [whole_view(im,bxs)], 0
    w=PAGE_WIDTH; h=max(1,round(im.height*w/im.width))
    scaled=im.resize((w,h),Image.Resampling.LANCZOS)
    px=[(a*w,b*h,c*w,d*h,int(k)) for a,b,c,d,k in bxs]
    views=[]; seen=set(); skipped=0
    for y in intervals(h):
        for x in intervals(w):
            rect=(x,y,min(x+TILE,w),min(y+TILE,h))
            keep=[]; partial=[]
            for i,b in enumerate(px):
                hit=intersection(b,rect)
                if area(hit)<=0: continue
                translated=(hit[0]-x,hit[1]-y,hit[2]-x,hit[3]-y)
                if area(hit)/area(b)>=1-1e-10:
                    keep.append((i,translated,b[4]))
                else: partial.append(translated)
            # Expand partial bounds as raster drawing does, avoid masking any kept cell.
            erase=[(max(0,math.floor(a)),max(0,math.floor(b)),
                    min(TILE-1,math.ceil(c)),min(TILE-1,math.ceil(d))) for a,b,c,d in partial]
            if any(area(intersection((a,b,c+1,d+1),label[1]))>0
                   for a,b,c,d in erase for label in keep):
                skipped+=1
                continue
            patch=Image.new('RGB',(TILE,TILE),(230,230,230))
            patch.paste(scaled.crop(rect))
            if erase:
                color=tuple(np.median(np.asarray(patch),axis=(0,1)).astype(int).tolist())
                draw=ImageDraw.Draw(patch)
                for q in erase: draw.rectangle(q,fill=color)
            views.append((patch,keep,{'mode':'tile','x':x,'y':y,'scaled_w':w,'scaled_h':h,'masked':len(erase)}))
            seen.update(i for i,_,_ in keep)
    if len(seen)!=len(bxs) or not views:
        img,labels,meta=whole_view(im,bxs)
        views.append((img,labels,{**meta,'mode':'whole_fallback'}))
    return views,skipped

def yolo_line(box,mask):
    a,b,c,d=box
    require(0<=a<c<=TILE and 0<=b<d<=TILE and 1<=mask<=63,'Caja transformada inválida.')
    v=((a+c)/(2*TILE),(b+d)/(2*TILE),(c-a)/TILE,(d-b)/TILE)
    line=f'{mask-1} '+' '.join(f'{x:.8f}' for x in v)
    rounded=list(map(float,line.split()[1:]))
    require(rounded[2]>0 and rounded[3]>0, 'Caja degenerada por redondeo.')
    return line


def plan(root, run, expected_run=V43_ID):
    P1=root/'01_Datasets'/'processed_v41'/'runs'/P1_ID
    require(sha(P1/'integrity_sha256.json')==P1_INT,'Registro fase 1 distinto')
    h=rd(P1/'integrity_sha256.json')
    require(sha(P1/'manifest_maestro.csv')==P1_MAN,'Manifiesto fase 1 distinto')
    for name in ('pilot_boxes.json','near_pairs_pending.csv','pilot_train.csv','pilot_val.csv'):
        require(sha(P1/name)==h[name],f'Insumo alterado: {name}')
    master=csv(P1/'manifest_maestro.csv')
    require(master.id.is_unique,'IDs maestros duplicados')
    locked=master[master.split.isin(LOCKED)]
    require(len(locked)==2403,'Cantidad reservada distinta')
    old=rd(run/'CONSOLIDATION_V43_STATUS.json')
    require(old['run_id']==expected_run and old['phase1_run']==P1_ID and old['pilot_run']==PILOT_ID,'Corrida v4.3 inesperada')
    require(old['candidate_originals']==4315 and old['locked_count']==2403 and old['new_pages']==0,'Candidatura distinta de la revisada')
    integ=rd(run/'integrity_v43.json')
    for name in ('CONSOLIDATION_V43_STATUS.json','provisional_manifest.csv','provisional_boxes.json','pares_desarrollo.csv','pares_custodia_solo_metadatos.csv','locked_inventory.csv','exclusiones_aplicadas.csv'):
        require(sha(run/name)==integ[name],f'Archivo v4.3 alterado: {name}')
    m=csv(run/'provisional_manifest.csv')
    b=rd(run/'provisional_boxes.json')
    pb=rd(P1/'pilot_boxes.json')
    require(len(m)==4315 and m.id.is_unique and set(m.id)==set(b),'Candidatura no coincide')
    require(set(m.id).isdisjoint(locked.id),'Candidatura contiene reservados')
    require(set(m.id).issubset(pb),'Candidato fuera del piloto')
    cols=['source','split','group_id','physical_page_id','leakage_component','sha256','rgb_sha256','annotation_sha256','abs_path','annotation_path','width','height','text_sha256']
    require(m.set_index('id')[cols].equals(master.set_index('id').loc[m.id,cols]),'Metadatos alterados respecto a fase 1')
    selected=m[m.source.isin(SYNTH|{'BrailleLens'}) | m.id.isin(DIAG)].copy()
    require(selected.source.value_counts().to_dict()=={'Sintetico_Espanol_v4':540,'BrailleLens':21,'Sintetico_Patrones_v41':12,'Filipino_Grade1_Braille':5},'Conteos de fuentes distintos')
    selected['split_original']=selected['split']
    charts=selected[selected.group_id.isin(HELD_CHARTS)]
    require(len(charts)==4 and set(charts.source)=={'Sintetico_Patrones_v41'} and set(charts.split)=={'train'},'Grupos sinteticos distintos')
    require(set(charts.id)==set(master[master.group_id.isin(HELD_CHARTS)].id),'Reparticion incompleta de grupo')
    selected.loc[selected.group_id.isin(HELD_CHARTS),'split']='val'
    require(set(selected.loc[selected.source=='BrailleLens','split'])=={'train'},'BrailleLens no debe cambiar de rol')
    for i,d in DIAG.items():
        r=selected[selected.id==i].iloc[0]
        require(r.split=='val' and r.sha256==d['sha256'] and r.annotation_sha256==d['annotation_sha256'],'Diagnostico distinto')
        require(b[i]==d['boxes'],'Cajas diagnosticas modificadas')
    selected.loc[selected.id.isin(DIAG),'split']='diagnostic'
    selected['modality']=selected.source.map(lambda s:'synthetic' if s in SYNTH else 'physical_photo')
    for r in selected.itertuples(index=False):
        require(b[r.id]==pb[r.id] and len(b[r.id])==int(r.num_boxes),'Anotacion no identica al piloto')
        require(all(len(z)==5 and 0<=z[0]<z[2]<=1 and 0<=z[1]<z[3]<=1 and int(z[4])==z[4] and 1<=z[4]<=63 for z in b[r.id]),'Caja invalida')
    for col in ('id','group_id','physical_page_id','leakage_component','component_v43','sha256','rgb_sha256','text_sha256'):
        nonempty=selected[selected[col]!='']
        require(not (nonempty.groupby(col).split.nunique()>1).any(),f'Cruce entre roles activos: {col}')
        if col in locked.columns:
            require(set(nonempty[col]).isdisjoint(set(locked[col])- {''}),f'Cruce con reservados: {col}')
    roles=selected.set_index('id').split.to_dict()
    # Confirmar que la redistribucion no reintroduce un enlace cercano entre roles.
    pairs=pd.concat([csv(run/'pares_desarrollo.csv'),csv(run/'pares_custodia_solo_metadatos.csv')],ignore_index=True)
    for p in pairs.itertuples(index=False):
        if p.decision=='different_documents': continue
        if p.a in roles and p.b in roles:
            require(roles[p.a]==roles[p.b],'Par cercano atraviesa roles nuevos')
        elif (p.a in roles and p.split_b in LOCKED) or (p.b in roles and p.split_a in LOCKED):
            raise RuntimeError('Relacion reservada no resuelta')
    # Ningun grupo de patrones reasignado puede compartir componente con otra fila original.
    for c in ('group_id','physical_page_id','leakage_component','sha256','rgb_sha256','text_sha256'):
        vals=set(charts[c])- {''}
        require(set(master[master[c].isin(vals)].id)<=set(charts.id),f'Grupo reasignado comparte {c}')
    require(selected.groupby('split').size().to_dict()=={'diagnostic':5,'train':509,'val':64},'Distribucion no prevista')
    coverage={}
    for sp,g in selected.groupby('split'):
        cc=Counter(int(z[4]) for i in g.id for z in b[i])
        coverage[sp]={str(k):cc[k] for k in range(1,64)}
    for sp in ('train','val'):require(all(coverage[sp].values()),f'Faltan clases: {sp}')
    return selected,b,coverage,integ

def local(root, oldpath):
    p=PurePosixPath(oldpath)
    require(p.is_absolute() and p.is_relative_to(ORIGINAL),'Ruta original no reconocida')
    return safe(root,p.relative_to(ORIGINAL).as_posix())

def read_image(root,r):
    p=local(root,r.abs_path)
    data=p.read_bytes()
    require(hashlib.sha256(data).hexdigest()==r.sha256,f'Imagen alterada: {r.id}')
    with Image.open(BytesIO(data)) as raw:
        require(raw.getexif().get(274,1) in (None,1),'Orientacion EXIF inesperada')
        im=raw.convert('RGB')
    require(im.size==(int(r.width),int(r.height)) and hashlib.sha256(im.tobytes()).hexdigest()==r.rgb_sha256,'Pixeles/dimensiones distintos')
    if r.annotation_path:
        require(sha(local(root,r.annotation_path))==r.annotation_sha256,f'Anotacion original distinta: {r.id}')
    return im

def main():
    pa=argparse.ArgumentParser(description='Exporta un dataset experimental v4.3, sin reabrir test ni repetir auditorias.')
    pa.add_argument('--root',type=Path,default=Path(r'H:\Mi unidad\BrailleScan-R'))
    pa.add_argument('--work-root',type=Path,default=Path.home()/'BrailleScan_R_local')
    pa.add_argument('--confirmo-uso-interno',action='store_true',help='Confirmo derechos de uso interno de las fuentes y procedencia propia de los sinteticos.')
    pa.add_argument('--confirmo-alcance-desarrollo',action='store_true',help='Acepto que este conjunto solo permite desarrollo; no prueba generalizacion fisica ni evaluacion final.')
    args=pa.parse_args()
    require(args.confirmo_uso_interno and args.confirmo_alcance_desarrollo,'Se requieren ambas confirmaciones explicitas; no se cambia ningun archivo.')
    require(not args.work_root.resolve().is_relative_to(args.root.resolve()),'La salida debe quedar en SSD local')
    run=args.work_root/'04_Consolidacion_v43'/'runs'/V43_ID
    selected,b,cov,integ=plan(args.root,run)
    print(selected.groupby(['split','source']).size().to_string())
    print('PASS: 63 clases train/val sintetica; diagnostico fisico de 5 recortes, sin independencia documental demostrada.')
    # Estimacion conservadora de espacio: 220 KiB por mosaico mas 3 GiB de reserva.
    budget=0
    for r in selected.itertuples(index=False):
        budget+=1 if r.source=='Filipino_Grade1_Braille' else len(intervals(PAGE_WIDTH))*len(intervals(max(1,round(int(r.height)*PAGE_WIDTH/int(r.width)))))+1
    require(shutil.disk_usage(args.work_root).free>=3*2**30+budget*220*1024,'SSD insuficiente; libera espacio antes de exportar.')
    out=args.work_root/'04_Consolidacion_v43'/'desarrollo'/ (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:6])
    out.mkdir(parents=True,exist_ok=False)
    ds=out/'dataset_yolo'
    for sp in ('train','val','diagnostic'):
        (ds/'images'/sp).mkdir(parents=True)
        (ds/'labels'/sp).mkdir(parents=True)
    audit=[]; coverage=[]
    for r in tqdm(selected.itertuples(index=False),total=len(selected),desc='Exportar mosaicos'):
        require(shutil.disk_usage(out).free>=3*2**30,'SSD sin reserva; exportacion incompleta.')
        im=read_image(args.root,r); bs=b[r.id]
        vv,_=make_views(im,bs,r.source); seen=set()
        for j,(im2,labels,meta) in enumerate(vv):
            name=hashlib.sha256(r.id.encode()).hexdigest()[:32]+f'_{j:03d}'
            ip=ds/'images'/r.split/(name+'.jpg');lp=ds/'labels'/r.split/(name+'.txt')
            require(not ip.exists() and not lp.exists(),'Colision de nombre')
            im2.save(ip,quality=90,subsampling=0)
            lp.write_text('\n'.join(yolo_line(bb,k) for _,bb,k in labels),encoding='utf8')
            seen.update(i for i,_,_ in labels)
            audit.append(dict(view=name,parent_id=r.id,source=r.source,split=r.split,modality=r.modality,component=r.component_v43,num_boxes=len(labels),image_sha256=sha(ip),label_sha256=sha(lp),**meta))
        require(seen==set(range(len(bs))),'Perdida de cajas')
        coverage.append(dict(id=r.id,split=r.split,boxes=len(bs),covered=len(seen),views=len(vv)))
    a=pd.DataFrame(audit);c=pd.DataFrame(coverage)
    require(set(a.parent_id)==set(selected.id) and c.boxes.eq(c.covered).all(),'Cobertura incorrecta')
    for col in ('parent_id','component','image_sha256'):
        require(not (a.groupby(col).split.nunique()>1).any(),f'Cruce de vistas {col}')
    for sp in ('train','val','diagnostic'):
        require(len(list((ds/'images'/sp).glob('*.jpg')))==len(a[a.split==sp]),'Conteo imagen')
        require(len(list((ds/'labels'/sp).glob('*.txt')))==len(a[a.split==sp]),'Conteo etiqueta')
    base=dict(path=str(ds.resolve()),train='images/train',val='images/val',nc=63,names={i:f'mask_{i+1:02d}' for i in range(63)})
    (ds/'data.yaml').write_text(yaml.safe_dump(base,sort_keys=False),encoding='utf8')
    (ds/'diagnostic.yaml').write_text(yaml.safe_dump({**base,'val':'images/diagnostic'},sort_keys=False),encoding='utf8')
    tab(out/'manifest.csv',selected);tab(out/'tile_manifest.csv',a);tab(out/'coverage.csv',c)
    write(out/'class_coverage.json',cov)
    write(out/'scope.json',dict(scope='controlled_development_only',user_confirmed_internal_use=True,user_confirmed_development_scope=True,phase1_run=P1_ID,pilot_run=PILOT_ID,v43_run=V43_ID,base_integrity_sha256=sha(run/'integrity_v43.json'),synthetic_groups_moved=sorted(HELD_CHARTS),training_sources=sorted(SYNTH|{'BrailleLens'}),source_permissions_evidence={'BrailleLens':'https://huggingface.co/datasets/BrailleLens/Annotated_braille_page_dataset (CC BY 4.0, LabelMe doce paginas)', 'Filipino':'data.yaml version 3, CC BY 4.0; cinco recortes contrastados, sin certificar corpus completo','Synthetic':'Procedencia propia confirmada por operador'},diagnostic_cases=DIAG,limitations=['Todas las muestras ya estuvieron disponibles en el piloto.','Val sintetica no demuestra generalizacion fisica.','Los cinco recortes fisicos NO son paginas/documentos independientes demostrados.','No se usa best.pt del piloto; entrenamiento nuevo desde yolov8n.pt generico.','No se autoriza test, calibracion, riesgo, publicacion ni evaluacion final.']))
    integrity={str(p.relative_to(out).as_posix()):sha(p) for p in out.iterdir() if p.is_file()}
    integrity['dataset_yolo/data.yaml']=sha(ds/'data.yaml')
    integrity['dataset_yolo/diagnostic.yaml']=sha(ds/'diagnostic.yaml')
    write(out/'integrity.json',integrity)
    status=dict(status='DEV_DATASET_READY',ready_for_development_training=True,ready_for_detector_training=False,ready_for_training=False,ready_for_final_evaluation=False,ready_for_risk=False,ready_for_publication=False,ready_for_external_evaluation=False,train_originals=509,val_synthetic_originals=64,diagnostic_physical_originals=5,train_masks=63,val_synthetic_masks=63,diagnostic_masks=sum(v>0 for v in cov['diagnostic'].values()),exported_views=len(a),integrity_sha256=sha(out/'integrity.json'),data_yaml=str(ds/'data.yaml'),diagnostic_yaml=str(ds/'diagnostic.yaml'))
    write(out/'DEV_DATASET_READY.json',status)
    print(json.dumps(status,ensure_ascii=False,indent=2))
    print('SALIDA:',out)
if __name__=='__main__':
    try: main()
    except Exception as e:
        print('BLOQUEADO:',e,file=sys.stderr)
        sys.exit(1)
