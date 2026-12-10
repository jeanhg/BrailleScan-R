"""BrailleScan-R | prototipo web local de demostración. No evaluación científica.
Requiere reconstruir_documentos_v43.py y mejorar_inferencia_fisica_v43.py.
Ejecutar con la .venv original: python braillescan_prototipo_v43.py
"""
import argparse
import base64
import hashlib
import http.server
import io
import ipaddress
import json
import secrets
import sys
import threading
import time
import urllib.parse
import warnings
import webbrowser
from pathlib import Path, PurePosixPath

from PIL import Image, ImageOps, UnidentifiedImageError
import reconstruir_documentos_v43 as r
import mejorar_inferencia_fisica_v43 as f

PHASE6_ID = "20261209T225835Z_bd9d26"
MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 16_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
PROFILES = {
    "synthetic": ("desarrollo_v43", "Página sintética", "mosaicos"),
    "crop": ("piloto_v41", "Recorte físico", "imagen completa"),
    "physical": ("piloto_v41", "Página física completa (experimental)", "mosaicos"),
}

HTML = r'''<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BrailleScan-R | Prototipo</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f7fa;color:#132339;font:16px/1.5 system-ui,sans-serif}
header{background:#10273e;color:#fff;padding:18px 24px}header p{margin:4px 0;color:#c2d7e5}
main{max-width:1050px;margin:auto;padding:18px}h1,h2,h3{margin:0 0 10px}h1{font-size:1.55rem}h2{font-size:1.2rem}
.panel{background:white;border:1px solid #d7e1e9;border-radius:14px;padding:18px;margin-bottom:14px}
.note{border-left:4px solid #bb850a;background:#fff6df;padding:12px;border-radius:4px;margin-bottom:14px}
.columns{display:grid;grid-template-columns:1fr 1fr;gap:14px}label{font-weight:600;display:block;margin-top:10px}
select,input[type=file],textarea{width:100%;padding:10px;border:1px solid #64788b;border-radius:8px;background:white;color:#132339;font:inherit}
button{background:#135c80;border:none;border-radius:8px;padding:12px 16px;font:600 1rem system-ui;color:white;cursor:pointer}
button.secondary{background:#e9f0f5;color:#17334a;border:1px solid #9bb0be}button:disabled{opacity:.5;cursor:default}
button:focus-visible,input:focus-visible,select:focus-visible,textarea:focus-visible{outline:3px solid #e29a20;outline-offset:2px}
.actions{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}.muted{color:#4d6578;font-size:.92rem}
img{max-width:100%;height:auto;display:block;margin:auto;border-radius:8px;background:#e7edf2}img[hidden]{display:none}
textarea{min-height:120px;resize:vertical}#braille{font-size:1.3rem;letter-spacing:.06em;min-height:85px}
.stats{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}.stat{background:#e8f2f8;padding:7px 12px;border-radius:8px}
#status{font-weight:600;min-height:24px}#warnings{white-space:pre-wrap;overflow-wrap:anywhere}small{color:#4d6578}
@media(max-width:690px){.columns{grid-template-columns:1fr}main{padding:12px}.panel{padding:14px}}
</style></head><body>
<header><h1>BrailleScan-R</h1><p>Reconocimiento óptico de braille · prototipo v4.3</p></header>
<main>
<div class="note"><strong>Demostración experimental.</strong> El texto puede contener errores u omisiones. No está validado para lectura autónoma de documentos físicos. No utilices documentos médicos, legales ni información importante. No uses imágenes de las particiones reservadas.</div>
<section class="panel">
<h2>1. Elegir imagen y perfil</h2>
<label for="sample">Ejemplos de desarrollo del repositorio</label>
<select id="sample"><option value="">Selecciona un ejemplo</option></select>
<div class="actions"><button id="example">Cargar ejemplo</button></div>
<label for="file">O cargar una imagen propia de demostración (JPG, PNG o WebP)</label>
<input type="file" id="file" accept="image/jpeg,image/png,image/webp">
<label style="font-weight:normal"><input id="confirm" type="checkbox"> Confirmo que la imagen cargada no pertenece a evaluación final, test, calibración ni riesgo.</label>
<label for="profile">Perfil de reconocimiento (selección manual)</label><select id="profile">
<option value="synthetic">Página sintética — desarrollo v4.3</option>
<option value="crop">Recorte físico — piloto v4.1</option>
<option value="physical">Página física completa — piloto v4.1, experimental</option></select>
<p class="muted">Orienta el documento horizontalmente para que las líneas sean legibles. El perfil de recorte es para muestras de unas pocas celdas; la página completa usa mosaicos.</p>
<div class="actions"><button id="run" disabled>Reconocer braille</button><button class="secondary" id="clear">Limpiar</button></div>
<p id="status" role="status" aria-live="polite">Selecciona una imagen para comenzar.</p>
</section>
<div class="columns"><section class="panel"><h2>2. Imagen original</h2><img id="original" alt="Imagen original seleccionada" hidden><p id="originalEmpty" class="muted">Todavía no hay imagen.</p></section>
<section class="panel"><h2>3. Detecciones</h2><img id="annotated" alt="Celdas braille detectadas y sus máscaras" hidden><p id="annotatedEmpty" class="muted">Las cajas aparecerán al realizar el reconocimiento.</p><div id="stats" class="stats"></div></section></div>
<section class="panel"><h2>4. Reconstrucción y texto</h2>
<label for="braille">Braille Unicode</label><textarea id="braille" readonly></textarea>
<label for="text">Texto español experimental (editable para revisión)</label><textarea id="text"></textarea>
<div class="actions"><button id="speak" disabled>Escuchar texto</button><button class="secondary" id="stop">Detener voz</button><button class="secondary" id="download" disabled>Descargar texto</button></div>
<p id="voice" role="status" class="muted">La voz depende de que el navegador disponga de una voz local en español.</p>
<details><summary>Advertencias y detalles del reconocimiento</summary><p id="warnings" class="muted">Sin resultados todavía.</p></details>
</section><p class="muted">Procesamiento local en tu computadora. Las imágenes y el texto no se guardan automáticamente. La descarga es voluntaria. Las puntuaciones del modelo no son probabilidades calibradas de acierto.</p>
</main><script>
"use strict";
const by=id=>document.getElementById(id);
let sampleId=null,file=null,previewURL=null,loading=false,options=[];
const status=(s)=>{by("status").textContent=s;};
function update(){by("run").disabled=loading||(!sampleId&&!file)||(!!file&&!by("confirm").checked);by("example").disabled=loading;by("sample").disabled=loading;by("file").disabled=loading;by("profile").disabled=loading;by("confirm").disabled=loading;by("clear").disabled=loading;}
function clearResults(){by("annotated").hidden=true;by("annotated").removeAttribute("src");by("annotatedEmpty").hidden=false;by("stats").replaceChildren();by("braille").value="";by("text").value="";by("warnings").textContent="Sin resultados todavía.";by("speak").disabled=true;by("download").disabled=true;if(window.speechSynthesis)window.speechSynthesis.cancel();}
function showOriginal(src){by("original").src=src;by("original").hidden=false;by("originalEmpty").hidden=true;}
function clearPreview(){if(previewURL){URL.revokeObjectURL(previewURL);previewURL=null;}by("original").hidden=true;by("original").removeAttribute("src");by("originalEmpty").hidden=false;}
async function init(){try{const response=await fetch("api/examples");if(!response.ok)throw Error("No se pueden cargar los ejemplos.");options=await response.json();for(const a of options){const o=document.createElement("option");o.value=a.id;o.textContent=a.label;by("sample").append(o);}}catch(e){status(e.message);}}
by("example").addEventListener("click",()=>{const val=by("sample").value;if(!val){status("Selecciona un ejemplo.");return;}sampleId=val;file=null;by("file").value="";by("confirm").checked=false;clearResults();clearPreview();const chosen=options.find(a=>a.id===val);by("profile").value=chosen.profile;showOriginal("api/example/"+encodeURIComponent(val));status("Ejemplo seleccionado. Pulsa Reconocer braille.");update();});
by("file").addEventListener("change",()=>{file=by("file").files[0]||null;sampleId=null;by("sample").value="";by("confirm").checked=false;clearResults();clearPreview();if(file){previewURL=URL.createObjectURL(file);showOriginal(previewURL);by("profile").value="physical";status("Selecciona un perfil y confirma que la imagen no está reservada.");}else status("Selecciona una imagen.");update();});
by("confirm").addEventListener("change",update);
by("profile").addEventListener("change",()=>{clearResults();status("Perfil seleccionado. Ejecuta el reconocimiento.");});
by("clear").addEventListener("click",()=>{sampleId=null;file=null;by("file").value="";by("sample").value="";by("confirm").checked=false;clearResults();clearPreview();status("Selecciona una imagen para comenzar.");update();});
by("run").addEventListener("click",async()=>{loading=true;update();clearResults();status("Procesando imagen en la GPU...");try{
const q=new URLSearchParams({profile:by("profile").value});let opts;
if(sampleId){q.set("sample",sampleId);opts={method:"POST"};}else{q.set("confirmed","yes");opts={method:"POST",headers:{"Content-Type":"application/octet-stream"},body:file};}
const response=await fetch("api/infer?"+q,opts);const data=await response.json();if(!response.ok)throw Error(data.error||"Error de inferencia.");
by("annotated").src="data:image/jpeg;base64,"+data.annotated;by("annotated").hidden=false;by("annotatedEmpty").hidden=true;
for(const label of [data.model,data.cells+" celdas",data.lines+" líneas",data.views+" vistas",data.elapsed_s+" s"]){const span=document.createElement("span");span.className="stat";span.textContent=label;by("stats").append(span);}
by("braille").value=data.braille;by("text").value=data.text;by("warnings").textContent=data.warnings.join("\n");by("speak").disabled=!data.text;by("download").disabled=!data.text;status(data.cells?"Reconocimiento terminado. Revisa el texto antes de usarlo.":"No se detectaron celdas: cambia perfil, orientación o imagen.");
}catch(e){status(e.message);}finally{loading=false;update();}});
by("text").addEventListener("input",()=>{const empty=!by("text").value.trim();by("speak").disabled=empty;by("download").disabled=empty;});
by("speak").addEventListener("click",()=>{if(!window.speechSynthesis){by("voice").textContent="Este navegador no admite síntesis de voz.";return;}const voices=window.speechSynthesis.getVoices().filter(v=>v.localService&&v.lang.toLowerCase().startsWith("es"));if(!voices.length){by("voice").textContent="No hay una voz local en español disponible. Instálala en el dispositivo o prueba otro navegador.";return;}window.speechSynthesis.cancel();const u=new SpeechSynthesisUtterance(by("text").value);u.voice=voices[0];u.lang=voices[0].lang;u.rate=.95;u.onstart=()=>by("voice").textContent="Leyendo texto experimental...";u.onend=()=>by("voice").textContent="Lectura finalizada.";u.onerror=()=>by("voice").textContent="No fue posible reproducir la voz.";window.speechSynthesis.speak(u);});
by("stop").addEventListener("click",()=>{if(window.speechSynthesis)window.speechSynthesis.cancel();by("voice").textContent="Voz detenida.";});
by("download").addEventListener("click",()=>{const a=document.createElement("a");const blob=new Blob([by("text").value],{type:"text/plain;charset=utf-8"});const url=URL.createObjectURL(blob);a.href=url;a.download="braillescan_texto_experimental.txt";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
if(window.speechSynthesis)window.speechSynthesis.getVoices();update();init();
</script></body></html>'''

def load_image(data):
    if len(data)>MAX_BYTES:
        raise ValueError("Imagen demasiado grande (máximo 12 MB).")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as source:
                if source.format not in {"JPEG","PNG","WEBP"}:
                    raise ValueError("Formato no admitido. Usa JPG, PNG o WebP.")
                if source.width*source.height>MAX_PIXELS:
                    raise ValueError("Máximo 16 megapíxeles.")
                if min(source.size)<32 or max(source.size)/min(source.size)>5:
                    raise ValueError("Dimensiones o proporción no admitidas; recorta o gira la imagen.")
                source.load()
                if "A" in source.getbands() or "transparency" in source.info:
                    rgba=ImageOps.exif_transpose(source).convert("RGBA")
                    bg=Image.new("RGBA",rgba.size,"white");bg.alpha_composite(rgba)
                    return bg.convert("RGB")
                return ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ValueError("No se pudo abrir la imagen o su tamaño excede el límite.")

def jpg(im):
    copy=im.copy()
    copy.thumbnail((1600,1600))
    stream=io.BytesIO()
    copy.save(stream,format="JPEG",quality=88)
    return stream.getvalue()

def build_examples(root,manifest):
    entries={}
    # Sólo val sintética y los cinco diagnósticos de desarrollo.
    for n,row in enumerate(manifest.itertuples(index=False),1):
        if row.source=="Sintetico_Espanol_v4":
            profile="synthetic";label=f"Español sintético · {row.group_id} · {Path(row.id).name}"
        elif row.source=="Sintetico_Patrones_v41":
            profile="synthetic";label=f"Patrones de 63 máscaras · {Path(row.id).name}"
        elif row.split=="diagnostic":
            profile="crop";label=f"Recorte físico · {Path(row.id).name}"
        else:
            raise RuntimeError("Ejemplo no autorizado")
        old=PurePosixPath(row.abs_path)
        r.require(old.is_relative_to(r.ORIGINAL),"Ruta inesperada")
        entries[str(n)]=dict(id=str(n),label=label,profile=profile,path=r.safe(root,old.relative_to(r.ORIGINAL).as_posix()),sha=row.sha256)
    r.require(len(entries)==69,"Inventario de ejemplos distinto")
    return entries

class Engine:
    def __init__(self,work,root):
        dev,manifest,_=r.verify(work,root)
        pilot=f.verify_pilot(work,root)
        phase6=r.read(work/"06_Mejora_Fisica_v43"/"runs"/PHASE6_ID/"PHYSICAL_DEVELOPMENT_COMPLETE.json")
        expected={"model":"piloto_v41","scale":1.0,"preprocess":"original","confidence":.25,"TP":8,"FP":0,"FN":0}
        candidate=phase6["exploratory_candidate"]
        r.require(phase6["status"]=="PHYSICAL_DEVELOPMENT_COMPLETE" and phase6["dataset_id"]==r.DATASET_ID and phase6["baseline_reproduced"] and all(candidate[k]==v for k,v in expected.items()),"Fase 06 inesperada o no completa")
        from ultralytics import YOLO
        import torch,ultralytics
        r.require(ultralytics.__version__==r.VERSION and torch.cuda.is_available(),"Usa .venv original con CUDA")
        self.models={"desarrollo_v43":YOLO(str(dev)),"piloto_v41":YOLO(str(pilot))}
        for m in self.models.values():
            r.require(m.names=={i:f"mask_{i+1:02d}" for i in range(63)},"Mapa de clases distinto")
        self.examples=build_examples(root,manifest)
        # Rechazar coincidencias exactas de archivos reservados mediante metadatos,
        # sin abrir imágenes ni anotaciones de esas particiones.
        import pandas as pd
        p1=root/"01_Datasets"/"processed_v41"/"runs"/r.PHASE1
        meta=p1/"manifest_maestro.csv"
        r.require(r.sha(meta)=="46cd7775f2319dca153c1be18cb30c1d49239dc5ee07fb01bacd27656afddac1","Manifiesto original modificado")
        frame=pd.read_csv(meta,dtype=str,keep_default_na=False,encoding="utf-8-sig")
        reserved=frame[~frame.split.isin(["train","val"])]
        self.reserved_hashes=set(reserved.sha256)-{""}
        self.reserved_rgb=set(reserved.rgb_sha256)-{""}
        self.lock=threading.Lock()

    def example(self,sample):
        if sample not in self.examples:
            raise ValueError("Ejemplo no disponible.")
        row=self.examples[sample]
        data=row["path"].read_bytes()
        r.require(hashlib.sha256(data).hexdigest()==row["sha"],"Ejemplo modificado")
        return load_image(data)

    def upload(self,data):
        if hashlib.sha256(data).hexdigest() in self.reserved_hashes:
            raise ValueError("La imagen corresponde a una partición reservada.")
        im=load_image(data)
        if hashlib.sha256(im.tobytes()).hexdigest() in self.reserved_rgb:
            raise ValueError("La imagen corresponde a una partición reservada.")
        return im

    def recognize(self,im,profile):
        return recognize(self.models, self.lock, im,profile)

def recognize(models,lock,im,profile):
    if profile not in PROFILES:
        raise ValueError("Perfil desconocido.")
    model_name,_,_=PROFILES[profile]
    start=time.perf_counter()
    if not lock.acquire(blocking=False):
        raise ValueError("Hay otro reconocimiento en curso. Intenta nuevamente.")
    try:
        if profile=="crop":
            cells=f.infer(models[model_name],im,1.0,"original",.25)
            views=1
        else:
            cells,views,_=r.infer(models[model_name],im,False)
        if len(cells)>2500:
            raise ValueError("Demasiadas detecciones. Divide la página en secciones.")
        rows=r.layout(cells,*im.size)
        text,notes=r.decode_es(rows)
        details=["Resultado experimental; la ausencia de detecciones no garantiza ausencia de celdas.",
                 "La confianza del detector no está calibrada. Revisa todas las palabras."]
        if profile=="physical":
            details.append("Página física completa: mosaicos con piloto v4.1; esta ruta no cuenta con evaluación independiente ni diagnóstico de páginas completas.")
        elif profile=="crop":
            details.append("Perfil ajustado sobre cinco recortes conocidos; no se demuestra generalización física. La decodificación española de recortes de otros idiomas puede no corresponder al texto original.")
        else:
            details.append("Modelo de desarrollo especializado en imágenes sintéticas. Decodificador de signografía básica del generador, no traductor oficial.")
        low=sum(c["confidence"]<.5 or bool(c.get("alternative_masks")) for c in cells)
        details.append(f"Celdas con confianza menor a 0.50 o alternativas: {low}. Este indicador no detecta todas las omisiones.")
        details.extend(notes)
        return dict(model=model_name,profile=profile,cells=len(cells),lines=len(rows),views=views,elapsed_s=round(time.perf_counter()-start,2),
                    braille=r.unicode_rows(rows),text=text,warnings=details,
                    annotated=base64.b64encode(jpg(r.annotate(im,rows))).decode("ascii"))
    finally:
        lock.release()

def handler(engine,token):
    prefix="/"+token+"/"
    class Handler(http.server.BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(120)
        def answer(self,status,body,ctype):
            self.send_response(status)
            self.send_header("Content-Type",ctype)
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Referrer-Policy","no-referrer")
            self.send_header("Content-Security-Policy","default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)
        def js(self,status,obj):
            self.answer(status,json.dumps(obj,ensure_ascii=False,allow_nan=False).encode("utf-8"),"application/json; charset=utf-8")
        def route(self):
            u=urllib.parse.urlsplit(self.path)
            if not u.path.startswith(prefix):return None,{}
            return u.path[len(prefix):],urllib.parse.parse_qs(u.query)
        def log_message(self,*args):pass  # No registrar token ni nombres de documentos.
        def do_GET(self):
            route,q=self.route()
            try:
                if route=="":self.answer(200,HTML.encode(),"text/html; charset=utf-8")
                elif route=="api/examples":
                    self.js(200,[{k:v[k] for k in ("id","label","profile")} for v in engine.examples.values()])
                elif route and route.startswith("api/example/"):
                    self.answer(200,jpg(engine.example(route.split("/")[-1])),"image/jpeg")
                else:self.js(404,{"error":"Ruta no disponible."})
            except ValueError as exc:self.js(400,{"error":str(exc)})
            except Exception as exc:
                print("Error de ejemplo:",type(exc).__name__,str(exc),file=sys.stderr)
                self.js(500,{"error":"No se pudo cargar el ejemplo. Revisa la terminal."})
        def do_POST(self):
            route,q=self.route()
            if route!="api/infer":self.js(404,{"error":"Ruta no disponible."});return
            try:
                profile=q.get("profile",[""])[0]
                if profile not in PROFILES:raise ValueError("Perfil desconocido.")
                if self.headers.get("Transfer-Encoding"):raise ValueError("Transferencia no compatible.")
                length=int(self.headers.get("Content-Length","0"))
                if not 0<=length<=MAX_BYTES:raise ValueError("Imagen demasiado grande (máximo 12 MB).")
                if "sample" in q:
                    if length!=0:raise ValueError("Solicitud de ejemplo inválida.")
                    im=engine.example(q["sample"][0])
                else:
                    if q.get("confirmed")!=["yes"] or not length:raise ValueError("Confirma el uso exclusivo de demostración y selecciona una imagen.")
                    if self.headers.get_content_type()!="application/octet-stream":raise ValueError("Formato de carga inválido.")
                    data=self.rfile.read(length)
                    if len(data)!=length:raise ValueError("Carga incompleta.")
                    im=engine.upload(data)
                self.js(200,engine.recognize(im,profile))
            except ValueError as exc:self.js(400,{"error":str(exc)})
            except Exception as exc:
                print("Error de inferencia:",type(exc).__name__,str(exc),file=sys.stderr)
                self.js(500,{"error":"No fue posible procesar la imagen. Revisa la terminal."})
    return Handler

def self_test():
    # Pruebas funcionales sin utilizar datos ni pesos verdaderos.
    from unittest.mock import patch
    from urllib.request import urlopen,Request
    from urllib.error import HTTPError
    im=Image.new("RGB",(160,160),"white")
    blob=jpg(im)
    assert load_image(blob).size==im.size
    try:load_image(b"not an image")
    except ValueError:pass
    else:raise AssertionError("Entrada inválida aceptada")
    cell=dict(box=[.1,.1,.2,.2],mask=1,confidence=.9,view=0,alternative_masks=[])
    with patch.object(f,"infer",return_value=[cell]),patch.object(r,"infer",return_value=([cell],30,1)):
        for profile in PROFILES:
            result=recognize({"piloto_v41":object(),"desarrollo_v43":object()},threading.Lock(),im,profile)
            assert result["text"]=="a" and result["braille"]=="⠁" and result["cells"]==1
    class Fake:
        examples={"1":{"id":"1","label":"Example","profile":"crop"}}
        def example(self,sample):
            if sample!="1":raise ValueError("Ejemplo inválido")
            return im
        def upload(self,data):return load_image(data)
        def recognize(self,*args):return {"text":"a"}
    with http.server.HTTPServer(("127.0.0.1",0),handler(Fake(),"test-token")) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f"http://127.0.0.1:{server.server_port}/test-token/"
        try:
            assert "BrailleScan-R" in urlopen(base).read().decode()
            assert json.load(urlopen(base+"api/examples"))[0]["id"]=="1"
            assert urlopen(base+"api/example/1").read()[:2]==b"\xff\xd8"
            req=Request(base+"api/infer?profile=crop&sample=1",data=b"",method="POST")
            assert json.load(urlopen(req))["text"]=="a"
            req=Request(base+"api/infer?profile=crop&confirmed=yes",data=blob,headers={"Content-Type":"application/octet-stream"})
            assert json.load(urlopen(req))["text"]=="a"
            try:urlopen(base.replace("test-token","wrong"))
            except HTTPError as e:assert e.code==404
            else:raise AssertionError("Ruta sin token aceptada")
        finally:server.shutdown();thread.join()
    print("PASS: imagen, perfiles simulados, reconstrucción, rutas HTTP y rechazo de token incorrecto. GPU no ejecutada.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-root",type=Path,default=Path.home()/"BrailleScan_R_local")
    p.add_argument("--root",type=Path,default=Path(r"H:\Mi unidad\BrailleScan-R"))
    p.add_argument("--lan-ip",default="",help="Opcional: IPv4 privada de tu laptop para demostración en Wi-Fi de confianza (sin HTTPS).")
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--no-browser",action="store_true")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:self_test();return
    host="127.0.0.1"
    if args.lan_ip:
        ip=ipaddress.ip_address(args.lan_ip)
        allowed=any(ip in ipaddress.ip_network(n) for n in ("10.0.0.0/8","172.16.0.0/12","192.168.0.0/16"))
        r.require(ip.version==4 and allowed,"Usa una IPv4 privada de tu laptop, no 0.0.0.0 ni una IP pública.")
        host=str(ip)
    r.require(1024<=args.port<=65535,"Puerto no válido.")
    print("Verificando corridas y cargando modelos...",flush=True)
    engine=Engine(args.work_root.resolve(),args.root.resolve())
    token=secrets.token_urlsafe(24)
    with http.server.HTTPServer((host,args.port),handler(engine,token)) as server:
        link=f"http://{host}:{args.port}/{token}/"
        if args.lan_ip:
            print("MODO LAN: HTTP sin cifrar. Usa sólo tu Wi-Fi privada; no reenvíes el puerto ni compartas el enlace.",flush=True)
        print("\nBrailleScan-R disponible en:",link,"\nDetener: Ctrl+C",flush=True)
        if not args.no_browser:webbrowser.open(link)
        try:server.serve_forever()
        except KeyboardInterrupt:print("\nServidor detenido.")

if __name__=="__main__":
    try:main()
    except Exception as err:
        print("DETENIDO:",err,file=sys.stderr);sys.exit(1)
