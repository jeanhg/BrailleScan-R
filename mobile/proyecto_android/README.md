# BrailleScan-R Offline v4.3
Aplicación Android nativa **sin servidor y sin permiso de Internet**. Cámara,
galería, ejemplos, detecciones YOLOv8n, reconstrucción espacial, braille Unicode,
decodificación española experimental, voz local y exportación de texto.

## Qué contiene y qué debes generar
Este ZIP es el proyecto fuente completo, no un APK. Los dos pesos reales están
en tu laptop, no se sustituyen por modelos genéricos. El exportador los verifica
por SHA-256 y genera dos ONNX FP32 y seis ejemplos conocidos en
`app/src/main/assets/offline`. El APK incluirá los modelos, el motor ONNX Runtime
y esos ejemplos. El teléfono ejecuta todo el reconocimiento por CPU; no requiere
GPU de la laptop, servidor Python, cuenta, API remotamente alojada ni Wi-Fi.
Se conserva el mapa de 63 máscaras, tamaño 768, confianza >0.25, NMS por clase
IoU 0.50, mosaicos 512 con paso 333, fusión global 0.45 y los tres perfiles.

## Paso 1. Preparar en tu laptop
Descomprime dentro de `$HOME\BrailleScan_R_local`. Debe quedar
`BrailleScan-R-Offline` con `exportar_modelos_offline.py` y `app`.
No reemplaces el proyecto Android anterior ni borres ninguna corrida.
Instala Android Studio (https://developer.android.com/studio), SDK Platform 35
y Build Tools; Gradle 8.9, AGP 8.7.3, Kotlin 2.0.21, JDK integrado 17/21.
Android 9 o superior. Usa el celular físico, no emulador; reserva espacio libre
para las descargas de Android Studio y la sincronización.

En PowerShell desde la carpeta offline:
```powershell
cd "$HOME\BrailleScan_R_local\BrailleScan-R-Offline"
..\.venv\Scripts\python.exe -m pip install --no-cache-dir onnx==1.19.1 onnxruntime==1.23.2
..\.venv\Scripts\python.exe .\exportar_modelos_offline.py
```
Mantén tu unidad H: de Drive accesible. Si cambió la ruta, usa
`--root "ruta real al repositorio"`. La .venv debe tener PyTorch CUDA,
Ultralytics 8.4.219, OpenCV, Pillow, pandas, etc. ya instalados.
No se modifica ni entrena ningún .pt; se exportan copias temporales.
La comparación original PyTorch vs ONNX CPU usa exclusivamente el ejemplo
español val_009_00.jpg y los cinco recortes del diagnóstico previo. El script
verifica tensor [1,3,768,768] -> [1,67,12096], FP32, mapa de clases,
modelos sellados y coincidencia F1 >= 0.98 (IoU >= 0.5 y máscara igual)
con la inferencia Python original, más una tolerancia de edición de máscaras
del 2%. No calibra ni evalúa generalización. Si no coincide, no genera assets
listos: conserva el mensaje de error. Si ya se generaron, verifica y reutiliza
sin repetir. El tiempo depende de la CPU/GPU y de Drive; no hay entrenamiento.
Al terminar pasa a `OFFLINE_EXPORT_READY`.

```powershell
Get-Content .\app\src\main\assets\offline\models.json -Encoding UTF8
```
Ese archivo contiene hashes, seis comparaciones de escritorio y versiones.
No lo edites. Los ejemplos y huellas pertenecen a desarrollo; no se incluyen
imágenes de particiones reservadas. No redistribuyas APK con datos o pesos
sin verificar licencias y permisos. La aplicación y este paquete son privados
de desarrollo; no autorizan publicación científica.

## Paso 2. Preparar Gradle
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\preparar_gradle.ps1
```
Descarga exclusivamente el wrapper oficial Gradle 8.9, verifica SHA-256;
no cambia la política permanente. Abre Android Studio > Open > carpeta
BrailleScan-R-Offline. Selecciona Embedded JDK si lo solicita, SDK 35,
espera la sincronización. La primera compilación sí necesita Internet
para descargar dependencias, pero el APK instalado no lo necesita.
No pulses Run antes de que el exportador termine.

## Paso 3. Instalar
Activa Opciones de desarrollador y Depuración USB, conecta el teléfono,
acepta la autorización en el propio dispositivo, selecciónalo y pulsa Run.
Paquete `pe.edu.unmsm.braillescan.offline` separado de la app de servidor.
También puedes generar APK de prueba mediante Build APK(s) o tarea Gradle
:app:assembleDebug. Ruta: `app/build/outputs/apk/debug/app-debug.apk`.
No es un APK firmado para distribución comercial.

## Paso 4. Prueba de autonomía
1. Cierra el servidor Python (Ctrl+C), desconecta el USB y activa modo avión.
2. Abre BrailleScan-R Offline. Elige Ejemplos del repositorio, val_009_00.jpg,
   perfil sintético; pulsa Reconocer. Aparece progreso mosaico a mosaico.
3. Revisa cantidades, texto, Unicode, detecciones, latencia y comparación
   con el ONNX de escritorio. La versión web reconoció 136 celdas y 7 líneas
   en ese ejemplo, pero móvil puede diferir por decodificación JPEG,
   implementación de resize y diferencias numéricas.
4. Elige uno de los cinco recortes físicos conocidos, perfil recorte;
   comprueba que funciona con el modo avión. No es evidencia independiente.
5. Prueba Escuchar texto. Si no hay una voz local española instalada,
   instálala una vez desde ajustes de síntesis de voz de Android.
   Luego vuelve al modo avión. Si no se dispone de voz local, el texto
   sigue disponible; la app no selecciona voz remota.
6. Prueba cámara o galería con material no reservado de demostración
   (no necesitas recolectar nuevas hojas para probar el flujo).
   Usa JPG/PNG/WebP, hasta 12 MB/16 MP, proporción hasta 5:1, lado >=32 px.
   En teléfonos de poca RAM, selecciona una imagen de menor resolución.
   Confirma que no pertenece a evaluación final/test/calibración/riesgo.
   No se admiten datos sensibles ni se guardan imágenes automáticamente.
   No se prueba automáticamente si una foto modificada procede de un
   conjunto reservado: las huellas solo bloquean coincidencias de archivo
   y, cuando coincide la decodificación, de píxeles.
7. Guarda texto .txt voluntariamente. Si el selector ofrece almacenamiento
   en nube, elige almacenamiento local para mantener la autonomía.
8. Envíame captura de modo avión, texto, número de celdas y tiempo en el
   teléfono para confirmar la integración.

## Arquitectura
- Cámara/galería Android -> decodificación RGB sRGB y orientación EXIF.
- Reescalado de página a ancho 1536, mosaicos 512, Lanczos-3 en Java;
  reescalado bilineal a 768 y tensor NCHW RGB /255.
- ONNX Runtime Android 1.23.2 (CPU, FP32, hasta 4 hilos, carga un modelo).
- NMS por clase, proyección e integración global, agrupación por líneas,
  estimación de espacios, decodificación del generador (no traductor oficial).
- Texto editable + voz española offline + guardado de TXT.
- Se mantienen tres perfiles manuales: página sintética (desarrollo v4.3),
  recorte físico (piloto v4.1), página física (piloto v4.1, experimental).
- No se cuantiza ni reduce resolución del detector. No se garantiza igualdad
  exacta del preprocesamiento Android vs PIL/OpenCV, ni tiempos de GPU.
- No se incluye permiso INTERNET ni cliente REST. Las fotos se mantienen
  en memoria, salvo archivo temporal de cámara eliminado al usar/cancelar;
  se limpian restos de caché en la siguiente apertura. No hay copia de seguridad.

## Pruebas y límites
Se comprobó Java con 30 conjuntos artificiales frente a Python (orden de
líneas, Unicode, texto, número de advertencias); NMS, proyección, fusión,
mosaicos. En una prueba aleatoria, Lanczos difirió <=1 nivel RGB de Pillow.
El exportador pasó comprobación de sintaxis, no se ejecutó con pesos reales
en el entorno de desarrollo de este ZIP (están en tu laptop).
Se requiere ejecutar exportación, compilar APK y comprobar en el Android.
Pruebas unitarias incluidas: :app:testDebugUnitTest.
No promete velocidad, robustez, equivalencia numérica absoluta, precisión
física clínica ni resultados finales. No se han abierto roles reservados.

## Referencias técnicas
- ONNX Runtime Android: https://onnxruntime.ai/docs/install/
- ONNX Runtime Java: https://onnxruntime.ai/docs/get-started/with-java
- Ultralytics export: https://docs.ultralytics.com/modes/export/
- Android Gradle Plugin 8.7: https://developer.android.com/build/releases/agp-8-7-0-release-notes
