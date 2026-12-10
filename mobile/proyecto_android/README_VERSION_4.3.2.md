# BrailleScan-R 4.3.2 — lector Android sin conexión

Nueva interfaz native de Android, sin modelos visibles para el usuario. Los
ejemplos seleccionan su perfil automáticamente; para fotografías se usa
documento completo de forma predeterminada y se puede cambiar el tipo de imagen.

La detección, modelos ONNX FP32, proyección de mosaicos, NMS, ordenación espacial
y salvaguardas de datos son los del proyecto original. El nuevo ReaderSpanish
implementa la interpretación básica de puntuación, tildes, mayúsculas, números
y siglas. Se consultó el documento técnico B2 de la Comisión Braille Española
(ONCE, signografía básica, secciones 6, 7 y 8). No es un traductor integral.
Las marcas [?] representan celdas o prefijos no interpretados; no son
correcciones lingüísticas inventadas. La voz anuncia "fragmento no reconocido".
Se conserva el braille Unicode y la vista de detecciones.

El decodificador histórico BrailleCore.decodeSpanish sigue intacto para
reproducibilidad de las pruebas anteriores. El nuevo resultado móvil puede
diferir del anterior; no se trasladan sus métricas al nuevo decodificador.

Para usar este proyecto con los modelos ya exportados, aplica el actualizador
del ZIP sobre tu proyecto existente; no reemplaces app/src/main/assets/offline.
La compilación requiere el entorno Android anterior. No se incluye el APK ni
los pesos reales, que siguen en la laptop. No es una evaluación independiente ni
una aprobación para publicación o uso en documentos importantes.
