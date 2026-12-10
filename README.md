# BrailleScan-R

Reconocimiento óptico de braille mediante YOLOv8 y reconstrucción de documentos.

- `datasets`: particiones train/val del detector.
- `models`: modelo de referencia semilla 42.
- `experiments`: repetibilidad y ablaciones.
Semillas 42 y 7 completas; semilla 123 parcial, excluida de la media y desviación estándar.
- `results`: resultados de desarrollo y calibración exploratoria.
- `mobile`: aplicación Android.

Validación sintética de desarrollo; no constituye un test físico independiente.

Dataset BrailleLens: https://huggingface.co/datasets/BrailleLens/Annotated_braille_page_dataset (CC BY 4.0).
