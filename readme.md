# Proyecto: Contador de Motos con YOLO

Este es un programa en Python y Tkinter que utiliza el modelo de detección de objetos YOLO para contar motocicletas en un archivo de video.

La aplicación permite:

- Cargar un archivo de video.
- Seleccionar un modelo de YOLO (`.pt`) de la carpeta local.
- Ajustar una zona de conteo (ROI) de forma dinámica.
- Contar los objetos que entran en la zona en tiempo real.

## Cómo Usar

Sigue estos pasos para ejecutar el proyecto y evitar conflictos de dependencias.

### 1. (Recomendado) Crear un Entorno Virtual

Para evitar conflictos con otras librerías de tu sistema (como Tensorflow o Numba), es **altamente recomendado** crear un entorno virtual.

**Si usas Anaconda (recomendado):**

```bash
# Crea un nuevo entorno llamado 'yolo-proyecto' con Python 3.11
conda create -n yolo-proyecto python=3.11

# Activa el entorno
conda activate yolo-proyecto
```

### 2. Instalar las Dependencias

Una vez activado tu entorno, instala todas las librerías fijas usando el archivo `requirements.txt`.

```bash
# Instala las versiones exactas del archivo
pip install -r requirements.txt
```

### 3. Ejecutar el Programa

Asegúrate de tener tus archivos de modelo (ej. `yolo11s.pt`) en esta misma carpeta.

```bash
python app.py
```

## Archivos del Proyecto

- `app.py`: El código principal de la aplicación.
- `requirements.txt`: Lista de dependencias de Python.
- `README.md`: Este archivo.
- `*.pt`: Tus archivos de modelo YOLO (ej. `yolo11s.pt`, `yolo11n.pt`, etc.).
