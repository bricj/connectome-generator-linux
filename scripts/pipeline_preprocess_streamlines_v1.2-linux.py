# ============================================================
#  BATCH PIPELINE - Etapas 2a -> 2b -> 2c -> 3
#  DWI Preprocessing + Tractografia - con indicadores de avance
#  Pontificia Universidad Javeriana - Tesis FTD 2026
# ============================================================

import subprocess
import json
import os
import time
import logging
import threading
from pathlib import Path
from datetime import datetime, timedelta

# -------------------------------------------------------------
#  CELDA 1 - CONFIGURACION (modificar segun necesidad)
# -------------------------------------------------------------

MAX_SUJETOS       = 1          # None = todos los disponibles
SCORE_MINIMO_DWI  = 0          # 0 = sin filtro
ESTADO_FILTRO     = "COMPLETO" # "COMPLETO", ["COMPLETO","PARCIAL"], None

NSTREAMLINES      = '2M'       # Formato MRtrix: '1M', '500K', '2M', etc.
NTHREADS          = 0          # 0 = todos los nucleos disponibles (optimo para batch secuencial)
                               # Usar N > 0 solo si se procesan sujetos en paralelo externamente
HEARTBEAT_SECS    = 60         # intervalo de heartbeat en etapas largas

# -- Metodo de siembra para tckgen -----------------------------
# 'dynamic'  -> seed_dynamic (RECOMENDADO): siembra adaptativa guiada por el FOD de WM.
#              Produce cobertura mas uniforme de la WM y mejor calidad de conectoma,
#              especialmente importante cuando se aplica SIFT2 a posteriori.
#              Costo extra: ~10-15% mas de tiempo vs seed_image.
# 'image'    -> seed_image (FALLBACK): siembra desde posiciones aleatorias en la mascara
#              cerebral. Mas simple, menor calidad en zonas de baja coherencia direccional.
#              Util si hay problemas de memoria o para pruebas rapidas.
SEED_METHOD       = 'dynamic'  # 'dynamic' | 'image'

CONTAINER_NAME    = 'connectome-generator'
IMG_MRTRIX3       = 'mrtrix3/mrtrix3:latest'
IMG_FSL           = 'fsl-cpu:6.0.7.8'
IMG_ANTS          = 'antsx/ants:latest'

# Rutas usadas por Python (Windows) - relativas al directorio de trabajo
# Ejecutar siempre desde: cd /c/Users/Sebastian/Documents/PUJ/connectome-generator
MANIFEST_PATH     = 'data/work_dir/manifest.json'
LOGS_DIR          = Path('data/work_dir/logs')
RESULTS_BASE_HOST = 'results'       # ruta Windows para checkpoints (Path.exists/stat)

# Rutas usadas por los contenedores Docker - rutas internas del contenedor
RESULTS_BASE      = '/results'      # ruta del contenedor para comandos bash

# Etapas del pipeline y sus pesos de tiempo relativo
ETAPAS = [
    ('Etapa-2a', 'denoise + degibbs + mask',       1),
    ('Etapa-2b', 'eddy CPU',                        2),
    ('Etapa-2c', 'bias correction + tensor + DTI', 1),
    ('Etapa-3',  'FODs + tractografia + SIFT2',    6),
]
N_ETAPAS     = len(ETAPAS)
PESO_TOTAL   = sum(p for _, _, p in ETAPAS)


# -------------------------------------------------------------
#  CELDA 2 - UTILIDADES DE PROGRESO Y LOGGING
# -------------------------------------------------------------

class BatchProgress:
    """Seguimiento global del progreso del batch."""
    def __init__(self, total: int):
        self.total       = total
        self.completados = 0
        self.saltados    = 0
        self.errores     = 0
        self.t_inicio    = time.time()
        self.tiempos     = []   # tiempos de sujetos completados

    def registrar_completado(self, segundos: float):
        self.completados += 1
        self.tiempos.append(segundos)

    def registrar_saltado(self):
        self.saltados += 1

    def registrar_error(self):
        self.errores += 1

    def eta_global(self) -> str:
        procesados = self.completados + self.errores
        pendientes = self.total - procesados - self.saltados
        if procesados == 0 or pendientes <= 0:
            return "calculando..."
        promedio = sum(self.tiempos) / len(self.tiempos) if self.tiempos else 0
        eta_s = promedio * pendientes
        return str(timedelta(seconds=int(eta_s)))

    def barra_global(self, ancho=30) -> str:
        procesados = self.completados + self.errores + self.saltados
        pct = procesados / self.total if self.total > 0 else 0
        lleno = int(ancho * pct)
        barra = '#' * lleno + '.' * (ancho - lleno)
        return f"[{barra}] {procesados}/{self.total} ({pct*100:.0f}%)"

    def resumen_linea(self) -> str:
        elapsed = time.time() - self.t_inicio
        return (f"GLOBAL  {self.barra_global()}  "
                f"[OK]{self.completados} [SKIP]{self.saltados} [ERR]{self.errores}  "
                f"elapsed={str(timedelta(seconds=int(elapsed)))}  "
                f"ETA={self.eta_global()}")


class SujetoProgress:
    """Seguimiento de progreso por sujeto."""
    def __init__(self, carpeta: str, logger: logging.Logger,
                 batch: BatchProgress, idx: int):
        self.carpeta    = carpeta
        self.logger     = logger
        self.batch      = batch
        self.idx        = idx
        self.etapa_idx  = 0
        self.peso_acum  = 0
        self.t_inicio   = time.time()
        self.t_etapa    = time.time()

    def iniciar_etapa(self, idx_etapa: int):
        self.etapa_idx = idx_etapa
        self.t_etapa   = time.time()
        nombre, desc, _ = ETAPAS[idx_etapa]
        pct = self.peso_acum / PESO_TOTAL * 100
        barra = self._barra(pct)
        msg = (f"> INICIO {nombre} - {desc}  "
               f"{barra}  {pct:.0f}%  "
               f"(etapa {idx_etapa+1}/{N_ETAPAS})")
        self.logger.info(msg)
        print(f"    {msg}")
        # Log global
        self.logger.info(self.batch.resumen_linea())

    def completar_etapa(self, idx_etapa: int, ok: bool):
        nombre, _, peso = ETAPAS[idx_etapa]
        elapsed = time.time() - self.t_etapa
        if ok:
            self.peso_acum += peso
        pct = self.peso_acum / PESO_TOTAL * 100
        barra = self._barra(pct)
        estado = "[OK] OK" if ok else "[ERR] FALLO"
        msg = (f"{estado} {nombre}  {barra}  {pct:.0f}%  "
               f"duracion={elapsed:.0f}s")
        self.logger.info(msg)
        print(f"    {msg}")

    def heartbeat(self, etapa_nombre: str):
        elapsed_etapa  = time.time() - self.t_etapa
        elapsed_sujeto = time.time() - self.t_inicio
        pct = self.peso_acum / PESO_TOTAL * 100
        msg = (f"[HB]  {etapa_nombre}  "
               f"en_etapa={elapsed_etapa:.0f}s  "
               f"total_sujeto={elapsed_sujeto:.0f}s  "
               f"progreso_sujeto={pct:.0f}%  "
               f"{self.batch.resumen_linea()}")
        self.logger.info(msg)
        print(f"    {msg}")

    def _barra(self, pct: float, ancho=20) -> str:
        lleno = int(ancho * pct / 100)
        return '[' + '#' * lleno + '.' * (ancho - lleno) + ']'


def win_to_container(win_path: str) -> str:
    normalized = win_path.replace('\\', '/')
    marker = 'connectome-generator/data/'
    if marker in normalized:
        return '/data/' + normalized.split(marker)[1]
    return normalized



def setup_logger(carpeta: str) -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / f"{carpeta}_pipeline.log"
    logger = logging.getLogger(carpeta)
    logger.setLevel(logging.DEBUG)
    if not logger.handlers:
        fh = logging.FileHandler(log_path)
        fh.setFormatter(logging.Formatter(
            '%(asctime)s  %(levelname)-8s  %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'))
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter('[%(name)s] %(message)s'))
        logger.addHandler(fh)
        logger.addHandler(sh)
    return logger


# -- Checkpoints por etapa -------------------------------------
# Cada etapa define su archivo centinela (output final mas costoso)
# y un tamano minimo en bytes para descartar archivos truncados/corruptos.
# Si el centinela existe y supera el tamano minimo -> etapa ya completada.
#
# Tamanos minimos orientativos (conservadores):
#   dwi_degibbs.mif        : ~200 MB  (DWI degibbs completo)
#   dwi_eddy.nii.gz        : ~150 MB  (salida eddy_cuda)
#   dwi_preprocessed.mif   : ~200 MB  (DWI con bias corregido)
#   sift2_weights_1M.txt   : ~8 MB    (1M streamlines x float32 texto)
#
# Ajustar MIN_BYTES_* si tus adquisiciones son mas pequenas/grandes.

MIN_BYTES_2A = 50  * 1024 * 1024   #  50 MB - dwi_degibbs.mif
MIN_BYTES_2B = 50  * 1024 * 1024   #  50 MB - dwi_eddy.nii.gz
MIN_BYTES_2C = 50  * 1024 * 1024   #  50 MB - dwi_preprocessed.mif
MIN_BYTES_3  =  1  * 1024 * 1024   #   1 MB - sift2_weights (texto ~8 MB en 1M)


def _centinela_ok(path: str, min_bytes: int) -> bool:
    """True si el archivo existe y supera el tamano minimo esperado."""
    p = Path(path)
    return p.exists() and p.stat().st_size >= min_bytes


def checkpoint_etapa(idx_etapa: int, carpeta: str) -> bool:
    """
    Retorna True si la etapa ya fue completada exitosamente en una
    ejecucion anterior, verificando existencia y tamano del centinela.
    Protege contra archivos truncados por caidas del contenedor.
    Usa carpeta_original del manifest como nombre de directorio en /results.
    """
    preproc = f"{RESULTS_BASE_HOST}/{carpeta}/preproc"
    tract   = f"{RESULTS_BASE_HOST}/{carpeta}/tractography"

    centinelas = {
        0: (f"{preproc}/dwi_degibbs.mif",                MIN_BYTES_2A),
        1: (f"{preproc}/dwi_eddy.nii.gz",                MIN_BYTES_2B),
        2: (f"{preproc}/dwi_preprocessed.mif",           MIN_BYTES_2C),
        3: (f"{tract}/sift2_weights_{NSTREAMLINES}.txt", MIN_BYTES_3),
    }
    path, min_b = centinelas[idx_etapa]
    return _centinela_ok(path, min_b)


def ya_procesado(carpeta: str) -> bool:
    """True si TODAS las etapas estan completadas (sujeto integro)."""
    return all(checkpoint_etapa(i, carpeta) for i in range(N_ETAPAS))

def raw_disponible(sujeto: dict) -> bool:
    """
    Verifica que los archivos raw DWI existen en el host antes de procesar.
    Convierte las rutas Windows del manifest a rutas del contenedor/host Linux
    usando win_to_container, y luego resuelve la ruta relativa al directorio
    de trabajo (data/ -> ./data/) para que Path.exists() funcione en Linux.
    Retorna False si algun archivo no existe, evitando procesar sujetos
    cuya data raw fue retirada o aun no esta disponible.
    """
    dwi = sujeto.get('dwi', {})
    nifti = dwi.get('nifti', dwi.get('nifti_src', ''))
    bval  = dwi.get('bval',  dwi.get('bval_src',  ''))
    bvec  = dwi.get('bvec',  dwi.get('bvec_src',  ''))
    for ruta in [nifti, bval, bvec]:
        if not ruta:
            return False
        # Convertir ruta Windows a ruta del contenedor (/data/raw/...)
        # y luego mapear /data/ -> data/ para verificar en el host Linux
        ruta_contenedor = win_to_container(ruta)
        ruta_host = ruta_contenedor.lstrip('/')   # /data/raw/... -> data/raw/...
        p = Path(ruta_host)
        if not p.exists():
            return False
    return True


def filtrar_sujetos(manifest: list) -> list:
    """
    Filtra sujetos del manifest aplicando:
    1. ESTADO_FILTRO  - estado del sujeto en el manifest
    2. SCORE_MINIMO   - calidad minima DWI
    3. raw_disponible - archivos raw existen en disco (evita sujetos sin datos)
    4. MAX_SUJETOS    - limite de sujetos A PROCESAR (excluye ya procesados)
                        None = sin limite
    """
    sin_raw    = []
    candidatos = []

    for s in manifest:
        if ESTADO_FILTRO is not None:
            estados = [ESTADO_FILTRO] if isinstance(ESTADO_FILTRO, str) else ESTADO_FILTRO
            if s.get('estado') not in estados:
                continue
        if s.get('dwi', {}).get('score', 0) < SCORE_MINIMO_DWI:
            continue
        # Separar entre los que tienen raw disponible y los que no
        carpeta = s.get('carpeta_original', s.get('sub_id', ''))
        if ya_procesado(carpeta):
            # Ya procesados siempre se incluyen (para reportar [SKIP])
            candidatos.append(s)
        elif raw_disponible(s):
            candidatos.append(s)
        else:
            sin_raw.append(s.get('carpeta_original', s.get('sub_id', '?')))

    if sin_raw:
        print(f"  [INFO] {len(sin_raw)} sujeto(s) sin raw disponible (omitidos): {', '.join(sin_raw)}")

    # MAX_SUJETOS limita los pendientes, no los ya procesados
    if MAX_SUJETOS is not None:
        ya_ok   = [s for s in candidatos
                   if ya_procesado(s.get('carpeta_original', s.get('sub_id', '')))]
        pending = [s for s in candidatos
                   if not ya_procesado(s.get('carpeta_original', s.get('sub_id', '')))]
        candidatos = ya_ok + pending[:MAX_SUJETOS]

    return candidatos


# -------------------------------------------------------------
#  CELDA 3 - EJECUCION CON HEARTBEAT
# -------------------------------------------------------------

def run_stage_heartbeat(imagen: str, comando: str, etapa_nombre: str,
                        sprogress: SujetoProgress,
                        gpu: bool = False) -> bool:
    """
    Ejecuta un comando Docker redirigiendo stdout/stderr directamente
    al archivo de log del sujeto (sin pipe), evitando deadlocks en
    comandos de larga duracion como tckgen/tcksift2 con muchos streamlines.
    El heartbeat corre en un hilo separado mientras el proceso esta activo.
    """
    docker_cmd = ['docker', 'run', '--rm',
                  '--volumes-from', CONTAINER_NAME]
    if gpu:
        docker_cmd += ['--gpus', 'all']
    docker_cmd += [imagen, 'bash', '-c', comando]

    # Abrir el log del sujeto en modo append para recibir output directo
    # Sin PIPE: el contenedor escribe directamente al archivo, sin buffer intermedio
    log_path = LOGS_DIR / f"{sprogress.carpeta}_pipeline.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with open(log_path, 'a', encoding='utf-8', errors='replace') as log_file:
        # Hilo de heartbeat
        stop_event = threading.Event()

        def heartbeat_loop():
            while not stop_event.is_set():
                stop_event.wait(timeout=HEARTBEAT_SECS)
                if not stop_event.is_set():
                    sprogress.heartbeat(etapa_nombre)

        hilo = threading.Thread(target=heartbeat_loop, daemon=True)
        hilo.start()

        # Lanzar sin PIPE - output va directo al archivo de log
        proceso = subprocess.Popen(
            docker_cmd,
            stdout=log_file,
            stderr=log_file
        )
        proceso.wait()

        stop_event.set()
        hilo.join(timeout=2)

    if proceso.returncode != 0:
        # Leer ultimas lineas del log para mostrar en consola
        try:
            with open(log_path, 'r', encoding='utf-8', errors='replace') as f:
                lineas = f.readlines()
            ultimas = lineas[-20:] if len(lineas) > 20 else lineas
            for l in ultimas:
                sprogress.logger.error(f"  ERR> {l.rstrip()}")
        except Exception:
            pass

    return proceso.returncode == 0


# -------------------------------------------------------------
#  CELDA 4 - COMANDOS POR ETAPA
# -------------------------------------------------------------

def cmd_etapa_2a(sub_id, dwi_nii, dwi_bval, dwi_bvec, preproc):
    return f"""
set -euo pipefail
mkdir -p {preproc} {preproc}/dti
echo '[2a-1] mrconvert NIfTI -> .mif'
mrconvert {dwi_nii} {preproc}/dwi_raw.mif \\
    -fslgrad {dwi_bvec} {dwi_bval} -force -nthreads {NTHREADS}
echo '[2a-2] dwidenoise'
dwidenoise {preproc}/dwi_raw.mif {preproc}/dwi_denoised.mif \\
    -noise {preproc}/noise_map.mif -force -nthreads {NTHREADS}
echo '[2a-3] mrdegibbs'
mrdegibbs {preproc}/dwi_denoised.mif {preproc}/dwi_degibbs.mif \\
    -axes 0,1 -force -nthreads {NTHREADS}
echo '[2a-4] Extraccion b0'
dwiextract {preproc}/dwi_degibbs.mif - -bzero -force -nthreads {NTHREADS} | \\
    mrmath - mean {preproc}/b0_mean.mif -axis 3 -force -nthreads {NTHREADS}
mrconvert {preproc}/b0_mean.mif {preproc}/b0_mean.nii.gz -force
echo '[2a-5] Exportar NIfTI + acqparams + index'
mrconvert {preproc}/dwi_degibbs.mif {preproc}/dwi_degibbs.nii.gz \\
    -export_grad_fsl {preproc}/bvecs_degibbs {preproc}/bvals_degibbs -force
NVOLS=$(mrinfo {preproc}/dwi_degibbs.mif -size | awk '{{print $4}}')
echo "0 -1 0 0.05" > {preproc}/acqparams.txt
python3 -c "print(' '.join(['1']*$NVOLS))" > {preproc}/index.txt
echo '[2a-6] Mascara inicial'
dwi2mask {preproc}/dwi_degibbs.mif {preproc}/mask_initial.mif -force -nthreads {NTHREADS}
mrconvert {preproc}/mask_initial.mif {preproc}/mask_initial.nii.gz -force
echo '[OK] Etapa 2a completada'
"""

def cmd_etapa_2b(preproc):
    return f"""
set -euo pipefail
echo '[2b-1] BET sobre b0'
bet {preproc}/b0_mean.nii.gz {preproc}/b0_brain -m -f 0.3
echo '[2b-2] eddy (CPU)'
eddy \\
    --imain={preproc}/dwi_degibbs.nii.gz \\
    --mask={preproc}/b0_brain_mask.nii.gz \\
    --acqp={preproc}/acqparams.txt \\
    --index={preproc}/index.txt \\
    --bvecs={preproc}/bvecs_degibbs \\
    --bvals={preproc}/bvals_degibbs \\
    --out={preproc}/dwi_eddy \\
    --slm=linear --data_is_shelled --repol --cnr_maps
echo '[OK] Etapa 2b completada'
"""

def cmd_etapa_2c(preproc):
    return f"""
set -euo pipefail
echo '[2c-1] mrconvert eddy -> .mif'
mrconvert {preproc}/dwi_eddy.nii.gz {preproc}/dwi_eddy.mif \\
    -fslgrad {preproc}/dwi_eddy.eddy_rotated_bvecs {preproc}/bvals_degibbs \\
    -force -nthreads {NTHREADS}
echo '[2c-2] Bias correction N4'
dwibiascorrect ants {preproc}/dwi_eddy.mif {preproc}/dwi_preprocessed.mif \\
    -bias {preproc}/bias_field.mif -force -nthreads {NTHREADS}
echo '[2c-3] Mascara final'
dwi2mask {preproc}/dwi_preprocessed.mif {preproc}/brain_mask.mif \\
    -force -nthreads {NTHREADS}
mrconvert {preproc}/brain_mask.mif {preproc}/brain_mask.nii.gz -force
echo '[2c-4] Tensor DTI'
dwi2tensor {preproc}/dwi_preprocessed.mif {preproc}/dti/tensor.mif \\
    -mask {preproc}/brain_mask.mif -force -nthreads {NTHREADS}
echo '[2c-5] Metricas DTI'
tensor2metric {preproc}/dti/tensor.mif -fa  {preproc}/dti/FA.mif  -force
tensor2metric {preproc}/dti/tensor.mif -adc {preproc}/dti/MD.mif  -force
tensor2metric {preproc}/dti/tensor.mif -ad  {preproc}/dti/AD.mif  -force
tensor2metric {preproc}/dti/tensor.mif -rd  {preproc}/dti/RD.mif  -force
for m in FA MD AD RD; do
    mrconvert {preproc}/dti/$m.mif {preproc}/dti/$m.nii.gz -force
done
echo '[OK] Etapa 2c completada'
"""

def cmd_etapa_3(preproc, tract):
    # -- Construir argumento de siembra segun SEED_METHOD -----
    if SEED_METHOD == 'dynamic':
        seed_arg = f"-seed_dynamic {tract}/fod_wm_norm.mif"
        seed_label = "seed_dynamic (adaptativo, recomendado para SIFT2)"
    else:
        seed_arg = f"-seed_image {preproc}/brain_mask.mif"
        seed_label = "seed_image (mascara cerebral, fallback)"

    return f"""
set -euo pipefail
mkdir -p {tract}
echo '[3-1] Funcion de respuesta tisular (dhollander)'
dwi2response dhollander {preproc}/dwi_preprocessed.mif \\
    {tract}/response_wm.txt {tract}/response_gm.txt {tract}/response_csf.txt \\
    -voxels {tract}/response_voxels.mif -force -nthreads {NTHREADS}
echo '[3-2] FODs msmt-CSD'
dwi2fod msmt_csd {preproc}/dwi_preprocessed.mif \\
    {tract}/response_wm.txt  {tract}/fod_wm.mif \\
    {tract}/response_gm.txt  {tract}/fod_gm.mif \\
    {tract}/response_csf.txt {tract}/fod_csf.mif \\
    -mask {preproc}/brain_mask.mif -force -nthreads {NTHREADS}
echo '[3-3] mtnormalise WM + CSF'
mtnormalise {tract}/fod_wm.mif {tract}/fod_wm_norm.mif \\
            {tract}/fod_csf.mif {tract}/fod_csf_norm.mif \\
    -mask {preproc}/brain_mask.mif -force -nthreads {NTHREADS}
echo '[3-4] Tractografia iFOD2 - {NSTREAMLINES} streamlines - {seed_label}'
tckgen \\
    {tract}/fod_wm_norm.mif \\
    {tract}/tracks_{NSTREAMLINES}.tck \\
    -algorithm iFOD2 \\
    -select {NSTREAMLINES} \\
    {seed_arg} \\
    -mask {preproc}/brain_mask.mif \\
    -maxlength 250 -minlength 10 \\
    -angle 45 -cutoff 0.05 \\
    -force -nthreads {NTHREADS}
echo '[3-5] SIFT2'
tcksift2 \\
    {tract}/tracks_{NSTREAMLINES}.tck \\
    {tract}/fod_wm_norm.mif \\
    {tract}/sift2_weights_{NSTREAMLINES}.txt \\
    -out_mu {tract}/sift2_mu_{NSTREAMLINES}.txt \\
    -force -nthreads {NTHREADS}
echo '[OK] Etapa 3 completada'
"""


# -------------------------------------------------------------
#  CELDA 5 - EJECUCION BATCH
# -------------------------------------------------------------

def ejecutar_batch():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # -- Cargar manifest ---------------------------------------
    manifest_path = Path(MANIFEST_PATH)
    if not manifest_path.exists():
        print(f"ERROR: manifest no encontrado en {MANIFEST_PATH}")
        return

    with open(manifest_path) as f:
        manifest = json.load(f)
    if isinstance(manifest, dict):
        manifest = manifest.get('sujetos', list(manifest.values()))

    sujetos = filtrar_sujetos(manifest)

    # Contar saltados anticipados para el total real
    pendientes = [s for s in sujetos
                  if not ya_procesado(s.get('carpeta_original', s.get('sub_id', '')))]
    n_anticipados_saltados = len(sujetos) - len(pendientes)

    batch = BatchProgress(total=len(sujetos))
    batch.saltados = n_anticipados_saltados

    # Logger global del batch
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_global = LOGS_DIR / f"batch_{timestamp}.log"
    logging.getLogger('BATCH').handlers.clear()
    blog = logging.getLogger('BATCH')
    blog.setLevel(logging.INFO)
    fh = logging.FileHandler(log_global)
    fh.setFormatter(logging.Formatter('%(asctime)s  %(message)s',
                                       datefmt='%Y-%m-%d %H:%M:%S'))
    blog.addHandler(fh)
    blog.addHandler(logging.StreamHandler())

    sep = '=' * 62
    blog.info(sep)
    blog.info(f"  BATCH INICIO - {timestamp}")
    blog.info(f"  Sujetos en manifest     : {len(manifest)}")
    blog.info(f"  Tras filtros            : {len(sujetos)}")
    blog.info(f"  Ya procesados (saltar)  : {n_anticipados_saltados}")
    blog.info(f"  A procesar              : {len(pendientes)}")
    blog.info(f"  Score minimo DWI        : {SCORE_MINIMO_DWI}")
    blog.info(f"  Streamlines             : {NSTREAMLINES}")
    blog.info(f"  Metodo siembra tckgen   : {SEED_METHOD}")
    blog.info(f"  nthreads MRtrix3        : {'auto (todos los nucleos)' if NTHREADS == 0 else NTHREADS}")
    blog.info(f"  Heartbeat cada          : {HEARTBEAT_SECS}s")
    blog.info(f"  Checkpoints por etapa   : activados")
    blog.info(f"  Tamanos minimos (bytes) : 2a={MIN_BYTES_2A//1024//1024}MB  "
              f"2b={MIN_BYTES_2B//1024//1024}MB  "
              f"2c={MIN_BYTES_2C//1024//1024}MB  "
              f"3={MIN_BYTES_3//1024//1024}MB")
    blog.info(f"  Log global              : {log_global}")
    blog.info(sep)

    errores_lista = []

    for i, sujeto in enumerate(sujetos, 1):
        carpeta = sujeto.get('carpeta_original', sujeto.get('sub_id', f'SUJ_{i}'))
        sub_id  = sujeto.get('sub_id', carpeta)
        logger  = setup_logger(carpeta)
        sp      = SujetoProgress(carpeta, logger, batch, i)

        # Cabecera por sujeto
        blog.info(f"\n-- [{i}/{len(sujetos)}] {carpeta} --  {batch.resumen_linea()}")
        logger.info(sep)
        logger.info(f"SUJETO: {carpeta}  sub_id={sub_id}  [{i}/{len(sujetos)}]")
        logger.info(f"Score DWI={sujeto.get('dwi',{}).get('score','?')}  "
                    f"Score T1={sujeto.get('t1',{}).get('score','?')}")
        logger.info(batch.resumen_linea())

        # -- Saltar si ya procesado ----------------------------
        if ya_procesado(carpeta):
            msg = f"SALTADO - sift2_weights ya existe para {carpeta}"
            logger.info(msg)
            blog.info(f"  [SKIP]  {msg}")
            batch.registrar_saltado()
            continue

        # -- Resolver paths ------------------------------------
        try:
            dwi      = sujeto['dwi']
            dwi_nii  = win_to_container(dwi.get('nifti', dwi.get('nifti_src')))
            dwi_bval = win_to_container(dwi.get('bval',  dwi.get('bval_src')))
            dwi_bvec = win_to_container(dwi.get('bvec',  dwi.get('bvec_src')))
            if not all([dwi_nii, dwi_bval, dwi_bvec]):
                raise KeyError("nifti/bval/bvec (o _src) no encontrado en manifest")
        except KeyError as e:
            msg = f"FALLO - campo faltante en manifest: {e}"
            logger.error(msg)
            blog.info(f"  [ERR]  {carpeta} - {msg}")
            batch.registrar_error()
            errores_lista.append((carpeta, str(e)))
            continue

        preproc = f"{RESULTS_BASE}/{carpeta}/preproc"
        tract   = f"{RESULTS_BASE}/{carpeta}/tractography"

        logger.info(f"DWI  : {dwi_nii}")
        logger.info(f"BVAL : {dwi_bval}")
        logger.info(f"BVEC : {dwi_bvec}")

        t_sujeto = time.time()
        fallo    = False
        etapa_fallo = None

        # -- Pipeline de etapas --------------------------------
        # Los comandos se construyen aqui (no dentro del loop) para
        # evitar reconstruirlos en cada iteracion.
        etapas_config = [
            (0, IMG_MRTRIX3, cmd_etapa_2a(sub_id, dwi_nii, dwi_bval, dwi_bvec, preproc), False),
            (1, IMG_FSL,     cmd_etapa_2b(preproc),                                       True),
            (2, IMG_MRTRIX3, cmd_etapa_2c(preproc),                                       False),
            (3, IMG_MRTRIX3, cmd_etapa_3(preproc, tract),                                 False),
        ]

        for idx_etapa, imagen, comando, gpu in etapas_config:
            nombre = ETAPAS[idx_etapa][0]

            # -- Checkpoint por etapa: saltar si ya completada --
            if checkpoint_etapa(idx_etapa, carpeta):
                _, desc, peso = ETAPAS[idx_etapa]
                sp.peso_acum += peso   # mantener barra de progreso coherente
                msg = f"[SKIP]  {nombre} - checkpoint OK, saltando ({desc})"
                logger.info(msg)
                print(f"    {msg}")
                continue

            sp.iniciar_etapa(idx_etapa)

            ok = run_stage_heartbeat(imagen, comando, nombre, sp, gpu=gpu)
            sp.completar_etapa(idx_etapa, ok)

            if not ok:
                fallo = True
                etapa_fallo = nombre
                break

        # -- Resultado sujeto ----------------------------------
        elapsed = time.time() - t_sujeto
        elapsed_str = str(timedelta(seconds=int(elapsed)))

        if fallo:
            msg = f"SUJETO FALLIDO en {etapa_fallo} - tiempo: {elapsed_str}"
            logger.error(msg)
            blog.info(f"  [ERR]  {carpeta} - {msg}")
            batch.registrar_error()
            errores_lista.append((carpeta, etapa_fallo))
        else:
            msg = f"SUJETO COMPLETADO - tiempo total: {elapsed_str}"
            logger.info(msg)
            blog.info(f"  [OK]  {carpeta} - {msg}")
            batch.registrar_completado(elapsed)

        # Estado global tras cada sujeto
        blog.info(f"  {batch.resumen_linea()}")
        logger.info(batch.resumen_linea())

    # -- Resumen final -----------------------------------------
    t_total = time.time() - batch.t_inicio
    blog.info(f"\n{sep}")
    blog.info(f"  BATCH FINALIZADO - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    blog.info(f"  Procesados OK  : {batch.completados}")
    blog.info(f"  Saltados       : {batch.saltados}")
    blog.info(f"  Con error      : {batch.errores}")
    blog.info(f"  Tiempo total   : {str(timedelta(seconds=int(t_total)))}")
    if batch.tiempos:
        blog.info(f"  Tiempo prom/suj: {str(timedelta(seconds=int(sum(batch.tiempos)/len(batch.tiempos))))}")
    if errores_lista:
        blog.info(f"  Sujetos con error:")
        for carpeta, motivo in errores_lista:
            blog.info(f"    * {carpeta} - fallo en {motivo}")
    blog.info(sep)

    # Resumen en consola
    print(f"\n{sep}")
    print(f"  BATCH FINALIZADO")
    print(f"  [OK] Completados : {batch.completados}")
    print(f"  [SKIP] Saltados    : {batch.saltados}")
    print(f"  [ERR] Errores     : {batch.errores}")
    print(f"  Tiempo total  : {str(timedelta(seconds=int(t_total)))}")
    print(f"  Log global    : {log_global}")
    print(sep)


# -------------------------------------------------------------
#  EJECUTAR
# -------------------------------------------------------------
ejecutar_batch()
