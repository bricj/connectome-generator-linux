# 1. Build + levantar Jupyter
docker compose build && docker compose up jupyter

--docker compose build && docker compose up jupyter -d


# 2. Descargar imágenes Neurodesk (una vez)

# 2.1. MRtrix3 oficial (incluye FSL y ANTs para scripts internos)
docker pull mrtrix3/mrtrix3:latest
# 2.2  FSL completo vía neurodocker (para eddy_cuda con GPU)
docker pull brainlife/fsl:6.0.0
# 2.3  ANTs oficial
docker pull antsx/ants:latest


# FSL está configurado con CUDA 7.5, por ello, para ajustarlo a CUDA 12, se crea la imagen
docker run --rm repronim/neurodocker:latest generate docker \
    --base-image nvidia/cuda:12.1.0-runtime-ubuntu22.04 \
    --pkg-manager apt \
    --yes \
    --fsl version=6.0.7.8 \
    > Dockerfile.fsl

cat Dockerfile.fsl

# Abrir el archivo
nano Dockerfile.fsl


Inserta este bloque después de la línea ENTRYPOINT ["/neurodocker/startup.sh"]:

# Crear symlink eddy_cuda → eddy_cuda10.2 (incluido en FSL 6.0.7.8)
RUN ln -sf /opt/fsl-6.0.7.8/bin/eddy_cuda10.2 \
           /opt/fsl-6.0.7.8/bin/eddy_cuda
           
docker build -f Dockerfile.fsl -t fsl-cuda12:6.0.7.8 .


Verificacion

docker run --rm --gpus all fsl-cuda12:6.0.7.8 eddy_cuda --version

docker run --rm --gpus all fsl-cuda12:6.0.7.8 bash -c "ls -la /opt/fsl-6.0.7.8/bin/eddy_cuda*"

<!-- # Instalar eddy_cuda compatible con CUDA 12
RUN curl -fsSL https://fsl.fmrib.ox.ac.uk/fsldownloads/eddy/eddy_cuda10.2 \
    -o /opt/fsl-6.0.7.8/bin/eddy_cuda \
    && chmod +x /opt/fsl-6.0.7.8/bin/eddy_cuda

# Instalar libcuda stub para linking
RUN apt-get update -qq && apt-get install -y -q \
    libcuda1 \
    && rm -rf /var/lib/apt/lists/*

docker build -f Dockerfile.fsl -t fsl-cuda12:6.0.7.8 . -->


<!-- # A Alertantiva
# Generar el Dockerfile automáticamente con neurodocker
docker run --rm repronim/neurodocker:latest generate docker \
    --base-image debian:bullseye \
    --pkg-manager apt \
    --mrtrix3 version=3.0.4 \
    --fsl version=6.0.7.8 \
    --ants version=2.4.3 \
    > Dockerfile.neuroimaging -->



Identificador de archivos

Se crea el entorno con uv

uv venv connectome-gen
source connectome-gen/bin/activate
uv pip install pandas openpyxl jupyterlab


# 3. Pipeline completo para sub-001
docker compose run --rm mrtrix3 bash /scripts/02_preprocess_dwi.sh sub-001
docker compose run --rm fsl     bash /scripts/02b_eddy.sh sub-001          # ← GPU aquí
docker compose run --rm mrtrix3 bash /scripts/02c_postproc.sh sub-001
docker compose run --rm mrtrix3 bash /scripts/03_tractography.sh sub-001
docker compose run --rm ants    bash /scripts/04_register_atlas.sh sub-001
docker compose run --rm mrtrix3 bash /scripts/04b_connectome.sh sub-001



ETAPA 2a — Preprocesamiento básico        ← YA EJECUTADO ✅
  mrconvert → dwidenoise → mrdegibbs → dwi2mask

ETAPA 2b — Corrección eddy                ← YA EJECUTADO ✅
  BET → eddy_cuda

ETAPA 2c — Post-procesamiento             ← ESTÁS AQUÍ
  mrconvert → dwibiascorrect → dwi2mask → dwi2tensor → tensor2metric
  Outputs: dwi_preprocessed.mif, FA, MD, AD, RD

ETAPA 3 — Respuesta + FODs                ← SIGUIENTE
  dwi2response dhollander → dwi2fod msmt_csd → mtnormalise
  Outputs: wm.txt, gm.txt, csf.txt, wmfod.mif

ETAPA 4 — Tractografía
  tckgen (iFOD2) → tcksift2
  Outputs: tracks_10M.tck, sift_weights.txt

Los pasos 1 y 2 funcionaron perfectamente. El error está en mtnormalise — el factor de balance de GM es 0, lo que indica que el FOD de GM tiene señal insuficiente. Esto es común con datos de b=800 y 32 direcciones donde la separación GM/CSF es limitada.

El algoritmo dhollander detectó correctamente los 3 tejidos, pero la señal de GM a b=800 es muy baja para que mtnormalise calcule un factor de balance estable. Esto es una limitación conocida con b-values bajos — no afecta la calidad de la tractografía porque tckgen solo usa el FOD de WM (fod_wm_norm.mif). La GM se usa opcionalmente para seeding pero no es crítica.


ETAPA 5 — Registro atlas + Conectoma
  ANTs registro → tck2connectome
  Outputs: connectome_246x246.csv