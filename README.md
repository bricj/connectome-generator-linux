# Pipeline FTD: DICOM → Conectoma → GNN
### Pontificia Universidad Javeriana — Neuroimaging + Deep Learning

---

## Estructura del proyecto

```
proyecto-ftd/
├── Dockerfile              ← Imagen base CUDA + Python + Jupyter
├── docker-compose.yml      ← Orquestación de contenedores
├── requirements.txt        ← Dependencias Python
├── data/
│   ├── bids/               ← NIfTIs en formato BIDS (entrada)
│   │   └── sub-001/
│   │       ├── anat/sub-001_T1w.nii.gz
│   │       └── dwi/sub-001_dwi.{nii.gz,bvec,bval,json}
│   └── atlases/
│       └── BN_Atlas_246_2mm.nii.gz   ← Descargar manualmente
├── results/                ← Salidas del pipeline (por sujeto)
└── scripts/
    ├── 02_preprocess_dwi.sh
    ├── 02b_eddy.sh
    ├── 02c_postproc.sh
    ├── 03_tractography.sh
    ├── 04_register_atlas.sh
    ├── 04b_connectome.sh
    └── 05_gnn_analysis.ipynb
```

---

## Prerrequisitos

- Windows 11 + WSL2 + Docker Desktop
- NVIDIA Container Toolkit instalado
- RTX 4060 (CUDA 12.x)
- 16+ GB RAM recomendado

---

## PASO 0: Preparación (una sola vez)

### 0.1 Descargar atlas Brainnetome
```
https://atlas.brainnetome.org/bnatlas.html
→ Descargar: BN_Atlas_246_2mm.nii.gz
→ Colocar en: ./data/atlases/BN_Atlas_246_2mm.nii.gz
```

### 0.2 Build y levantar entorno
```bash
# Construir imagen Jupyter con CUDA
docker compose build

# Levantar Jupyter (queda corriendo en background)
docker compose up jupyter -d

# Verificar GPU en Jupyter
docker exec neurodesk-ftd python3 -c "import torch; print(torch.cuda.is_available())"
# Debe imprimir: True

# Abrir Jupyter en el navegador
# → http://localhost:8888
```

### 0.3 Descargar imágenes Neurodesk (una sola vez, ~10 GB)
```bash
docker pull vnmd/mrtrix3_3.0.4_20220509:latest
docker pull vnmd/fsl_6.0.7.8_20240913:latest
docker pull vnmd/freesurfer_7.3.2_20230119:latest
docker pull vnmd/ants_2.4.3_20220913:latest
```

---

## PASO 1: Organizar datos BIDS

Coloca tus NIfTIs en la estructura esperada:
```
data/bids/sub-001/anat/sub-001_T1w.nii.gz
data/bids/sub-001/dwi/sub-001_dwi.nii.gz
data/bids/sub-001/dwi/sub-001_dwi.bvec
data/bids/sub-001/dwi/sub-001_dwi.bval
data/bids/sub-001/dwi/sub-001_dwi.json
```

---

## PASO 2: Preprocesamiento DWI (sujeto piloto: sub-001)

Ejecutar en orden — cada script termina indicando el siguiente:

```bash
# 2a. Denoise + Gibbs + preparar para eddy (MRtrix3)
docker compose run --rm mrtrix3 bash /scripts/02_preprocess_dwi.sh sub-001

# 2b. Corrección eddy con GPU ← EL MÁS IMPORTANTE (5 min vs 2h)
docker compose run --rm fsl bash /scripts/02b_eddy.sh sub-001

# 2c. Bias correction + métricas DTI (FA, MD)
docker compose run --rm mrtrix3 bash /scripts/02c_postproc.sh sub-001
```

**Salidas en:** `results/sub-001/preproc/`
- `dwi_preprocessed.mif` ← DWI corregido (entrada a tractografía)
- `dti/FA.nii.gz`, `dti/MD.nii.gz` ← métricas DTI (features nodales)

---

## PASO 3: Tractografía probabilística iFOD2 (~20-30 min)

```bash
docker compose run --rm mrtrix3 bash /scripts/03_tractography.sh sub-001
```

**Salidas en:** `results/sub-001/tractography/`
- `tracks_1000000.tck` ← 1M streamlines
- `sift2_weights.txt` ← pesos biológicamente plausibles

---

## PASO 4: Atlas + Conectoma

```bash
# 4a. Registro ANTs: atlas MNI → T1w → DWI (~10-15 min)
docker compose run --rm ants bash /scripts/04_register_atlas.sh sub-001

# 4b. Generar matriz 246×246 con tck2connectome
docker compose run --rm mrtrix3 bash /scripts/04b_connectome.sh sub-001
```

**Salidas en:** `results/sub-001/connectome/`
- `connectome_sift2.csv` ← **RESULTADO PRINCIPAL** (246×246)
- `connectome_meanlength.csv` ← longitud media de fibras

### Verificar calidad del conectoma
El script imprime automáticamente:
- ✓ Densidad aceptable: 5–30%
- ⚠ Densidad < 1%: problema de registro atlas → DWI
- ⚠ Densidad > 40%: parcellación demasiado permisiva

---

## PASO 5: GNN + SHAP (Jupyter)

Abrir: http://localhost:8888 → `scripts/05_gnn_analysis.ipynb`

El notebook hace:
1. Carga y valida conectomas de todos los sujetos
2. Log-normalización + simetría + binarización p80
3. Convierte a grafos torch_geometric
4. Exporta a `.mat` compatible con BrainIB
5. SHAP: top-K conexiones diagnósticamente relevantes

### Clasificación recomendada
- **Inicio:** bvFTD vs Control (binary, más balanceado)
- **Después:** multi-clase FTD (bvFTD / svPPA / nfvPPA)
- **Excluir inicialmente:** AD, NE (contaminación de categorías)

### Hiperparámetros recomendados para BrainIB con Brainnetome
```python
batch_size = 8
epochs = 100
mi_weight = 0.01
num_node_features = 246   # perfil de conectividad
self.num_nodes = 246
# Cambiar a StratifiedKFold(n_splits=5)
```

---

## Flujo de tiempo estimado por sujeto

| Paso | Herramienta | GPU | Tiempo |
|------|-------------|-----|--------|
| Preproc DWI | MRtrix3 | ✗ | ~10 min |
| eddy_cuda | FSL | ✓ RTX 4060 | ~5 min |
| Bias + DTI | MRtrix3 | ✗ | ~5 min |
| Tractografía iFOD2 | MRtrix3 | ✗ | ~25 min |
| Registro ANTs | ANTs | ✗ | ~15 min |
| Conectoma | MRtrix3 | ✗ | ~2 min |
| **Total/sujeto** | | | **~62 min** |
| **114 sujetos** | | | **~118h → paralelizar** |

Para batch processing, usar `parallel` o `xargs` con 2-4 sujetos simultáneos.

---

## Troubleshooting frecuente

**Conectoma todo ceros / densidad < 1%**
→ Problema de registro. Verificar que `atlas_in_dwi.nii.gz` tiene etiquetas (1-246).
→ Comando: `mrinfo results/sub-001/registration/atlas_in_dwi.nii.gz -stats`

**eddy_cuda no encontrado**
→ El contenedor FSL de Neurodesk ya incluye eddy_cuda. Si falla, verificar:
→ `docker compose run --rm fsl which eddy_cuda`

**CUDA out of memory en PyTorch**
→ Reducir `batch_size = 4` en BrainIB
→ O usar `torch.cuda.empty_cache()` entre folds

**Dimensiones MRtrix3 ≠ 246**
→ Ejecutar limpieza de atlas: filtrar ROIs 0 y renumerar consecutivamente
→ Usar el script de parcellación cleaning del pipeline anterior
