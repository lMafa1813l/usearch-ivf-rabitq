# USearch IVF-RaBitQ

Índice vectorial header-only en C++11 basado en el núcleo C++ de USearch v2.26.6. Integra IVF con códigos RaBitQ de un bit, rotación FWHT y originales en `float32`. La búsqueda adaptativa usa una tabla de consulta (LUT) en `float`. El modo exacto prioriza con RaBitQ y certifica los descartes mediante cotas deterministas. HNSW se conserva como referencia y la ablación IVF-Flat recorre íntegramente los originales de las listas seleccionadas.

Los radios de lista se expresan en L2. Las búsquedas devuelven L2² y Fuerza Bruta acumula en `float32`, con desempate por ID ascendente. El exacto conserva la LUT certificada en `double` y verifica los candidatos sobre los originales. La implementación de origen corresponde a `52db64ab` de la rama `ivf-rabitq`. Se conservan sus formatos de índice IVF `UIVFRBQ1` (QR) y `UIVFRBQ2` (FWHT).

## Estructura

| Ruta | Contenido |
| --- | --- |
| `include/usearch/` | Cuatro headers del núcleo, con el índice IVF-RaBitQ y su serialización |
| `src/main.cpp` | Evaluador de Fuerza Bruta, HNSW, IVF-Flat e IVF-RaBitQ |
| `src/test_ivf_rabitq.cpp` | Pruebas sintéticas y de persistencia |
| `scripts/prepare_datasets.py` | Exportación y auditoría de los datasets HDF5 |
| `data/` | Archivos locales de SIFT y GIST |
| `indices/` | Índices locales, reutilizados entre ejecuciones |
| `LICENSE` | Licencia Apache 2.0 de USearch |

## Compilar y ejecutar

Ejecuta desde la raíz con GCC de 64 bits. Los siguientes comandos usan PowerShell con MinGW-w64.

```powershell
g++ -O3 -std=c++11 -Iinclude src/test_ivf_rabitq.cpp -o test_ivf_rabitq.exe
.\test_ivf_rabitq.exe
g++ -O3 -std=c++11 -Iinclude src/main.cpp -o evaluar.exe
```

Para preparar los datos desde HDF5, coloca `sift-128-euclidean.hdf5` y `gist-960-euclidean.hdf5` de ann-benchmarks en `data/`. Con NumPy y h5py disponibles, ejecuta `python -B scripts/prepare_datasets.py --data-dir data`. Cada directorio exportado contiene `train.bin`, `test.bin`, `neighbors.bin` y `distances.bin`. Si ya tienes los cuatro binarios de una colección, puedes usar su directorio directamente.

```powershell
.\evaluar.exe --dataset sift --data-dir data/sift-128-euclidean --index-dir indices --queries 50 --k 100 --csv results/sift.csv
.\evaluar.exe --dataset gist --data-dir data/gist-960-euclidean --index-dir indices --queries 50 --k 100 --csv results/gist.csv
```

El evaluador usa un hilo y las primeras `N` consultas del archivo de prueba. Por defecto usa `indices/`, 50 consultas y `k=100`. Si falta un índice, lo construye y lo guarda. HNSW se construye con `M=16` y `efConstruction=128`. IVF se entrena con 1024 listas y diez iteraciones de Lloyd sobre una muestra de 32 768 filas. Cada carga o construcción se mide por separado. La carga de GIST utiliza memoria suficiente para mantener los originales mientras se reconstruye en RAM la disposición por listas.

| Método | SIFT 1M | GIST 1M |
| --- | --- | --- |
| HNSW | `efSearch=256,2048` | `efSearch=256,2048,16384` |
| IVF-Flat | `nprobe=128,256` | `nprobe=128,256,384` |
| IVF-RaBitQ adaptativo | 128 y 256 listas, `z=3.0` | 128, 256 y 384 listas, `z=3.0` |
| IVF-RaBitQ exacto | `epsilon_0=1.0`, `init_nprobe=8`, `init_rerank_k=300` | Misma configuración |
| IVF-RaBitQ adaptativo | 128 y 256 listas, `z=3.0` | 128, 256 y 384 listas, `z=3.0` |
| IVF-RaBitQ exacto | `epsilon_0=1.0`, `init_nprobe=8`, `init_rerank_k=300` | Misma configuración |

La tabla compara el recall por ID frente al oráculo local y frente a los vecinos publicados. `Top-100 exactos` cuenta consultas con los mismos IDs en el mismo orden y los mismos bits de L2² que Fuerza Bruta. Si `k` queda por debajo de un corte, ese corte aparece como `N/D`. El modo exacto valida el top-`k` completo y devuelve un código distinto de cero si hay una discrepancia. La media y el p95 incluyen la búsqueda y la extracción del ranking tras una consulta de calentamiento. El p95 usa el rango más próximo y QPS se calcula a partir de la latencia media.
