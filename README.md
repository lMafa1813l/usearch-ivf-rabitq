# USearch + IVF-RaBitQ

Implementación de un índice **IVF-RaBitQ** en C++11 (*header-only*) integrado sobre el núcleo C++ de **USearch v2.26.6**, basada en el paper de Gao & Long (2024).

El motor particiona los vectores con *k-means* (IVF), aplica rotación ortogonal rápida (**FWHT**) y cuantiza cada residuo a **1 bit por dimensión** manteniendo los vectores originales en `float32` para el refinamiento. Soporta dos modos de búsqueda:
- **Modo adaptativo:** usa una tabla de consulta (LUT) por byte en `float` y poda probabilística para lograr alta precisión con baja latencia.
- **Modo exacto:** prioriza candidatos con RaBitQ (LUT en `double`) y descarta solo con cotas deterministas, garantizando el mismo top-*k* que Fuerza Bruta.

Para evaluar el rendimiento de forma justa, el programa principal compara en una misma ejecución **Fuerza Bruta**, **USearch HNSW** (original), **IVF-Flat** (mismas listas sin cuantización) e **IVF-RaBitQ**.

## Estructura del proyecto

- `include/usearch/` — headers base de USearch (`index.hpp`, `index_plugins.hpp`, `index_dense.hpp`) más la implementación y serialización del motor en `index_ivf_rabitq.hpp`.
- `src/main.cpp` — programa de evaluación comparativa (Fuerza Bruta, HNSW, IVF-Flat e IVF-RaBitQ).
- `src/test_ivf_rabitq.cpp` — pruebas unitarias (dimensiones arbitrarias, residuos nulos, empates, serialización y exactitud frente a Fuerza Bruta).
- `src/query_cli.cpp` — consultas desde consola con los índices guardados.
- `src/medir_indexacion.cpp` — tiempos de construcción y memoria de IVF-Flat e IVF-RaBitQ.
- `scripts/prepare_datasets.py` — convierte los archivos `.hdf5` de *ann-benchmarks* a formato binario `.bin`.
- `data/` y `indices/` — carpetas locales (ignoradas en Git) para los datasets y los índices guardados en disco.
- `LICENSE` — licencia Apache 2.0 de USearch.

## Compilación y pruebas

Requiere CMake y un compilador GCC/MinGW-w64 de 64 bits con soporte para C++11. Con `g++` y `mingw32-make` en `PATH`, ejecuta desde la raíz del proyecto en `cmd`.

```bat
set "CMAKE_GENERATOR=MinGW Makefiles"
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
build\test_ivf_rabitq.exe
```

Si quieres compilar con SSSE3, añade `-DENABLE_SSSE3=ON` al comando de configuración.

## Consultas por consola

```bat
build\query_cli.exe --dataset sift --query-id 0 --k 10
build\query_cli.exe --dataset gist --query-id 0 --k 10
build\query_cli.exe --method ivf-flat --nprobe 128 --vector-file "C:\datos\consulta_sift.txt"
build\query_cli.exe --method hnsw --query-id 0
build\query_cli.exe --mode exacto --interactive
```

Por defecto se usa SIFT, IVF-RaBitQ en modo adaptativo, `nprobe=256` y `k=10`. IVF-RaBitQ e IVF-Flat cargan el mismo archivo `sift-ivf.usearch` o `gist-ivf.usearch`. HNSW carga `sift-hnsw.usearch` o `gist-hnsw.usearch`. Puedes cambiar las rutas con `--index-dir` y `--data-dir`.

`--nprobe` ajusta las listas que se pueden explorar en modo adaptativo y en IVF-Flat. El modo exacto arranca con 8 listas y continúa hasta certificar el resultado.

`--query-id` lee una fila de `test.bin` contando desde cero y muestra el recall cuando `neighbors.bin` contiene al menos `k` vecinos de referencia por consulta. `--vector-file` acepta valores separados por espacios, comas o saltos de línea, con 128 coordenadas para SIFT y 960 para GIST. En modo interactivo escribe `id 0` o `vec` seguido de todas las coordenadas en una línea. Usa `salir` o `exit` para terminar.

## Medir la indexación

```bat
build\medir_indexacion.exe
```

El programa lee `train.bin` de SIFT y GIST y construye cada índice IVF con 1024 listas en un hilo. `results/indexacion.csv` recoge el tiempo de entrenamiento, inserción y compactación, y la memoria aproximada del índice terminado en MB decimales. La lectura del dataset queda fuera del cronómetro.
