# USearch + IVF-RaBitQ

Implementación de un índice **IVF-RaBitQ** en C++11 (*header-only*) integrado sobre el núcleo C++ de **USearch v2.26.6**, basada en el paper de Gao & Long (2024).

El motor particiona los vectores con *k-means* (IVF), aplica rotación ortogonal rápida (**FWHT**) y cuantiza cada residuo a **1 bit por dimensión** manteniendo los vectores originales en `float32` para el refinamiento. Soporta dos modos de búsqueda:
- **Modo adaptativo:** usa una tabla de consulta (LUT) por byte en `float` y poda probabilística para lograr alta precisión con baja latencia.
- **Modo exacto:** prioriza candidatos con RaBitQ (LUT en `double`) y descarta solo con cotas deterministas, garantizando el mismo top-*k* que Fuerza Bruta.

Para evaluar el rendimiento de forma justa, el programa principal compara en una misma ejecución **Fuerza Bruta**, **USearch HNSW** (original), **IVF-Flat** (mismas listas sin cuantización) e **IVF-RaBitQ**.

## Estructura del proyecto

- `include/usearch/` — headers base de USearch (`index.hpp`, `index_plugins.hpp`, `index_dense.hpp`) más la implementación y serialización del motor en `index_ivf_rabitq.hpp`.
- `src/evaluar.cpp` — programa de evaluación comparativa (Fuerza Bruta, HNSW, IVF-Flat e IVF-RaBitQ).
- `src/test_ivf_rabitq.cpp` — pruebas unitarias (dimensiones arbitrarias, residuos nulos, empates, serialización y exactitud frente a Fuerza Bruta).
- `scripts/prepare_datasets.py` — convierte los archivos `.hdf5` de *ann-benchmarks* a formato binario `.bin`.
- `data/` y `indices/` — carpetas locales (ignoradas en Git) para los datasets y los índices guardados en disco.
- `LICENSE` — licencia Apache 2.0 de USearch.

## Compilación y pruebas

Requiere un compilador GCC/MinGW-w64 de 64 bits con soporte para C++11. Desde la raíz del proyecto:

```bash
# Compilar y correr las pruebas unitarias
g++ -O3 -std=c++11 -Iinclude src/test_ivf_rabitq.cpp -o test_ivf_rabitq.exe
.\test_ivf_rabitq.exe

# Compilar el programa de evaluación
g++ -O3 -std=c++11 -Iinclude src/evaluar.cpp -o evaluar.exe
