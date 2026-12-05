"""Audita, exporta y verifica SIFT y GIST de ann-benchmarks.

Cada .bin comienza con 32 bytes little-endian (`struct.Struct("<8sIIQQ")`):
magic ANNBIN seguido de dos bytes nulos, versión uint32, tipo uint32,
filas uint64 y columnas uint64. La versión es 1 y los códigos de tipo son
1=float32, 2=float64, 3=int32, 4=int64. A continuación vienen los datos
little-endian por filas, sin relleno. Los IDs son índices base cero de train.
"""

import argparse
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import h5py
import numpy as np


DATASETS = ("sift-128-euclidean", "gist-960-euclidean")
KEYS = ("train", "test", "neighbors", "distances")
MAGIC = b"ANNBIN\0\0"
VERSION = 1
HEADER = struct.Struct("<8sIIQQ")
DTYPE_CODES = {"<f4": 1, "<f8": 2, "<i4": 3, "<i8": 4}
CHUNK_BYTES = 16 * 1024 * 1024


def inspect(source):
    print(f"  Llaves HDF5: {', '.join(sorted(source.keys()))}")
    matrices = {key: source[key] for key in KEYS}
    for key, matrix in matrices.items():
        if not isinstance(matrix, h5py.Dataset) or matrix.ndim != 2 or not all(matrix.shape):
            raise ValueError(f"{key}: se esperaba una matriz bidimensional no vacía")
        print(f"  {key}: shape={matrix.shape}, dtype={matrix.dtype}")

    train, test, neighbors, distances = (matrices[key] for key in KEYS)
    n, dimension = train.shape
    queries, k = neighbors.shape
    if test.shape != (queries, dimension) or distances.shape != neighbors.shape or k > n:
        raise ValueError("Dimensiones incompatibles entre las matrices")
    if any(matrix.dtype.newbyteorder("<") != np.dtype("<f4") for matrix in (train, test)):
        raise ValueError("train y test deben conservar los vectores float32 del original")
    if neighbors.dtype.kind != "i" or distances.dtype.kind != "f":
        raise ValueError("neighbors debe contener enteros y distances, números de coma flotante")

    metric = source.attrs.get("distance")
    if isinstance(metric, bytes):
        metric = metric.decode("utf-8")
    print(f"  N={n}, consultas={queries}, d={dimension}, k={k}, atributo distance={metric!r}")
    if metric != "euclidean":
        raise ValueError("Se esperaba el atributo HDF5 distance='euclidean'")
    return matrices


def export_matrix(matrix, path, n):
    dtype = matrix.dtype.newbyteorder("<")
    code = DTYPE_CODES[dtype.str]
    rows, cols = matrix.shape
    block_rows = max(1, CHUNK_BYTES // (cols * dtype.itemsize))
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".part", delete=False) as output:
            temporary = Path(output.name)
            output.write(HEADER.pack(MAGIC, VERSION, code, rows, cols))
            for start in range(0, rows, block_rows):
                block = np.asarray(matrix[start : start + block_rows], dtype=dtype, order="C")
                if path.stem == "neighbors" and (block.min() < 0 or block.max() >= n):
                    raise ValueError("neighbors contiene un ID fuera de train")
                output.write(memoryview(block).cast("B"))
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def open_export(path, matrix):
    dtype = matrix.dtype.newbyteorder("<")
    rows, cols = matrix.shape
    expected_header = (MAGIC, VERSION, DTYPE_CODES[dtype.str], rows, cols)
    with path.open("rb") as source:
        if HEADER.unpack(source.read(HEADER.size)) != expected_header:
            raise ValueError(f"{path}: encabezado incorrecto")
        expected_size = HEADER.size + rows * cols * dtype.itemsize
        if os.fstat(source.fileno()).st_size != expected_size:
            raise ValueError(f"{path}: tamaño incorrecto")
    return np.memmap(path, dtype=dtype, mode="r", offset=HEADER.size, shape=(rows, cols))


def verify_distances(directory, matrices):
    train, test, neighbors, distances = (
        open_export(directory / f"{key}.bin", matrices[key]) for key in KEYS
    )
    sample_rows = np.linspace(0, len(test) - 1, min(32, len(test)), dtype=np.intp)
    observed = distances[sample_rows].astype(np.float64)
    squared = np.empty_like(observed)
    for sample, row in enumerate(sample_rows):
        ids = neighbors[row]
        np.testing.assert_array_equal(ids, matrices["neighbors"][row])
        np.testing.assert_array_equal(distances[row], matrices["distances"][row])
        np.testing.assert_array_equal(test[row], matrices["test"][row])
        sorted_ids, order = np.unique(ids, return_inverse=True)
        np.testing.assert_array_equal(train[sorted_ids], matrices["train"][sorted_ids])
        delta = train[sorted_ids[order]].astype(np.float64) - test[row].astype(np.float64)
        squared[sample] = np.einsum("ij,ij->i", delta, delta)

    matches = []
    for label, calculated in (("L2", np.sqrt(squared)), ("L2²", squared)):
        max_error = np.max(np.abs(observed - calculated))
        print(f"  {label}: error absoluto máximo = {max_error:.9g}")
        if np.allclose(observed, calculated, rtol=1e-4, atol=1e-5):
            matches.append(label)
    if len(matches) != 1:
        raise ValueError(f"Clasificación ambigua o incompatible de distances.bin: {matches}")
    print(f"  distances.bin almacena {matches[0]} ({observed.size} pares comprobados)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()
    for name in DATASETS:
        source_path = args.data_dir / f"{name}.hdf5"
        directory = args.data_dir / name
        print(f"{source_path.name}")
        with h5py.File(source_path, "r") as source:
            matrices = inspect(source)
            directory.mkdir(exist_ok=True)
            for key, matrix in matrices.items():
                export_matrix(matrix, directory / f"{key}.bin", len(matrices["train"]))
            verify_distances(directory, matrices)


if __name__ == "__main__":
    main()
