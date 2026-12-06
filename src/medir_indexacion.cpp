#include <usearch/index_dense.hpp>

#include "annbin.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;

namespace {
namespace us = unum::usearch;
namespace bin = us::ivf_rabitq_detail;
using index_t = us::index_dense_t;
using clock_t = chrono::steady_clock;

constexpr size_t base_rows = 1000000, nlist = 1024;
constexpr double bytes_per_mb = 1000000.0;

template <typename result_t> void check(result_t&& result, char const* operation) {
    if (!result)
        throw runtime_error(string(operation) + ": " + result.error.release());
}

struct flat_list_t {
    vector<index_t::key_t> ids;
    vector<float> originals;
};

struct measurement_t {
    double seconds, ram_mb;
};

measurement_t measure_flat(vector<float> const& base, size_t d) {
    auto const start = clock_t::now();
    vector<float> centers(nlist * d);
    vector<flat_list_t> lists(nlist);
    // usamos el mismo k-means y la misma asignacion que en rabitq
    if (!bin::train_centroids(base.data(), base_rows, d, d, nlist, centers))
        throw runtime_error("Fallo el entrenamiento IVF-Flat");
    cerr << "  centroides listos\n";
    for (size_t id = 0; id != base_rows; ++id) {
        auto const* point = base.data() + id * d;
        auto const j = bin::nearest_centroid(point, centers.data(), d, nlist);
        if (j == nlist)
            throw runtime_error("Distancia no finita al asignar un vector IVF-Flat");
        auto& list = lists[j];
        list.ids.push_back(id);
        list.originals.insert(list.originals.end(), point, point + d);
        if ((id + 1) % 100000 == 0)
            cerr << "  " << (id + 1) << '/' << base_rows << " vectores\n";
    }
    // compactamos las listas antes de contar su capacidad
    size_t bytes = sizeof(centers) + sizeof(lists) + centers.capacity() * sizeof(float) +
                   lists.capacity() * sizeof(flat_list_t);
    for (auto& list : lists) {
        list.ids.shrink_to_fit();
        list.originals.shrink_to_fit();
        bytes += list.ids.capacity() * sizeof(index_t::key_t) + list.originals.capacity() * sizeof(float);
    }
    return {chrono::duration<double>(clock_t::now() - start).count(), bytes / bytes_per_mb};
}

measurement_t measure_rabitq(vector<float> const& base, size_t d) {
    us::index_dense_config_t config(16, 128, 256);
    config.backend = us::index_dense_backend_t::ivf_rabitq_k;
    config.nlist = nlist;
    config.rotation = us::ivf_rotation_t::fwht_k;
    config.enable_key_lookups = false;

    auto const start = clock_t::now();
    auto created = index_t::make({d, us::metric_kind_t::l2sq_k, us::scalar_kind_t::f32_k}, config,
                                 us::default_free_value<index_t::key_t>(), {base_rows, 1});
    check(created, "Reserva del indice");
    auto& index = created.index;
    check(index.train(base.data(), base_rows, d), "Entrenamiento IVF-RaBitQ");
    cerr << "  centroides listos\n";
    for (size_t id = 0; id != base_rows; ++id) {
        check(index.add(id, base.data() + id * d, 0), "Insercion IVF-RaBitQ");
        if ((id + 1) % 100000 == 0)
            cerr << "  " << (id + 1) << '/' << base_rows << " vectores\n";
    }
    check(index.finalize_ivf(), "Compactacion IVF-RaBitQ");
    auto const seconds = chrono::duration<double>(clock_t::now() - start).count();
    return {seconds, index.memory_usage() / bytes_per_mb};
}

void row(ostream& csv, string const& dataset, char const* method, char const* config, measurement_t result) {
    csv << dataset << ',' << method << ',' << config << ',' << fixed << setprecision(3)
        << result.seconds << ',' << result.ram_mb << endl;
    if (!csv)
        throw runtime_error("Error al escribir results/indexacion.csv");
}
} // namespace

int main() {
    try {
        ofstream csv("results/indexacion.csv");
        csv.imbue(locale::classic());
        if (!csv)
            throw runtime_error("No se pudo abrir results/indexacion.csv");
        csv << "dataset,metodo,configuracion,tiempo_indexado_s,ram_mb\n";
        for (string const dataset : {"sift", "gist"}) {
            size_t const d = dataset == "sift" ? 128 : 960;
            string const path = "data/" + dataset + '-' + to_string(d) + "-euclidean/train.bin";
            annbin::matrix_t<float> training(path, 1);
            if (training.rows() != base_rows || training.cols() != d)
                throw runtime_error("Dimensiones incorrectas en " + path);
            auto const base = training.read(0, base_rows);
            cerr << dataset << " IVF-Flat\n";
            row(csv, dataset, "IVF-Flat", "nlist=1024", measure_flat(base, d));
            cerr << dataset << " IVF-RaBitQ\n";
            row(csv, dataset, "IVF-RaBitQ", "nlist=1024 FWHT", measure_rabitq(base, d));
        }
        csv.close();
        if (!csv)
            throw runtime_error("Error al cerrar results/indexacion.csv");
        return 0;
    } catch (exception const& error) {
        cerr << error.what() << '\n';
        return 1;
    }
}
