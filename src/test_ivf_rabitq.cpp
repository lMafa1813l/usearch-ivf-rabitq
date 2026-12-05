#include <usearch/index_dense.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace std;

namespace {
namespace us = unum::usearch;
using index_t = us::index_dense_t;
using neighbor_t = pair<float, index_t::key_t>;

void require(bool ok, char const* message) {
    if (!ok)
        throw runtime_error(message);
}

template <typename result_t> void check(result_t&& result, char const* operation) {
    if (!result)
        throw runtime_error(string(operation) + ": " + result.error.release());
}

index_t make_index(size_t d, size_t nlist, size_t capacity,
                   us::ivf_rotation_t rotation = us::ivf_rotation_t::fwht_k) {
    us::index_dense_config_t config;
    config.backend = us::index_dense_backend_t::ivf_rabitq_k;
    config.nlist = nlist;
    config.rotation = rotation;
    config.enable_key_lookups = false;
    auto created = index_t::make({d, us::metric_kind_t::l2sq_k, us::scalar_kind_t::f32_k},
                                 config, us::default_free_value<index_t::key_t>(), {capacity, 1});
    check(created, "Reserva");
    return move(created.index);
}

// aca sacamos la referencia con fuerza bruta, sumando en float32 y desempatando por id
vector<neighbor_t> brute_force(vector<float> const& base, size_t d, float const* query) {
    vector<neighbor_t> neighbors;
    for (size_t id = 0; id != base.size() / d; ++id) {
        float distance = 0.0f;
        for (size_t j = 0; j != d; ++j) {
            float const delta = query[j] - base[id * d + j];
            distance += delta * delta;
        }
        neighbors.emplace_back(distance, id);
    }
    sort(neighbors.begin(), neighbors.end());
    return neighbors;
}

void compare(index_t::search_result_t const& result, vector<neighbor_t> const& expected, size_t k) {
    require(result.size() == (min)(k, expected.size()), "Cardinalidad incorrecta");
    for (size_t i = 0; i != result.size(); ++i) {
        auto const match = result[i];
        require(match.member.key == expected[i].second, "ID u orden distinto del oraculo");
        require(memcmp(&match.distance, &expected[i].first, sizeof(float)) == 0, "Bits de L2^2 distintos");
    }
}

void compare_exact(index_t const& index, float const* query, vector<neighbor_t> const& expected, size_t k) {
    us::ivf_progressive_search_config_t config;
    config.init_nprobe = 8;
    config.init_rerank_k = 300;
    auto result = index.search(query, k, config, 0);
    check(result, "Busqueda exacta");
    compare(result, expected, k);
    auto const& s = result.ivf_stats;
    require(s.terminated_by_bound && !s.terminated_by_budget && !s.members_pruned_by_estimate,
            "Falta el certificado determinista");
    require(s.members_pruned_by_cluster + s.members_pruned_by_ring + s.members_pruned_by_cs +
                s.exact_distances_started == index.size(),
            "Hay originales pendientes de verificar o certificar");
}

void arbitrary_dimensions() {
    constexpr size_t n = 180, lists = 5;
    mt19937 random(42);
    // probamos tamaños a los dos lados de 64 bits para pasar por el relleno del código
    for (size_t d : {1, 3, 63, 64, 65, 130}) {
        vector<float> centers(lists * d), base(n * d), query(d);
        for (size_t group = 0; group != lists; ++group)
            centers[group * d] = float(100 * group);
        auto index = make_index(d, lists, n);
        check(index.train(centers.data(), lists, d), "Entrenamiento sintetico");
        for (size_t id = 0; id != n; ++id) {
            for (size_t j = 0; j != d; ++j)
                base[id * d + j] = float(int(random() % 65) - 32) / 8;
            base[id * d] += centers[(id % lists) * d];
            check(index.add(id, base.data() + id * d, 0), "Insercion sintetica");
        }
        for (size_t i = 0; i != 12; ++i) {
            copy_n(base.data() + i * d, d, query.data());
            query[d - 1] += 0.25f;
            auto const expected = brute_force(base, d, query.data());
            for (size_t k : {1, 10, 100, 181})
                compare_exact(index, query.data(), expected, k);
        }
    }
}

void zero_residuals_and_ties() {
    constexpr size_t d = 130, n = 5;
    vector<float> base(n * d), query(d);
    float const positions[] = {1.f, -1.f, 0.f, 0.f, 4.f};
    for (size_t id = 0; id != n; ++id)
        base[id * d] = positions[id];
    auto index = make_index(d, n, n);
    check(index.train(base.data(), n, d), "Centroides coincidentes con los originales");
    // metemos los ids al revés para ver si los empates salen igual que en fuerza bruta
    for (size_t id = n; id-- > 0;)
        check(index.add(id, base.data() + id * d, 0), "Insercion con residuo nulo");
    auto const expected = brute_force(base, d, query.data());
    require(expected[0].second == 2 && expected[1].second == 3 && expected[2].second == 0,
            "El caso sintetico debe tener empates en L2^2=0 y L2^2=1");
    for (size_t k : {1, 3, 5})
        compare_exact(index, query.data(), expected, k);
    us::ivf_progressive_search_config_t config;
    config.mode = us::ivf_progressive_mode_t::adaptive_k;
    config.nprobe_max = n;
    auto adaptive = index.search(query.data(), 3, config, 0);
    check(adaptive, "Busqueda adaptativa con residuo nulo");
    compare(adaptive, expected, 3);
}

void flat_on_selected_lists() {
    vector<float> const centers{0.f, 10.f, 20.f};
    vector<float> const base{9.f, 11.f, 20.f, 22.f};
    auto index = make_index(1, centers.size(), base.size());
    check(index.train(centers.data(), centers.size(), 1), "Centroides para IVF-Flat");
    for (size_t id = 0; id != base.size(); ++id)
        check(index.add(id, &base[id], 0), "Insercion para IVF-Flat");
    float const query = 0.f;
    {
        auto flat = index.search_ivf_flat(&query, base.size(), 1, 0);
        check(flat, "IVF-Flat con una lista");
        compare(flat, {{81.f, 0}, {121.f, 1}}, base.size());
        require(flat.ivf_lists().size() == 1 && flat.ivf_lists()[0] == index.ivf_list_for_slot(0),
                "IVF-Flat debe sondear la lista no vacia mas cercana");
        auto const& s = flat.ivf_stats;
        require(s.centroids_compared == centers.size() && s.originals_verified == 2 && !s.codes_evaluated &&
                    !s.members_pruned_by_prefix && !s.members_pruned_by_cluster && !s.members_pruned_by_ring,
                "El escaneo IVF-Flat debe evaluar completos todos los originales sondeados");
    }
    auto flat = index.search_ivf_flat(&query, base.size(), centers.size(), 0);
    check(flat, "IVF-Flat con todas las listas");
    compare(flat, brute_force(base, 1, &query), base.size());
}

struct temporary_index_t {
    string path = "prueba-ivf-" +
                       to_string(chrono::high_resolution_clock::now().time_since_epoch().count()) +
                       ".usearch";
    ~temporary_index_t() { remove(path.c_str()); }
};

void disk_round_trip() {
    constexpr size_t d = 130, n = 21, lists = 3;
    vector<float> base(n * d), centers(lists * d), query(d);
    for (size_t j = 0; j != lists; ++j)
        centers[j * d] = float(32 * j);
    for (size_t id = 0; id != n; ++id) {
        base[id * d] = centers[(id % lists) * d];
        base[id * d + d - 1] = float(int(id % 7) - 3) * 0.5f;
    }
    query[d - 1] = 0.125f;
    auto const expected = brute_force(base, d, query.data());
    // con cada rotación revisamos la firma del archivo y buscamos otra vez al cargarlo
    for (auto rotation : {us::ivf_rotation_t::fwht_k, us::ivf_rotation_t::qr_k}) {
        temporary_index_t file;
        {
            auto index = make_index(d, lists, n, rotation);
            check(index.train(centers.data(), lists, d), "Entrenamiento para persistencia");
            for (size_t id = 0; id != n; ++id)
                check(index.add(id, base.data() + id * d, 0), "Insercion para persistencia");
            check(index.finalize_ivf(), "Compactacion");
            compare_exact(index, query.data(), expected, n);
            check(index.save(file.path.c_str()), "Guardado en disco");
        }
        {
            ifstream bytes(file.path, ios::binary);
            char magic[8];
            char const* expected_magic = rotation == us::ivf_rotation_t::fwht_k ? "UIVFRBQ2" : "UIVFRBQ1";
            require(bytes.read(magic, sizeof(magic)) && memcmp(magic, expected_magic, sizeof(magic)) == 0,
                    "Formato binario inesperado");
        }
        auto loaded = make_index(d, lists, 0);
        check(loaded.load(file.path.c_str()), "Recarga desde disco");
        require(loaded.config().rotation == rotation && loaded.size() == n && loaded.dimensions() == d,
                "Metadatos incompatibles tras la recarga");
        for (size_t k : {1, 10, 21})
            compare_exact(loaded, query.data(), expected, k);
        auto flat = loaded.search_ivf_flat(query.data(), n, lists, 0);
        check(flat, "IVF-Flat tras recarga");
        compare(flat, expected, n);
    }
}
} // namespace

int main() {
    struct test_t {
        char const* name;
        void (*run)();
    };
    test_t const tests[] = {
        {"dimensiones arbitrarias y exactitud bit a bit", arbitrary_dimensions},
        {"residuos nulos y empates", zero_residuals_and_ties},
        {"IVF-Flat sobre las listas existentes", flat_on_selected_lists},
        {"guardado y recarga de UIVFRBQ1 y UIVFRBQ2", disk_round_trip},
    };
    for (auto const& test : tests) {
        try {
            test.run();
            cout << "OK: " << test.name << '\n';
        } catch (exception const& error) {
            cerr << "FALLO: " << test.name << " | " << error.what() << '\n';
            return 1;
        }
    }
    cout << "Todas las pruebas pasaron.\n";
}
