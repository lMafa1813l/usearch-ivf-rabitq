#include <usearch/index_dense.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <direct.h>
#include <process.h>
#else
#include <unistd.h>
#endif

using namespace std;

namespace {
namespace us = unum::usearch;
namespace bin = us::ivf_rabitq_detail;
using index_t = us::index_dense_t;
using key_t = index_t::key_t;
using clock_t = chrono::steady_clock;

constexpr size_t base_rows = 1000000, published_k = 100, nlist = 1024;
constexpr size_t cuts[] = {1, 10, 100};
constexpr char usage[] =
    "Uso: evaluar --dataset <sift|gist> --data-dir <ruta> [--index-dir <ruta>] "
    "[--queries <N>] [--k <K>] [--csv <archivo>]";

void require(bool ok, string const& message) {
    if (!ok)
        throw runtime_error(message);
}

template <typename result_t> void check(result_t&& result, char const* operation) {
    if (!result)
        throw runtime_error(string(operation) + ": " + result.error.release());
}

struct options_t {
    string dataset, data_dir, index_dir = "indices", csv;
    size_t queries = 50, k = 100;
};

size_t count_arg(string const& value, size_t maximum, string const& flag) {
    require(!value.empty() && value.find_first_not_of("0123456789") == string::npos,
            flag + " requiere un entero positivo");
    auto const number = stoull(value);
    require(number && number <= maximum, flag + " fuera del rango permitido");
    return static_cast<size_t>(number);
}

options_t parse(int argc, char** argv) {
    options_t options;
    for (int i = 1; i < argc; i += 2) {
        string const flag = argv[i];
        require(i + 1 < argc && argv[i + 1][0], "Falta el valor de " + flag);
        string const value = argv[i + 1];
        if (flag == "--dataset")
            options.dataset = value;
        else if (flag == "--data-dir")
            options.data_dir = value;
        else if (flag == "--index-dir")
            options.index_dir = value;
        else if (flag == "--queries")
            options.queries = count_arg(value, 10000, flag);
        else if (flag == "--k")
            options.k = count_arg(value, base_rows, flag);
        else if (flag == "--csv")
            options.csv = value;
        else
            throw runtime_error("Opcion desconocida: " + flag);
    }
    require(options.dataset == "sift" || options.dataset == "gist", "--dataset requiere sift o gist");
    require(!options.data_dir.empty(), "Falta --data-dir");
    require(options.dataset != "gist" || options.queries <= 1000, "GIST tiene 1000 consultas");
    return options;
}

string parent_dir(string const& path) {
#ifdef _WIN32
    auto const slash = path.find_last_of("/\\");
    if (slash == 2 && path[1] == ':')
        return path.substr(0, 3);
#else
    auto const slash = path.find_last_of('/');
#endif
    return slash == string::npos ? "" : path.substr(0, slash ? slash : 1);
}

enum class path_kind { missing, directory, file };

path_kind path_status(string const& path) {
#ifdef _WIN32
    struct _stat64 info;
    int const status = _stat64(path.c_str(), &info);
    bool const is_directory = status == 0 && (info.st_mode & _S_IFMT) == _S_IFDIR;
#else
    struct stat info;
    int const status = stat(path.c_str(), &info);
    bool const is_directory = status == 0 && S_ISDIR(info.st_mode);
#endif
    if (status == 0)
        return is_directory ? path_kind::directory : path_kind::file;
    require(errno == ENOENT, "No se pudo comprobar la ruta " + path);
    return path_kind::missing;
}

void create_directory(string const& path) {
    if (path.empty() || path_status(path) == path_kind::directory)
        return;
    auto const parent = parent_dir(path);
    if (parent != path)
        create_directory(parent);
#ifdef _WIN32
    int const status = _mkdir(path.c_str());
#else
    int const status = mkdir(path.c_str(), 0777);
#endif
    require(status == 0 || (errno == EEXIST && path_status(path) == path_kind::directory),
            "No se pudo crear el directorio " + path);
}

// --- carga de datos .bin y utilidades de medicion ---
// primero revisamos la cabecera del .bin y leemos solo las filas que vamos a usar
template <typename scalar_t>
vector<scalar_t> read_matrix(string const& path, size_t rows, size_t cols,
                             size_t count, unsigned type) {
    unsigned char header[32];
    ifstream file(path, ios::binary | ios::ate);
    auto const bytes = sizeof(header) + uint64_t(rows) * cols * sizeof(scalar_t);
    require(file && file.tellg() == static_cast<streamoff>(bytes), "Tamano ANNBIN incorrecto: " + path);
    file.seekg(0);
    require(file.read(reinterpret_cast<char*>(header), sizeof(header)) &&
                memcmp(header, "ANNBIN\0", 8) == 0 && bin::get_le(header + 8, 4) == 1 &&
                bin::get_le(header + 12, 4) == type && bin::get_le(header + 16, 8) == rows &&
                bin::get_le(header + 24, 8) == cols && count <= rows,
            "Encabezado ANNBIN incorrecto: " + path);
    vector<scalar_t> values(count * cols);
    auto read = [&](void* dest, size_t size) { return !!file.read(static_cast<char*>(dest), size); };
    for (size_t offset = 0; offset < values.size();) {
        auto const chunk = (min)(values.size() - offset, size_t(1) << 22);
        require(bin::read_scalars(read, values.data() + offset, chunk), "Lectura incompleta: " + path);
        offset += chunk;
    }
    return values;
}

struct ranking_t {
    vector<key_t> ids;
    vector<float> distances;

    explicit ranking_t(size_t k) : ids(k), distances(k) {}

    bool matches(ranking_t const& reference, size_t count) const {
        return ids.size() >= count && reference.ids.size() >= count &&
               equal(ids.begin(), ids.begin() + count, reference.ids.begin()) &&
               memcmp(distances.data(), reference.distances.data(), count * sizeof(float)) == 0;
    }
};

// --- metodo 1: fuerza bruta (oraculo exacto en float32) ---
void brute_force(float const* query, vector<float> const& base, size_t d, ranking_t& ranking) {
    // nos quedamos con los k más cercanos y, si empatan, gana el id menor
    using neighbor_t = pair<float, key_t>;
    priority_queue<neighbor_t> heap;
    for (size_t id = 0; id != base_rows; ++id) {
        neighbor_t const candidate(us::metric_l2sq_gt<float>{}(query, base.data() + id * d, d), id);
        if (heap.size() < ranking.ids.size())
            heap.push(candidate);
        else if (candidate < heap.top()) {
            heap.pop();
            heap.push(candidate);
        }
    }
    for (size_t i = ranking.ids.size(); i; --i) {
        ranking.ids[i - 1] = heap.top().second;
        ranking.distances[i - 1] = heap.top().first;
        heap.pop();
    }
}

struct measurement_t {
    array<size_t, 3> local{}, published{};
    size_t exact_top100 = 0;
    vector<double> ms;

    void score(ranking_t const& result, ranking_t const& oracle, int32_t const* reference, size_t k) {
        for (size_t i = 0; i != local.size(); ++i) {
            size_t const cut = cuts[i];
            if (cut > k)
                continue;
            auto const end = result.ids.begin() + (min)(cut, result.ids.size());
            for (size_t j = 0; j != cut; ++j) {
                local[i] += find(result.ids.begin(), end, oracle.ids[j]) != end;
                published[i] += find(result.ids.begin(), end, key_t(reference[j])) != end;
            }
        }
        if (k >= 100)
            exact_top100 += result.matches(oracle, 100);
    }
};

// --- impresion de la tabla comparativa y export a csv ---
struct table_t {
    ofstream csv;
    ostream& output;
    size_t queries, k;

    table_t(options_t const& options, ostream& out) : output(out), queries(options.queries), k(options.k) {
        if (!options.csv.empty()) {
            create_directory(parent_dir(options.csv));
            csv.open(options.csv);
            require(!!csv, "No se pudo abrir el CSV " + options.csv);
            csv << "metodo,configuracion,recall_1_local,recall_1_publicado,recall_10_local,recall_10_publicado,"
                   "recall_100_local,recall_100_publicado,top100_exactos,media_ms,p95_ms,qps\n";
        }
        output << "\nRecall como fraccion local/publicado. Distancias de busqueda en L2^2 float32.\n";
        line({"Metodo", "Configuracion", "Recall@1", "Recall@10", "Recall@100", "Top-100 exactos",
              "Media (ms)", "p95 (ms)", "QPS"});
    }

    void line(array<string, 9> const& cells) {
        int const widths[] = {15, 50, 18, 18, 18, 17, 12, 12};
        output << left;
        for (size_t i = 0; i != cells.size() - 1; ++i)
            output << setw(widths[i]) << cells[i];
        output << cells.back() << '\n';
    }

    static string number(double value, int decimals) {
        ostringstream text;
        text << fixed << setprecision(decimals) << value;
        return text.str();
    }

    void row(string const& method, string const& config, measurement_t const& data) {
        auto times = data.ms;
        sort(times.begin(), times.end());
        double const mean = accumulate(times.begin(), times.end(), 0.0) / queries;
        double const p95 = times[(95 * queries + 99) / 100 - 1];
        string const exact = k >= 100 ? to_string(data.exact_top100) + "/" + to_string(queries) : "N/D";
        array<string, 9> cells{{method, config, "", "", "", exact, number(mean, 3), number(p95, 3),
                                          number(1000.0 / mean, 2)}};
        if (csv.is_open())
            csv << method << ',' << config;
        for (size_t i = 0; i != data.local.size(); ++i) {
            double const total = double(cuts[i] * queries);
            auto const local = k >= cuts[i] ? number(data.local[i] / total, 5) : "N/D";
            auto const published = k >= cuts[i] ? number(data.published[i] / total, 5) : "N/D";
            cells[i + 2] = k >= cuts[i] ? local + "/" + published : "N/D";
            if (csv.is_open())
                csv << ',' << local << ',' << published;
        }
        if (csv.is_open())
            csv << ',' << exact << ',' << cells[6] << ',' << cells[7] << ',' << cells[8] << '\n';
        line(cells);
    }

    void close() {
        if (csv.is_open()) {
            csv.close();
            require(!!csv, "Error al escribir el CSV");
        }
    }
};

index_t load_or_build(string const& path, path_kind kind, bool ivf, size_t d,
                      vector<float> const& base) {
    require(kind != path_kind::directory, "Se esperaba un archivo de indice: " + path);
    bool const load = kind == path_kind::file;
    us::index_dense_config_t config(16, 128, 256);
    config.backend = ivf ? us::index_dense_backend_t::ivf_rabitq_k : us::index_dense_backend_t::hnsw_k;
    config.nlist = nlist;
    config.rotation = us::ivf_rotation_t::fwht_k;
    config.enable_key_lookups = !ivf;
    cerr << (load ? "Cargando " : "Construyendo ") << path << '\n';
    auto start = clock_t::now();
    auto created = index_t::make({d, us::metric_kind_t::l2sq_k, us::scalar_kind_t::f32_k},
                                 config, us::default_free_value<key_t>(), {load ? 0 : base_rows, 1});
    check(created, "Reserva del indice");
    auto& index = created.index;
    if (load) {
        start = clock_t::now();
        check(index.load(path.c_str()), "Carga del indice");
    } else {
        if (ivf)
            check(index.train(base.data(), base_rows, d), "Entrenamiento IVF");
        for (size_t id = 0; id != base_rows; ++id) {
            check(index.add(id, base.data() + id * d, 0), "Insercion");
            if ((id + 1) % 100000 == 0)
                cerr << "  " << (id + 1) << '/' << base_rows << " vectores\n";
        }
        if (ivf)
            check(index.finalize_ivf(), "Compactacion IVF");
    }
    auto const elapsed = chrono::duration<double>(clock_t::now() - start).count();
    require(index.size() == base_rows && index.dimensions() == d &&
                index.metric_kind() == us::metric_kind_t::l2sq_k && index.scalar_kind() == us::scalar_kind_t::f32_k &&
                index.config().backend == config.backend,
            "Indice incompatible con el dataset: " + path);
    require(ivf ? index.config().nlist == nlist && index.config().rotation == config.rotation : index.connectivity() == 16,
            "Configuracion de indice incompatible: " + path);
    if (!load) {
        // guardamos primero en un temporal, por si falla antes de tener el indice completo
        create_directory(parent_dir(path));
#ifdef _WIN32
        auto const pid = _getpid();
#else
        auto const pid = getpid();
#endif
        auto const partial = path + "." + to_string(pid) + ".usearch";
        try {
            check(index.save(partial.c_str()), "Guardado del indice");
            if (rename(partial.c_str(), path.c_str()) != 0)
                require(path_status(path) == path_kind::file, "No se pudo publicar el indice " + path);
        } catch (...) {
            remove(partial.c_str());
            throw;
        }
        remove(partial.c_str());
    }
    cerr << (load ? "Cargado " : "Guardado ") << path << " (" << elapsed << " s de "
              << (load ? "carga" : "construccion") << ")\n";
    return move(index);
}

template <typename search_t>
bool evaluate(search_t&& search, char const* method, string const& config, vector<float> const& queries,
              size_t d, vector<ranking_t> const& oracle, vector<int32_t> const& published,
              table_t& table, bool exact = false) {
    check(search(queries.data()), "Calentamiento");
    measurement_t data;
    bool verified = true;
    for (size_t i = 0; i != table.queries; ++i) {
        ranking_t ranking(table.k);
        auto const start = clock_t::now();
        auto result = search(queries.data() + i * d);
        check(result, "Busqueda");
        auto const count = result.dump_to(ranking.ids.data(), ranking.distances.data(), table.k);
        data.ms.push_back(chrono::duration<double, milli>(clock_t::now() - start).count());
        ranking.ids.resize(count);
        ranking.distances.resize(count);
        data.score(ranking, oracle[i], published.data() + i * published_k, table.k);
        // en exacto vemos si coinciden los ids y los bits de distancia, y si quedó todo certificado
        if (exact && (!ranking.matches(oracle[i], table.k) || !result.ivf_stats.terminated_by_bound ||
                      result.ivf_stats.members_pruned_by_estimate)) {
            cerr << "El modo exacto no reprodujo o no certifico la consulta " << i << '\n';
            verified = false;
        }
    }
    table.row(method, config, data);
    return verified;
}

int run(options_t const& options) {
    bool const gist = options.dataset == "gist";
    size_t const d = gist ? 960 : 128, query_rows = gist ? 1000 : 10000;
    auto const prefix = options.index_dir + '/' + options.dataset;
    auto const hnsw_path = prefix + "-hnsw.usearch", ivf_path = prefix + "-ivf.usearch";
    auto const hnsw_kind = path_status(hnsw_path), ivf_kind = path_status(ivf_path);
    // aca cargamos los .bin del dataset, con las consultas y los vecinos que vamos a comparar
    auto const queries = read_matrix<float>(options.data_dir + "/test.bin", query_rows, d, options.queries, 1);
    auto const published = read_matrix<int32_t>(
        options.data_dir + "/neighbors.bin", query_rows, published_k, options.queries, 3);
    // para el recall publicado usamos los ids y de las distancias solo revisamos el formato
    read_matrix<float>(options.data_dir + "/distances.bin", query_rows, published_k, 0, 1);
    for (auto const id : published)
        require(id >= 0 && size_t(id) < base_rows, "ID publicado fuera de train.bin");
    auto base = read_matrix<float>(options.data_dir + "/train.bin", base_rows, d, base_rows, 1);

    vector<ranking_t> oracle;
    oracle.reserve(options.queries);
    measurement_t brute;
    {
        ranking_t warmup(options.k);
        brute_force(queries.data(), base, d, warmup);
    }
    brute.ms.reserve(options.queries);
    // calentamos fuera del cronómetro, igual que con los indices
    ranking_t warmup(options.k);
    brute_force(queries.data(), base, d, warmup);
    for (size_t i = 0; i != options.queries; ++i) {
        oracle.emplace_back(options.k);
        auto const start = clock_t::now();
        brute_force(queries.data() + i * d, base, d, oracle.back());
        brute.ms.push_back(chrono::duration<double, milli>(clock_t::now() - start).count());
        brute.score(oracle.back(), oracle.back(), published.data() + i * published_k, options.k);
    }

    // cargamos un índice a la vez y soltamos train apenas ya no haga falta para construir
    if (hnsw_kind != path_kind::missing && ivf_kind != path_kind::missing)
        vector<float>().swap(base);
    table_t table(options, cout);
    table.row("Fuerza bruta", "L2^2 float32", brute);
    // --- metodo 2: usearch hnsw (baseline del grafo original) ---
    {
        auto index = load_or_build(hnsw_path, hnsw_kind, false, d, base);
        if (ivf_kind != path_kind::missing)
            vector<float>().swap(base);
        for (size_t ef : {256, 2048, 16384}) {
            if (!gist && ef == 16384)
                break;
            index.change_expansion_search(ef);
            evaluate([&](float const* q) { return index.search(q, options.k, 0); }, "USearch HNSW",
                     "efSearch=" + to_string(ef), queries, d, oracle, published, table);
        }
    }
    // --- metodo 3: ivf-flat (control sin cuantizacion sobre las mismas listas) ---
    auto index = load_or_build(ivf_path, ivf_kind, true, d, base);
    vector<float>().swap(base);
    if (ivf_kind == path_kind::file)
        check(index.finalize_ivf(), "Preparacion de listas IVF");
    array<size_t, 3> const probes{{128, 256, 384}};
    auto const probe_count = gist ? probes.size() : probes.size() - 1;
    for (size_t i = 0; i != probe_count; ++i) {
        auto const nprobe = probes[i];
        evaluate([&](float const* q) { return index.search_ivf_flat(q, options.k, nprobe, 0); }, "IVF-Flat",
                 "nlist=1024 nprobe=" + to_string(nprobe), queries, d, oracle, published, table);
    }
    // --- metodo 4: ivf-rabitq (nuestro motor en modo adaptativo y exacto determinista) ---
    us::ivf_progressive_search_config_t config;
    config.mode = us::ivf_progressive_mode_t::adaptive_k;
    config.z = 3.0;
    config.quantize_query = false;
    auto search = [&](float const* q) { return index.search(q, options.k, config, 0); };
    for (size_t i = 0; i != probe_count; ++i) {
        config.nprobe_max = probes[i];
        evaluate(search, "IVF-RaBitQ", "adaptativo FWHT z=3 LUT float listas=" + to_string(probes[i]),
                 queries, d, oracle, published, table);
    }
    config.mode = us::ivf_progressive_mode_t::exact_k;
    config.init_nprobe = 8;
    config.init_rerank_k = 300;
    bool const verified = evaluate(search, "IVF-RaBitQ", "exacto FWHT epsilon_0=1 arranque=8/300 LUT double",
                                   queries, d, oracle, published, table, true);
    table.close();
    return verified ? 0 : 1;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && string(argv[1]) == "--help") {
            cout << usage << '\n';
            return 0;
        }
        return run(parse(argc, argv));
    } catch (exception const& error) {
        cerr << error.what() << '\n' << usage << '\n';
        return 1;
    }
}
