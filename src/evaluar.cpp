#include <usearch/index_dense.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <direct.h>
#endif

using namespace std;

namespace {
namespace us = unum::usearch;
namespace bin = us::ivf_rabitq_detail;
using index_t = us::index_dense_t;
using key_t = index_t::key_t;
using clock_t = chrono::steady_clock;

constexpr size_t base_rows = 1000000, published_k = 100, nlist = 1024;
constexpr char usage[] =
    "Uso: evaluar [--dataset <sift|gist>] [--data-dir <ruta>] [--index-dir <ruta>] "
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
    size_t queries = 50;
    vector<size_t> ks{10, 50, 100};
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
            options.ks = {count_arg(value, base_rows, flag)};
        else if (flag == "--csv")
            options.csv = value;
        else
            throw runtime_error("Opcion desconocida: " + flag);
    }
    require(options.dataset.empty() || options.dataset == "sift" || options.dataset == "gist",
            "--dataset requiere sift o gist");
    require(!options.dataset.empty() || (options.data_dir.empty() && options.csv.empty()),
            "--data-dir y --csv requieren --dataset");
    require(options.dataset == "sift" || options.queries <= 1000, "GIST tiene 1000 consultas");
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
    size_t local = 0, published = 0, exact = 0;
    vector<double> ms;

    bool score(ranking_t const& result, ranking_t const& oracle, int32_t const* reference, size_t k) {
        unordered_set<key_t> const found(result.ids.begin(), result.ids.end());
        for (size_t j = 0; j != k; ++j)
            local += found.count(oracle.ids[j]);
        if (k <= published_k)
            for (size_t j = 0; j != k; ++j)
                published += found.count(key_t(reference[j]));
        bool const matches = result.matches(oracle, k);
        exact += matches;
        return matches;
    }
};

// --- impresion de la tabla comparativa y export a csv ---
struct table_t {
    ofstream csv;
    ostream& output;
    size_t queries;

    table_t(options_t const& options, ostream& out) : output(out), queries(options.queries) {
        create_directory(parent_dir(options.csv));
        csv.open(options.csv);
        require(!!csv, "No se pudo abrir el CSV " + options.csv);
        csv << "k,metodo,configuracion,recall_local,recall_publicado,topk_exactos,media_ms,p95_ms,qps\n";
        output << "\n" << options.dataset << " (" << queries << " consultas, L2^2 float32)\n";
        line({"k", "Metodo", "Configuracion", "Recall local", "Recall publicado", "Top-k exactos",
              "Media (ms)", "p95 (ms)", "QPS"});
    }

    void line(array<string, 9> const& cells) {
        int const widths[] = {9, 15, 52, 15, 18, 16, 12, 12};
        output << left;
        for (size_t i = 0; i != cells.size() - 1; ++i)
            output << setw(widths[i]) << cells[i];
        output << cells.back() << '\n';
    }

    static string number(double value, int decimals) {
        ostringstream text;
        text.imbue(locale::classic());
        text << fixed << setprecision(decimals) << value;
        return text.str();
    }

    void row(size_t k, string const& method, string const& config, measurement_t const& data) {
        auto times = data.ms;
        sort(times.begin(), times.end());
        double const mean = accumulate(times.begin(), times.end(), 0.0) / queries;
        double const p95 = times[(95 * queries + 99) / 100 - 1];
        double const total = double(k) * queries;
        array<string, 9> const cells{{to_string(k), method, config, number(data.local / total, 5),
                                     k <= published_k ? number(data.published / total, 5) : "N/D",
                                     to_string(data.exact) + "/" + to_string(queries),
                                     number(mean, 3), number(p95, 3), number(1000.0 / mean, 2)}};
        csv << cells.front();
        for (size_t i = 1; i != cells.size(); ++i)
            csv << ',' << cells[i];
        csv << '\n';
        line(cells);
    }

    void close() {
        csv.close();
        require(!!csv, "Error al escribir el CSV");
    }
};

index_t load_index(string const& path, bool ivf, size_t d) {
    us::index_dense_config_t config(16, 128, 256);
    config.backend = ivf ? us::index_dense_backend_t::ivf_rabitq_k : us::index_dense_backend_t::hnsw_k;
    config.nlist = nlist;
    config.rotation = us::ivf_rotation_t::fwht_k;
    config.enable_key_lookups = !ivf;
    cerr << "Cargando " << path << '\n';
    auto created = index_t::make({d, us::metric_kind_t::l2sq_k, us::scalar_kind_t::f32_k},
                                 config, us::default_free_value<key_t>(), {0, 1});
    check(created, "Reserva del indice");
    auto& index = created.index;
    auto const start = clock_t::now();
    check(index.load(path.c_str()), "Carga del indice");
    auto const elapsed = chrono::duration<double>(clock_t::now() - start).count();
    require(index.size() == base_rows && index.dimensions() == d &&
                index.metric_kind() == us::metric_kind_t::l2sq_k && index.scalar_kind() == us::scalar_kind_t::f32_k &&
                index.config().backend == config.backend,
            "Indice incompatible con el dataset: " + path);
    require(ivf ? index.config().nlist == nlist && index.config().rotation == config.rotation : index.connectivity() == 16,
            "Configuracion de indice incompatible: " + path);
    cerr << "Cargado " << path << " (" << elapsed << " s de carga)\n";
    return move(index);
}

template <typename search_t>
bool evaluate(search_t&& search, char const* method, string const& config, vector<float> const& queries,
              size_t d, vector<ranking_t> const& oracle, vector<int32_t> const& published,
              table_t& table, vector<size_t> const& ks, bool exact = false) {
    bool verified = true;
    for (size_t k : ks) {
        check(search(queries.data(), k), "Calentamiento");
        measurement_t data;
        data.ms.reserve(table.queries);
        for (size_t i = 0; i != table.queries; ++i) {
            ranking_t ranking(k);
            auto const start = clock_t::now();
            auto result = search(queries.data() + i * d, k);
            check(result, "Busqueda");
            auto const count = result.dump_to(ranking.ids.data(), ranking.distances.data(), k);
            data.ms.push_back(chrono::duration<double, milli>(clock_t::now() - start).count());
            ranking.ids.resize(count);
            ranking.distances.resize(count);
            bool const matches = data.score(ranking, oracle[i], published.data() + i * published_k, k);
            if (exact && (!matches || !result.ivf_stats.terminated_by_bound ||
                          result.ivf_stats.members_pruned_by_estimate)) {
                cerr << "El modo exacto no reprodujo o no certifico la consulta " << i << " con k=" << k << '\n';
                verified = false;
            }
        }
        table.row(k, method, config, data);
    }
    return verified;
}

int run(options_t options) {
    bool const gist = options.dataset == "gist";
    size_t const d = gist ? 960 : 128, query_rows = gist ? 1000 : 10000;
    if (options.data_dir.empty())
        options.data_dir = gist ? "data/gist-960-euclidean" : "data/sift-128-euclidean";
    if (options.csv.empty())
        options.csv = "results/" + options.dataset + ".csv";
    auto const prefix = options.index_dir + '/' + options.dataset;
    auto const hnsw_path = prefix + "-hnsw.usearch", ivf_path = prefix + "-ivf.usearch";
    for (auto const& path : {hnsw_path, ivf_path})
        require(path_status(path) == path_kind::file, "No se encontro el archivo de indice: " + path);
    // aca cargamos los .bin del dataset, con las consultas y los vecinos que vamos a comparar
    auto const queries = read_matrix<float>(options.data_dir + "/test.bin", query_rows, d, options.queries, 1);
    auto const published = read_matrix<int32_t>(
        options.data_dir + "/neighbors.bin", query_rows, published_k, options.queries, 3);
    // para el recall publicado usamos los ids y de las distancias solo revisamos el formato
    read_matrix<float>(options.data_dir + "/distances.bin", query_rows, published_k, 0, 1);
    for (auto const id : published)
        require(id >= 0 && size_t(id) < base_rows, "ID publicado fuera de train.bin");
    vector<ranking_t> oracle;
    oracle.reserve(options.queries);
    table_t table(options, cout);
    {
        cerr << "Calculando el ground truth local de " << options.dataset << '\n';
        auto const base = read_matrix<float>(options.data_dir + "/train.bin", base_rows, d, base_rows, 1);
        size_t const oracle_k = (max)(published_k, *max_element(options.ks.begin(), options.ks.end()));
        auto timed_brute_force = [&](size_t i, ranking_t& ranking, measurement_t& data) {
            auto const start = clock_t::now();
            brute_force(queries.data() + i * d, base, d, ranking);
            data.ms.push_back(chrono::duration<double, milli>(clock_t::now() - start).count());
        };

        measurement_t oracle_run;
        oracle_run.ms.reserve(options.queries);
        ranking_t warmup(oracle_k);
        brute_force(queries.data(), base, d, warmup);
        for (size_t i = 0; i != options.queries; ++i) {
            oracle.emplace_back(oracle_k);
            timed_brute_force(i, oracle.back(), oracle_run);
            oracle_run.score(oracle.back(), oracle.back(), published.data() + i * published_k, oracle_k);
        }
        for (size_t k : options.ks) {
            if (k == oracle_k) {
                table.row(k, "Fuerza bruta", "L2^2 float32", oracle_run);
                continue;
            }
            measurement_t data;
            data.ms.reserve(options.queries);
            ranking_t ranking(k);
            brute_force(queries.data(), base, d, ranking);
            for (size_t i = 0; i != options.queries; ++i) {
                timed_brute_force(i, ranking, data);
                data.score(ranking, oracle[i], published.data() + i * published_k, k);
            }
            table.row(k, "Fuerza bruta", "L2^2 float32", data);
        }
    }

    // Se carga un indice a la vez para reducir el uso de memoria.
    {
        auto index = load_index(hnsw_path, false, d);
        for (size_t ef : {256, 2048, 16384}) {
            if (!gist && ef == 16384)
                break;
            index.change_expansion_search(ef);
            evaluate([&](float const* q, size_t k) { return index.search(q, k, 0); }, "USearch HNSW",
                     "efSearch=" + to_string(ef), queries, d, oracle, published, table, options.ks);
        }
    }
    // --- metodo 3: ivf-flat (control sin cuantizacion sobre las mismas listas) ---
    auto index = load_index(ivf_path, true, d);
    check(index.finalize_ivf(), "Preparacion de listas IVF");
    array<size_t, 3> const probes{{128, 256, 384}};
    auto const probe_count = gist ? probes.size() : probes.size() - 1;
    for (size_t i = 0; i != probe_count; ++i) {
        auto const nprobe = probes[i];
        evaluate([&](float const* q, size_t k) { return index.search_ivf_flat(q, k, nprobe, 0); }, "IVF-Flat",
                 "nlist=1024 nprobe=" + to_string(nprobe), queries, d, oracle, published, table, options.ks);
    }
    // --- metodo 4: ivf-rabitq (nuestro motor en modo adaptativo y exacto determinista) ---
    us::ivf_progressive_search_config_t config;
    config.mode = us::ivf_progressive_mode_t::adaptive_k;
    config.z = 3.0;
    config.quantize_query = false;
    auto search = [&](float const* q, size_t k) { return index.search(q, k, config, 0); };
    for (size_t i = 0; i != probe_count; ++i) {
        config.nprobe_max = probes[i];
        evaluate(search, "IVF-RaBitQ", "adaptativo FWHT z=3 LUT float listas=" + to_string(probes[i]),
                 queries, d, oracle, published, table, options.ks);
    }
    config.mode = us::ivf_progressive_mode_t::exact_k;
    config.init_nprobe = 8;
    config.init_rerank_k = 300;
    bool const verified = evaluate(search, "IVF-RaBitQ", "exacto FWHT epsilon_0=1 arranque=8/300 LUT double",
                                   queries, d, oracle, published, table, options.ks, true);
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
        auto options = parse(argc, argv);
        if (!options.dataset.empty())
            return run(options);
        options.dataset = "sift";
        int const sift = run(options);
        options.dataset = "gist";
        int const gist = run(options);
        return sift || gist ? 1 : 0;
    } catch (exception const& error) {
        cerr << error.what() << '\n' << usage << '\n';
        return 1;
    }
}
