#include <usearch/index_dense.hpp>

#include "annbin.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

using namespace std;

namespace {
namespace us = unum::usearch;
using index_t = us::index_dense_t;
using clock_t = chrono::steady_clock;

constexpr size_t base_rows = 1000000, nlist = 1024;
constexpr char usage[] =
    "Uso: query_cli [--dataset sift|gist] [--data-dir ruta] [--index-dir ruta]\n"
    "                 [--method ivf-rabitq|hnsw|ivf-flat] [--mode adaptativo|exacto]\n"
    "                 [--nprobe N] [--k N] (--query-id idx | --vector-file ruta | --interactive)";

void require(bool ok, string const& message) {
    if (!ok)
        throw runtime_error(message);
}

template <typename result_t> void check(result_t&& result, char const* operation) {
    if (!result)
        throw runtime_error(string(operation) + ": " + result.error.release());
}

size_t count_arg(string const& value, size_t min_value, size_t max_value, string const& label) {
    auto const message = label + " requiere un entero entre " + to_string(min_value) + " y " + to_string(max_value);
    require(!value.empty() && value.find_first_not_of("0123456789") == string::npos, message);
    unsigned long long number;
    try {
        number = stoull(value);
    } catch (out_of_range const&) {
        throw runtime_error(message);
    }
    require(number >= min_value && number <= max_value, message);
    return size_t(number);
}

struct options_t {
    string dataset = "sift", data_dir, index_dir = "indices";
    string method = "ivf-rabitq", mode = "adaptativo", vector_file;
    size_t k = 50, nprobe = 256, query_id = 0;
    bool by_id = false, interactive = false;
};

options_t parse(int argc, char** argv) {
    options_t options;
    unsigned inputs = 0;
    for (int i = 1; i < argc; ++i) {
        string const flag = argv[i];
        if (flag == "--interactive") {
            options.interactive = true;
            ++inputs;
            continue;
        }
        require(i + 1 < argc && argv[i + 1][0] && string(argv[i + 1]).compare(0, 2, "--") != 0,
                "Falta el valor de " + flag);
        string const value = argv[++i];
        if (flag == "--dataset")
            options.dataset = value;
        else if (flag == "--data-dir")
            options.data_dir = value;
        else if (flag == "--index-dir")
            options.index_dir = value;
        else if (flag == "--method")
            options.method = value;
        else if (flag == "--mode")
            options.mode = value;
        else if (flag == "--nprobe")
            options.nprobe = count_arg(value, 1, nlist, flag);
        else if (flag == "--k")
            options.k = count_arg(value, 1, base_rows, flag);
        else if (flag == "--query-id") {
            options.query_id = count_arg(value, 0, (numeric_limits<size_t>::max)(), flag);
            options.by_id = true;
            ++inputs;
        } else if (flag == "--vector-file") {
            options.vector_file = value;
            ++inputs;
        } else
            throw runtime_error("Opcion desconocida: " + flag);
    }
    require(options.dataset == "sift" || options.dataset == "gist", "--dataset requiere sift o gist");
    require(options.method == "ivf-rabitq" || options.method == "hnsw" || options.method == "ivf-flat",
            "--method requiere ivf-rabitq, hnsw o ivf-flat");
    require(options.mode == "adaptativo" || options.mode == "exacto", "--mode requiere adaptativo o exacto");
    require(inputs == 1, "Elige una entrada: --query-id, --vector-file o --interactive");
    if (options.data_dir.empty())
        options.data_dir = options.dataset == "sift" ? "data/sift-128-euclidean" : "data/gist-960-euclidean";
    return options;
}

vector<float> read_vector(istream& input, size_t d) {
    vector<float> point;
    point.reserve(d);
    string line;
    while (getline(input, line)) {
        replace(line.begin(), line.end(), ',', ' ');
        istringstream fields(line);
        string field;
        while (fields >> field) {
            istringstream number(field);
            number.imbue(locale::classic());
            float coordinate;
            require(bool(number >> coordinate) && number.eof() && isfinite(coordinate),
                    "Coordenada invalida: " + field);
            require(point.size() < d, "El vector debe tener " + to_string(d) + " coordenadas");
            point.push_back(coordinate);
        }
    }
    require(input.eof() && !input.bad(), "No se pudo leer el vector");
    require(point.size() == d, "El vector debe tener " + to_string(d) + " coordenadas");
    return point;
}

class queries_t {
    options_t const& options;
    size_t const d;
    index_t index;
    us::ivf_progressive_search_config_t search_config;

  public:
    explicit queries_t(options_t const& opts) : options(opts), d(opts.dataset == "sift" ? 128 : 960) {
        bool const ivf = options.method != "hnsw";
        // flat consulta las mismas listas del archivo ivf con distancias sobre los originales
        auto const path = options.index_dir + '/' + options.dataset + (ivf ? "-ivf.usearch" : "-hnsw.usearch");
        us::index_dense_config_t config(16, 128, 256);
        config.backend = ivf ? us::index_dense_backend_t::ivf_rabitq_k : us::index_dense_backend_t::hnsw_k;
        config.nlist = nlist;
        config.rotation = us::ivf_rotation_t::fwht_k;
        config.enable_key_lookups = !ivf;
        auto created = index_t::make({d, us::metric_kind_t::l2sq_k, us::scalar_kind_t::f32_k}, config,
                                     us::default_free_value<index_t::key_t>(), {0, 1});
        check(created, "Reserva del indice");
        index = move(created.index);

        auto const start = clock_t::now();
        check(index.load(path.c_str()), "Carga del indice");
        require(index.size() == base_rows && index.dimensions() == d &&
                    index.metric_kind() == us::metric_kind_t::l2sq_k && index.scalar_kind() == us::scalar_kind_t::f32_k &&
                    index.config().backend == config.backend,
                "Indice incompatible con el dataset: " + path);
        require(ivf ? index.config().nlist == nlist && index.config().rotation == config.rotation : index.connectivity() == 16,
                "Configuracion de indice incompatible: " + path);
        if (ivf)
            check(index.finalize_ivf(), "Preparacion de listas IVF");
        else
            index.change_expansion_search(256);
        auto const load_ms = chrono::duration<double, milli>(clock_t::now() - start).count();

        cout << "Dataset: " << options.dataset << " (d=" << d << ")\n"
             << "Indice: " << path << '\n'
             << "Metodo: " << options.method << " | k=" << options.k;
        if (options.method == "hnsw")
            cout << " | M=" << index.connectivity() << " efSearch=" << index.expansion_search();
        else if (options.method == "ivf-flat")
            cout << " | nlist=" << nlist << " nprobe=" << options.nprobe;
        else {
            cout << " | " << options.mode << " FWHT nlist=" << nlist;
            if (options.mode == "exacto") {
                search_config.mode = us::ivf_progressive_mode_t::exact_k;
                search_config.init_nprobe = 8;
                search_config.init_rerank_k = 300;
                cout << " epsilon_0=1 arranque=8/300 LUT double";
            } else {
                search_config.mode = us::ivf_progressive_mode_t::adaptive_k;
                search_config.nprobe_max = options.nprobe;
                search_config.z = 3.0;
                search_config.quantize_query = false;
                cout << " nprobe=" << options.nprobe << " z=3 LUT float";
            }
        }
        cout << '\n' << fixed << setprecision(3) << "Tiempo de carga (ms): " << load_ms << '\n';
    }

    void by_id(size_t id) const {
        annbin::matrix_t<float> tests(options.data_dir + "/test.bin", 1);
        require(tests.cols() == d, "Dimension incorrecta en test.bin");
        auto const point = tests.read(id, 1);
        annbin::matrix_t<int32_t> neighbors(options.data_dir + "/neighbors.bin", 3, true);
        vector<int32_t> reference;
        if (neighbors.rows()) {
            require(neighbors.rows() == tests.rows(), "Cantidad de filas incorrecta en neighbors.bin");
            reference = neighbors.read(id, 1);
        }
        cout << "Consulta: id " << id << '\n';
        search(point, reference);
    }

    void by_vector(istream& input) const { search(read_vector(input, d), {}); }

  private:
    void search(vector<float> const& point, vector<int32_t> const& reference) const {
        require(all_of(point.begin(), point.end(), [](float x) { return isfinite(x); }), "El vector debe ser finito");
        vector<index_t::key_t> ids(options.k);
        vector<float> distances(options.k);
        auto const start = clock_t::now();
        auto result = options.method == "ivf-flat" ? index.search_ivf_flat(point.data(), options.k, options.nprobe, 0)
                    : options.method == "hnsw" ? index.search(point.data(), options.k, 0)
                                                : index.search(point.data(), options.k, search_config, 0);
        check(result, "Busqueda");
        size_t const count = result.dump_to(ids.data(), distances.data(), options.k);
        auto const query_ms = chrono::duration<double, milli>(clock_t::now() - start).count();
        cout << fixed << setprecision(3) << "Tiempo de consulta (ms): " << query_ms << '\n';
        cout << "Rank | Vector ID | Distancia L2^2 | Distancia L2\n" << setprecision(6);
        for (size_t i = 0; i != count; ++i)
            cout << setw(4) << i + 1 << " | " << setw(9) << ids[i] << " | " << setw(14) << distances[i]
                 << " | " << setw(12) << sqrt(double(distances[i])) << '\n';
        if (reference.empty())
            return;
        cout << "Recall@" << options.k << ": ";
        if (options.k > reference.size()) {
            cout << "N/D (neighbors.bin contiene " << reference.size() << " vecinos por consulta)\n";
            return;
        }
        unordered_set<index_t::key_t> expected;
        for (size_t i = 0; i != options.k; ++i) {
            require(reference[i] >= 0 && size_t(reference[i]) < base_rows, "ID fuera de rango en neighbors.bin");
            expected.insert(reference[i]);
        }
        size_t hits = 0;
        for (size_t i = 0; i != count; ++i)
            hits += expected.erase(ids[i]);
        cout << setprecision(6) << double(hits) / options.k << " (" << hits << '/' << options.k << ")\n";
    }
};

void interactive(queries_t const& queries) {
    cout << "Comandos: id <idx>, vec <x0 x1 ...>, salir o exit\n";
    string line;
    while (cout << "> " && getline(cin, line)) {
        istringstream input(line);
        string command;
        if (!(input >> command))
            continue;
        if (command == "salir" || command == "exit")
            return;
        try {
            if (command == "id") {
                string id, extra;
                require(bool(input >> id) && !(input >> extra), "Uso: id <idx>");
                queries.by_id(count_arg(id, 0, (numeric_limits<size_t>::max)(), "id"));
            } else if (command == "vec")
                queries.by_vector(input);
            else
                cout << "Comando desconocido: " << command << '\n';
        } catch (exception const& error) {
            cerr << error.what() << '\n';
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && string(argv[1]) == "--help") {
            cout << usage << '\n';
            return 0;
        }
        auto const options = parse(argc, argv);
        queries_t queries(options);
        if (options.interactive)
            interactive(queries);
        else if (options.by_id)
            queries.by_id(options.query_id);
        else {
            ifstream file(options.vector_file);
            require(bool(file), "No se pudo abrir " + options.vector_file);
            queries.by_vector(file);
        }
        return 0;
    } catch (exception const& error) {
        cerr << error.what() << '\n' << usage << '\n';
        return 1;
    }
}
