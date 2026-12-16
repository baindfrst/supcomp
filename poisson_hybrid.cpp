#include <fstream>
#include <unistd.h>
#include <sched.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <mpi.h>
#include <omp.h>

using namespace std;

// Сама сетка разбиения, кефы для формул, и массивы для решений

struct Grid {
    int x_size, y_size, threads;
    int x_blocks = 1, y_blocks = 1;
    int rank, local_x, local_y, first_x, first_y; // Размер и начало своего блока
    int left, right, down, up; // Соседи в MPI-сетке
    MPI_Comm comm = MPI_COMM_NULL; // Декартов коммуникатор
    double x_step, y_step, x_coef, y_coef, q_outbound;

    vector<double> diagonal, right_side, solution, residual;
    vector<double> preconditioned_residual, direction, matrix_direction;

    Grid(int x_count, int y_count, int thread_count): x_size(x_count), y_size(y_count), threads(thread_count) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank); // Номер процесса

        x_step = 8.0 / x_size;
        y_step = 5.0 / y_size;

        x_coef = 1.0 / (x_step * x_step);
        y_coef = 1.0 / (y_step * y_step);

        double epsilon = pow(max(x_step, y_step), 2);
        q_outbound = 1.0 / (epsilon * epsilon);

        double best_ratio = numeric_limits<double>::infinity();

        for (int blocks_x = 1; blocks_x <= threads; blocks_x++) {
            if (threads % blocks_x != 0) continue;

            int blocks_y = threads / blocks_x;

            int smallest_x = x_size / blocks_x + 1;
            int largest_x = (x_size + blocks_x - 1) / blocks_x + 1;
            int smallest_y = y_size / blocks_y + 1;
            int largest_y = (y_size + blocks_y - 1) / blocks_y + 1;
            if (x_size - 1 < blocks_x || y_size - 1 < blocks_y) continue;

            if (largest_x > 2 * smallest_y || largest_y > 2 * smallest_x) continue;

            double block_ratio = double(x_size - 1) / blocks_x / (double(y_size - 1) / blocks_y);
            double ratio_error = abs(log(block_ratio));

            if (ratio_error < best_ratio) {
                best_ratio = ratio_error;
                x_blocks = blocks_x;
                y_blocks = blocks_y;
            }
        }

        if (!isfinite(best_ratio)) {
            throw runtime_error("Grid creation error");
        }

        // Создаем двумерную сетку MPI-процессов.
        int dims[2] = {x_blocks, y_blocks};
        int periods[2] = {0, 0};
        MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &comm);
        if (comm == MPI_COMM_NULL) throw runtime_error("MPI_Cart_create failed");
        MPI_Comm_rank(comm, &rank);

        int coords[2];
        MPI_Cart_coords(comm, rank, 2, coords);
        first_x = 1 + coords[0] * (x_size - 1) / x_blocks;
        first_y = 1 + coords[1] * (y_size - 1) / y_blocks;
        local_x = 1 + (coords[0] + 1) * (x_size - 1) / x_blocks - first_x;
        local_y = 1 + (coords[1] + 1) * (y_size - 1) / y_blocks - first_y;

        // Находим соседей для обмена граничными узлами.
        MPI_Cart_shift(comm, 0, 1, &left, &right);
        MPI_Cart_shift(comm, 1, 1, &down, &up);

        int total_nodes = (local_x + 2) * (local_y + 2); // Свой блок и halo по краям
        diagonal.resize(total_nodes);
        right_side.resize(total_nodes);
        solution.resize(total_nodes);
        residual.resize(total_nodes);
        preconditioned_residual.resize(total_nodes);
        direction.resize(total_nodes);
        matrix_direction.resize(total_nodes);
    }

    int index(int x_index, int y_index) const {
        return y_index * (local_x + 2) + x_index; // Индекс внутри локального блока
    }
};
// Блок с узлами
struct Block {
    int x_begin, x_end, y_begin, y_end;
};

Block get_block(const Grid& grid, int block_number) {
    int coords[2];
    MPI_Cart_coords(grid.comm, block_number, 2, coords); // Координаты блока в MPI-сетке
    int block_x = coords[0];
    int block_y = coords[1];

    return {
        1 + block_x * (grid.x_size - 1) / grid.x_blocks,
        1 + (block_x + 1) * (grid.x_size - 1) / grid.x_blocks,
        1 + block_y * (grid.y_size - 1) / grid.y_blocks,
        1 + (block_y + 1) * (grid.y_size - 1) / grid.y_blocks
    };
}

bool inside_trape(double x, double y) {
    return y >= 0.0 && y <= 3.0 && x >= -3.0 + y / 3.0 && x <= 3.0 - y / 3.0;
}
// длинна отрезка бока трапеции внутри блока
double intersection_width(double height, double cell_left, double cell_right) {
    double trape_left = -3.0 + height / 3.0;
    double trape_right = 3.0 - height / 3.0;

    return max(0.0, min(cell_right, trape_right) - max(cell_left, trape_left));
}

double intersection_area(double x, double y, double x_step, double y_step) {
    double cell_left = x - x_step / 2.0;
    double cell_right = x + x_step / 2.0;

    double bottom = max(0.0, y - y_step / 2.0);
    double top = min(3.0, y + y_step / 2.0);

    if (bottom >= top) return 0.0;

    array<double, 6> heights = {
        bottom,
        top,
        3.0 * (cell_left + 3.0),
        3.0 * (cell_right + 3.0),
        3.0 * (3.0 - cell_left),
        3.0 * (3.0 - cell_right)};

    sort(heights.begin(), heights.end());

    double area = 0.0;

    for (int part = 0; part < 5; part++) {
        double lower_height = max(bottom, heights[part]);
        double upper_height = min(top, heights[part + 1]);

        if (lower_height >= upper_height) continue;

        double lower_width = intersection_width(lower_height, cell_left, cell_right);
        double upper_width = intersection_width(upper_height, cell_left, cell_right);

        area += (lower_width + upper_width) * (upper_height - lower_height) / 2.0;
    }

    return max(0.0, min(x_step * y_step, area));
}
// Готовим сисему уравнений 
double prepare_system(Grid& grid) {
    double total_area = 0.0;

    #pragma omp parallel for reduction(+:total_area) schedule(static)
    for (int y_index = 1; y_index <= grid.local_y; y_index++) {
        for (int x_index = 1; x_index <= grid.local_x; x_index++) {
            int node = grid.index(x_index, y_index);
            int global_x = grid.first_x + x_index - 1; // Локальный индекс -> глобальный
            int global_y = grid.first_y + y_index - 1;

            double x = -4.0 + global_x * grid.x_step;
            double y = -1.0 + global_y * grid.y_step;

            double cell_inside_area = intersection_area(x, y, grid.x_step, grid.y_step);
            double inside_part = cell_inside_area / (grid.x_step * grid.y_step);
            double potential = (1.0 - inside_part) * grid.q_outbound;

            grid.diagonal[node] = 2.0 * grid.x_coef + 2.0 * grid.y_coef + potential;
            grid.right_side[node] = inside_part + potential * sin(x + y);

            if (global_x == 1) {
                grid.right_side[node] += grid.x_coef * sin(-4.0 + y);
            }
            if (global_x == grid.x_size - 1) {
                grid.right_side[node] += grid.x_coef * sin(4.0 + y);
            }
            if (global_y == 1) {
                grid.right_side[node] += grid.y_coef * sin(x - 1.0);
            }
            if (global_y == grid.y_size - 1) {
                grid.right_side[node] += grid.y_coef * sin(x + 4.0);
            }
            total_area += cell_inside_area;
        }
    }

    double global_area = 0.0;
    MPI_Allreduce(&total_area, &global_area, 1, MPI_DOUBLE, MPI_SUM, grid.comm); // Сумма площадей всех блоков
    return global_area;
}

double scalar_product(const Grid& grid, const vector<double>& first, const vector<double>& second) {
    double product = 0.0;

    for (int y_index = 1; y_index <= grid.local_y; y_index++) {
        for (int x_index = 1; x_index <= grid.local_x; x_index++) {
            int node = grid.index(x_index, y_index);
            product += first[node] * second[node];
        }
    }

    double global_product = 0.0;
    MPI_Allreduce(&product, &global_product, 1, MPI_DOUBLE, MPI_SUM, grid.comm); // Общее скалярное произведение
    return global_product;
}

// Обмен halo-узлами с соседними MPI-процессами.
void exchange_halo(const Grid& grid, vector<double>& input) {
    vector<double> send_left(grid.local_y), send_right(grid.local_y); // Буферы крайних столбцов
    vector<double> recv_left(grid.local_y, 0.0), recv_right(grid.local_y, 0.0);

    for (int y_index = 1; y_index <= grid.local_y; y_index++) {
        send_left[y_index - 1] = input[grid.index(1, y_index)];
        send_right[y_index - 1] = input[grid.index(grid.local_x, y_index)];
    }

    MPI_Sendrecv(send_left.data(), grid.local_y, MPI_DOUBLE, grid.left, 10,
                 recv_right.data(), grid.local_y, MPI_DOUBLE, grid.right, 10,
                 grid.comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(send_right.data(), grid.local_y, MPI_DOUBLE, grid.right, 11,
                 recv_left.data(), grid.local_y, MPI_DOUBLE, grid.left, 11,
                 grid.comm, MPI_STATUS_IGNORE);

    for (int y_index = 1; y_index <= grid.local_y; y_index++) {
        input[grid.index(0, y_index)] = recv_left[y_index - 1];
        input[grid.index(grid.local_x + 1, y_index)] = recv_right[y_index - 1];
    }

    vector<double> send_down(grid.local_x), send_up(grid.local_x); // Буферы крайних строк
    vector<double> recv_down(grid.local_x, 0.0), recv_up(grid.local_x, 0.0);

    for (int x_index = 1; x_index <= grid.local_x; x_index++) {
        send_down[x_index - 1] = input[grid.index(x_index, 1)];
        send_up[x_index - 1] = input[grid.index(x_index, grid.local_y)];
    }

    // Аналогичный обмен нижней и верхней строкой.
    MPI_Sendrecv(send_down.data(), grid.local_x, MPI_DOUBLE, grid.down, 20,
                 recv_up.data(), grid.local_x, MPI_DOUBLE, grid.up, 20,
                 grid.comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(send_up.data(), grid.local_x, MPI_DOUBLE, grid.up, 21,
                 recv_down.data(), grid.local_x, MPI_DOUBLE, grid.down, 21,
                 grid.comm, MPI_STATUS_IGNORE);

    for (int x_index = 1; x_index <= grid.local_x; x_index++) {
        input[grid.index(x_index, 0)] = recv_down[x_index - 1];
        input[grid.index(x_index, grid.local_y + 1)] = recv_up[x_index - 1];
    }
}

void multiply_matrix(const Grid& grid, vector<double>& input, vector<double>& output) {
    exchange_halo(grid, input); // Обновляем соседние значения перед вычислением A*p

    for (int y_index = 1; y_index <= grid.local_y; y_index++) {
        for (int x_index = 1; x_index <= grid.local_x; x_index++) {
            int node = grid.index(x_index, y_index);
            int row_length = grid.local_x + 2;

            output[node] = grid.diagonal[node] * input[node]
                        - grid.x_coef * (input[node - 1] + input[node + 1])
                        - grid.y_coef * (input[node - row_length] + input[node + row_length]);
        }
    }
}
//для мин функционала нужен, J(u) = 1/2(Au, u) - (b, u) = -1/2(b + r, u)
double calculate_functional(const Grid& grid) {
    double sum = 0.0;

    for (int y_index = 1; y_index <= grid.local_y; y_index++) {
        for (int x_index = 1; x_index <= grid.local_x; x_index++) {
            int node = grid.index(x_index, y_index);
            sum += (grid.right_side[node] + grid.residual[node]) * grid.solution[node];
        }
    }

    double global_sum = 0.0;
    MPI_Allreduce(&sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, grid.comm); // Общий функционал
    return -0.5 * grid.x_step * grid.y_step * global_sum;
}

struct SolveResult {
    int iterations, restarts;
    double last_step;
    bool converged;
};

SolveResult solve_system(Grid& grid, int& actual_threads) {
    const double tolerance = 1e-8;
    const int max_iterations = (grid.x_size - 1) * (grid.y_size - 1);
    vector<double> previous_solution(grid.solution.size());

    double residual_product = 0.0;
    double previous_functional = 0.0;
    double last_step = 0.0;
    int iterations = 0, restarts = 0;
    bool converged = false;

    double direction_product = 0.0, step_length = 0.0;
    double step_squares = 0.0, next_residual_product = 0.0, functional_sum = 0.0;
    double current_functional = 0.0, direction_weight = 0.0;
    double restart_residual = 0.0, restart_functional = 0.0;
    bool stop = false, restart = false;

    #pragma omp parallel if(omp_get_max_threads() > 1) shared(actual_threads, residual_product, previous_functional, last_step, iterations, restarts, converged, direction_product, step_length, step_squares, next_residual_product, functional_sum, current_functional, direction_weight, restart_residual, restart_functional, stop, restart)
    {
        #pragma omp master
        actual_threads = omp_get_num_threads();

        // Исходное приближение равно нулю, поэтому J(w_0)=0.
        #pragma omp for reduction(+:residual_product) schedule(static)
        for (int y_index = 1; y_index <= grid.local_y; y_index++) {
            for (int x_index = 1; x_index <= grid.local_x; x_index++) {
                int node = grid.index(x_index, y_index);
                grid.residual[node] = grid.right_side[node];
                grid.preconditioned_residual[node] = grid.residual[node] / grid.diagonal[node];
                grid.direction[node] = grid.preconditioned_residual[node];
                residual_product += grid.residual[node] * grid.preconditioned_residual[node];
            }
        }
        #pragma omp master
        {
            double global_product = 0.0;
            MPI_Allreduce(&residual_product, &global_product, 1, MPI_DOUBLE, MPI_SUM, grid.comm);
            residual_product = global_product;
        }
        #pragma omp barrier

        for (int iteration = 0; iteration < max_iterations; iteration++) {
            #pragma omp master
            {
                direction_product = 0.0;
                exchange_halo(grid, grid.direction);
            }
            #pragma omp barrier

            #pragma omp for schedule(static)
            for (int y_index = 1; y_index <= grid.local_y; y_index++) {
                for (int x_index = 1; x_index <= grid.local_x; x_index++) {
                    int node = grid.index(x_index, y_index);
                    int row_length = grid.local_x + 2;
                    grid.matrix_direction[node] = grid.diagonal[node] * grid.direction[node]
                        - grid.x_coef * (grid.direction[node - 1] + grid.direction[node + 1])
                        - grid.y_coef * (grid.direction[node - row_length] + grid.direction[node + row_length]);
                }
            }

            #pragma omp for reduction(+:direction_product) schedule(static)
            for (int y_index = 1; y_index <= grid.local_y; y_index++) {
                for (int x_index = 1; x_index <= grid.local_x; x_index++) {
                    int node = grid.index(x_index, y_index);
                    direction_product += grid.direction[node] * grid.matrix_direction[node];
                }
            }
            #pragma omp master
            {
                double global_product = 0.0;
                MPI_Allreduce(&direction_product, &global_product, 1, MPI_DOUBLE, MPI_SUM, grid.comm);
                direction_product = global_product;
                if (direction_product <= 0.0 || !isfinite(direction_product) || !isfinite(residual_product)) {
                    stop = true;
                } else {
                    step_length = residual_product / direction_product;
                    if (!isfinite(step_length)) stop = true;
                }
                step_squares = next_residual_product = functional_sum = 0.0;
            }
            #pragma omp barrier
            if (stop) break;

            #pragma omp for reduction(+:step_squares,next_residual_product,functional_sum) schedule(static)
            for (int y_index = 1; y_index <= grid.local_y; y_index++) {
                for (int x_index = 1; x_index <= grid.local_x; x_index++) {
                    int node = grid.index(x_index, y_index);
                    previous_solution[node] = grid.solution[node];
                    double change = step_length * grid.direction[node];
                    grid.solution[node] += change;
                    grid.residual[node] -= step_length * grid.matrix_direction[node];
                    grid.preconditioned_residual[node] = grid.residual[node] / grid.diagonal[node];
                    step_squares += change * change;
                    next_residual_product += grid.residual[node] * grid.preconditioned_residual[node];
                    functional_sum += (grid.right_side[node] + grid.residual[node]) * grid.solution[node];
                }
            }
            #pragma omp master
            {
                double local_sums[3] = {step_squares, next_residual_product, functional_sum};
                double global_sums[3];
                MPI_Allreduce(local_sums, global_sums, 3, MPI_DOUBLE, MPI_SUM, grid.comm);
                step_squares = global_sums[0];
                next_residual_product = global_sums[1];
                functional_sum = global_sums[2];
                iterations = iteration + 1;
                last_step = sqrt(grid.x_step * grid.y_step * step_squares);
                current_functional = -0.5 * grid.x_step * grid.y_step * functional_sum;
                double functional_tolerance = 1024.0 * numeric_limits<double>::epsilon()
                    * max({1.0, abs(previous_functional), abs(current_functional)});
                restart = !isfinite(current_functional) ||
                    current_functional > previous_functional + functional_tolerance;
                restart_residual = restart_functional = 0.0;
            }
            #pragma omp barrier

            if (restart) {
                #pragma omp for schedule(static)
                for (int y_index = 1; y_index <= grid.local_y; y_index++) {
                    for (int x_index = 1; x_index <= grid.local_x; x_index++) {
                        int node = grid.index(x_index, y_index);
                        grid.solution[node] = previous_solution[node];
                    }
                }
                #pragma omp master
                exchange_halo(grid, grid.solution);
                #pragma omp barrier

                #pragma omp for schedule(static)
                for (int y_index = 1; y_index <= grid.local_y; y_index++) {
                    for (int x_index = 1; x_index <= grid.local_x; x_index++) {
                        int node = grid.index(x_index, y_index);
                        int stride = grid.local_x + 2;
                        grid.matrix_direction[node] = grid.diagonal[node] * grid.solution[node]
                            - grid.x_coef * (grid.solution[node-1] + grid.solution[node+1])
                            - grid.y_coef * (grid.solution[node-stride] + grid.solution[node+stride]);
                    }
                }

                #pragma omp for reduction(+:restart_residual,restart_functional) schedule(static)
                for (int y_index = 1; y_index <= grid.local_y; y_index++) {
                    for (int x_index = 1; x_index <= grid.local_x; x_index++) {
                        int node = grid.index(x_index, y_index);
                        grid.residual[node] = grid.right_side[node] - grid.matrix_direction[node];
                        grid.preconditioned_residual[node] = grid.residual[node] / grid.diagonal[node];
                        grid.direction[node] = grid.preconditioned_residual[node];
                        restart_residual += grid.residual[node] * grid.preconditioned_residual[node];
                        restart_functional += (grid.right_side[node] + grid.residual[node]) * grid.solution[node];
                    }
                }
                #pragma omp master
                {
                    double locals[2] = {restart_residual, restart_functional};
                    double globals[2];
                    MPI_Allreduce(locals, globals, 2, MPI_DOUBLE, MPI_SUM, grid.comm);
                    residual_product = globals[0];
                    previous_functional = -0.5 * grid.x_step * grid.y_step * globals[1];
                    restarts++;
                    if (residual_product <= 0.0 || !isfinite(previous_functional)) stop = true;
                }
                #pragma omp barrier
                if (stop) break;
                continue;
            }

            #pragma omp master
            {
                previous_functional = current_functional;
                if (last_step < tolerance) {
                    converged = true;
                    stop = true;
                } else if (next_residual_product <= 0.0 || !isfinite(next_residual_product) || residual_product <= 0.0) {
                    stop = true;
                } else {
                    direction_weight = next_residual_product / residual_product;
                    residual_product = next_residual_product;
                }
            }
            #pragma omp barrier
            if (stop) break;

            #pragma omp for schedule(static)
            for (int y_index = 1; y_index <= grid.local_y; y_index++) {
                for (int x_index = 1; x_index <= grid.local_x; x_index++) {
                    int node = grid.index(x_index, y_index);
                    grid.direction[node] = grid.preconditioned_residual[node]
                        + direction_weight * grid.direction[node];
                }
            }
        }
    }
    return {iterations, restarts, last_step, converged};
}

void save_solution(const Grid& grid, const string& file_name) {
    vector<double> local_values(grid.local_x * grid.local_y);

    #pragma omp parallel for schedule(static)
    for (int y_index = 1; y_index <= grid.local_y; y_index++) {
        for (int x_index = 1; x_index <= grid.local_x; x_index++) {
            local_values[(y_index - 1) * grid.local_x + x_index - 1] =
                grid.solution[grid.index(x_index, y_index)];
        }
    }

    vector<int> counts, offsets;
    vector<double> collected;
    if (grid.rank == 0) {
        counts.resize(grid.threads);
        offsets.resize(grid.threads);
        int total = 0;
        for (int rank = 0; rank < grid.threads; rank++) {
            Block block = get_block(grid, rank);
            counts[rank] = (block.x_end - block.x_begin) * (block.y_end - block.y_begin);
            offsets[rank] = total;
            total += counts[rank];
        }
        collected.resize(total);
    }

    // Передаем локальные блоки процессу 0.
    MPI_Gatherv(local_values.data(), int(local_values.size()), MPI_DOUBLE,
                grid.rank == 0 ? collected.data() : nullptr,
                grid.rank == 0 ? counts.data() : nullptr,
                grid.rank == 0 ? offsets.data() : nullptr,
                MPI_DOUBLE, 0, grid.comm);

    if (grid.rank != 0) return;

    vector<double> solution((grid.x_size + 1) * (grid.y_size + 1));
    for (int rank = 0; rank < grid.threads; rank++) {
        Block block = get_block(grid, rank);
        int width = block.x_end - block.x_begin;

        for (int y_index = block.y_begin; y_index < block.y_end; y_index++) {
            for (int x_index = block.x_begin; x_index < block.x_end; x_index++) {
                solution[y_index * (grid.x_size + 1) + x_index] =
                    collected[offsets[rank] + (y_index - block.y_begin) * width + x_index - block.x_begin];
            }
        }
    }

    ofstream file(file_name);
    if (!file) throw runtime_error("Cannot open CSV");

    file << setprecision(17) << "x,y,u,inside_D\n";

    for (int y_index = 0; y_index <= grid.y_size; y_index++) {
        for (int x_index = 0; x_index <= grid.x_size; x_index++) {
            double x = -4.0 + x_index * grid.x_step;
            double y = -1.0 + y_index * grid.y_step;

            bool boundary = x_index == 0 || x_index == grid.x_size || y_index == 0 || y_index == grid.y_size;

            double value = boundary ? sin(x + y) : solution[y_index * (grid.x_size + 1) + x_index];

            file << x << ',' << y << ',' << value << ',' << inside_trape(x, y) << '\n';
        }
    }
}

void print_resources(int rank) {
    char hostname[256];
    gethostname(hostname, sizeof(hostname));

    std::cerr << "RANK=" << rank
              << " PID=" << getpid()
              << " HOST=" << hostname
              << " CPU=" << sched_getcpu()
              << '\n';

    std::ifstream status("/proc/self/status");
    std::string line;

    while (std::getline(status, line)) {
        if (line.find("Threads:") == 0 ||
            line.find("Cpus_allowed_list:") == 0 ||
            line.find("VmRSS:") == 0) {
            std::cerr << "RANK=" << rank
                      << " " << line << '\n';
        }
    }
}
int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        cerr << "MPI does not support MPI_THREAD_FUNNELED\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int rank = 0, threads = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    print_resources(rank);
    MPI_Comm_size(MPI_COMM_WORLD, &threads);

    int x_size = 80;
    int y_size = 80;
    string output_file;
    int omp_threads = 0;

    try {
        for (int argument = 1; argument < argc; argument++) {
            string option = argv[argument++];
            if (argument >= argc) throw runtime_error("Missing value for " + option);

            if (option == "--m") x_size = stoi(argv[argument]);
            else if (option == "--n") y_size = stoi(argv[argument]);
            else if (option == "--output") output_file = argv[argument];
            else if (option == "--threads") omp_threads = stoi(argv[argument]);
            else throw runtime_error("Unknown arg: " + option);
        }

        if (x_size < 2 || y_size < 2) throw runtime_error("Invalid grid size");
        if (omp_threads < 0) throw runtime_error("Invalid OpenMP thread count");
        omp_set_dynamic(0); // Не менять число OpenMP-потоков автоматически
        if (omp_threads > 0) omp_set_num_threads(omp_threads);

        Grid grid(x_size, y_size, threads);
        double area = prepare_system(grid);

        MPI_Barrier(grid.comm); // Начинаем замер одновременно
        double start_time = MPI_Wtime();

        int actual_threads = 1;
        SolveResult result = solve_system(grid, actual_threads);

        double local_seconds = MPI_Wtime() - start_time;
        double elapsed_seconds = 0.0;
        MPI_Allreduce(&local_seconds, &elapsed_seconds, 1, MPI_DOUBLE, MPI_MAX, grid.comm); // Время медленнейшего процесса

        if (!output_file.empty()) {
            save_solution(grid, output_file);
        }

        bool success = result.converged && abs(area - 15.0) < 1e-7;
        if (grid.rank == 0) {
            cout << setprecision(12)
                 << x_size << ',' << y_size << ',' << threads << ',' << actual_threads << ','
                 << grid.x_blocks << ',' << grid.y_blocks << ','
                 << result.iterations << ',' << elapsed_seconds << ','
                 << result.last_step << ',' << result.restarts << ','
                 << (success ? 1 : 0) << '\n';
        }

        MPI_Comm_free(&grid.comm); // Освобождаем MPI-коммуникатор
        MPI_Finalize();
        return success ? 0 : 2;
    }
    catch (const exception& error) {
        cerr << "MPI rank " << rank << ": " << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
