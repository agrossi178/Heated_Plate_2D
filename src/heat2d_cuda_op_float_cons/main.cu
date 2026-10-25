/*
 * Heat2D - Optimised NVIDIA CUDA FP32 Implementation
 *
 * DESCRIPTION:
 * Optimised GPU heat diffusion solver using CUDA Graphs,
 * precomputed diffusion coefficients, and FP32 arithmetic.
 * Reduces repeated kernel-launch overhead and arithmetic
 * operations compared with the baseline CUDA implementation.
 *
 * HARDWARE / SOFTWARE REQUIREMENTS:
 * - Windows 10/11, x64 system
 * - NVIDIA CUDA-compatible GPU with CUDA Graph support
 * - NVIDIA CUDA Toolkit with NVCC compiler
 * - Visual Studio 2022 C++ build tools
 * - C++17 support
 *
 * BENCHMARK HARDWARE:
 * NVIDIA GeForce RTX 4070 Laptop GPU
 * CUDA compute capability 8.9 (sm_89)
 *
 * BUILD (VS 2022 x64 Developer PowerShell):
 * nvcc -O3 -std=c++17 -arch=sm_89 heat2d_cuda_graphs_float.cu -o heat2d_cuda_op_float_cons.exe
 *
 * RUN:
 * .\heat2d_cuda_op_float_cons.exe [nx] [ny] --no-visual
 *
 * EXAMPLES:
 * .\heat2d_cuda_op_float_cons.exe 30 30 --no-visual
 * .\heat2d_cuda_op_float_cons.exe 200 200 --no-visual
 * .\heat2d_cuda_op_float_cons.exe 600 600 --no-visual
 * .\heat2d_cuda_op_float_cons.exe 800 800 --no-visual
 *
 * REALISTIC BENCHMARK DATASETS:
 * 30x30, 100x100, 200x200, 400x400, 600x600, 800x800
 *
 * NUMERICAL PRECISION:
 * FP32 - 32-bit single-precision floating point
 *
 * NOTES:
 * CUDA Graphs reduce repeated launch overhead.
 * FP32 reduces temperature storage to 4 bytes per value.
 * Numerical results may differ slightly from the FP64 reference.
 * No Matplot++ dependency; --no-visual is accepted but ignored.
 */

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static void cuda_check(cudaError_t result, const char* operation)
{
    if (result != cudaSuccess)
    {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(result));
    }
}

static std::size_t idx(std::size_t i, std::size_t j, std::size_t nx)
{
    return j * nx + i;
}

// Each interior cell is updated by one CUDA thread.
// Both temperature buffers start with identical fixed boundaries.
// The center value is logged BEFORE updating.
__global__ void heat_step(
    const float* T,
    float* T_new,
    float* center_log,
    const std::size_t* d_step_base,
    std::size_t local_step,
    int nx,
    int ny,
    float cx,
    float cy)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1)
    {
        const std::size_t k = static_cast<std::size_t>(j) * nx + i;

        if (i == nx / 2 && j == ny / 2)
        {
            center_log[*d_step_base + local_step] = T[k];
        }

        const float Txx =
            T[k + 1] - 2.0f * T[k] + T[k - 1];
        const float Tyy =
            T[k + nx] - 2.0f * T[k] + T[k - nx];

        T_new[k] = T[k] + cx * Txx + cy * Tyy;
    }
}

__global__ void advance_step_base(
    std::size_t* d_step_base,
    std::size_t amount)
{
    *d_step_base += amount;
}

static void write_grid_csv(const std::string& filename, const std::vector<float>& T, std::size_t nx, std::size_t ny)
{
    std::ofstream out(filename);
    if (!out) throw std::runtime_error("Cannot write " + filename);
    out << std::setprecision(9);
    for (std::size_t j = 0; j < ny; ++j)
    {
        for (std::size_t i = 0; i < nx; ++i)
        {
            if (i != 0) out << ',';
            out << T[idx(i, j, nx)];
        }
        out << '\n';
    }
}

static void write_csv_two_columns(const std::string& filename, const std::vector<float>& center_log, float dt)
{
    std::ofstream out(filename);
    if (!out) throw std::runtime_error("Cannot write " + filename);
    out << "t,T_center\n";
    float t = 0.0f;
    for (float value : center_log)
    {
        out << t << ',' << value << '\n';
        t += dt; // Same accumulated time progression as the CPU version.
    }
}

int main(int argc, char** argv)
{
    float* d_T = nullptr;
    float* d_T_new = nullptr;
    float* d_center_log = nullptr;
    cudaEvent_t start_event = nullptr;
    cudaEvent_t stop_event = nullptr;

    std::size_t* d_step_base = nullptr;

    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    try
    {
        std::size_t nx = 81, ny = 81;
        int dimension_count = 0;
        for (int a = 1; a < argc; ++a)
        {
            const std::string argument(argv[a]);
            if (argument == "--no-visual") continue;
            if (dimension_count >= 2 || argument.empty() || argument[0] == '-')
                throw std::invalid_argument("Usage: heat2d_cuda.exe [nx ny] [--no-visual]");

            std::size_t consumed = 0;
            const unsigned long long value = std::stoull(argument, &consumed);
            if (consumed != argument.size() || value < 3 || value > 10000)
                throw std::invalid_argument("Grid dimensions must be between 3 and 10000");
            if (dimension_count == 0) nx = static_cast<std::size_t>(value);
            else ny = static_cast<std::size_t>(value);
            ++dimension_count;
        }
        if (dimension_count == 1)
            throw std::invalid_argument("Both grid dimensions are required");

        const float alpha = 1.0f;
        const float Lx = 1.0f, Ly = 1.0f;
        const float dx = Lx / (nx - 1);
        const float dy = Ly / (ny - 1);
        const float dt_stable = 1.0f /
            (2.0f * alpha * (1.0f / (dx * dx) + 1.0f / (dy * dy)));
        const float dt = 0.80f * dt_stable;
        const float t_end = 0.20f;
        const float cx = alpha * dt / (dx * dx);
        const float cy = alpha * dt / (dy * dy);
        const std::size_t nsteps = static_cast<std::size_t>(std::ceil(t_end / dt));

        const std::size_t cells = nx * ny;
        const std::size_t bytes = cells * sizeof(float);
        std::vector<float> T(cells, 0.0f);
        for (std::size_t j = 0; j < ny; ++j)
        {
            T[idx(0, j, nx)] = 100.0f;
            T[idx(nx - 1, j, nx)] = 0.0f;
        }
        for (std::size_t i = 0; i < nx; ++i)
        {
            T[idx(i, 0, nx)] = 0.0f;
            T[idx(i, ny - 1, nx)] = 0.0f;
        }

        std::vector<float> center_log(nsteps);
        const auto total_start = std::chrono::steady_clock::now();

        cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_T), bytes), "cudaMalloc T");
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_T_new), bytes), "cudaMalloc T_new");
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_center_log),
                              nsteps * sizeof(float)), "cudaMalloc center log");

        cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_step_base), sizeof(std::size_t)), "Allocate timestep counter");
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "Create CUDA stream");
        cuda_check(cudaMemsetAsync(d_step_base, 0, sizeof(std::size_t), stream), "Initialise timestep counter");
        cuda_check(cudaStreamSynchronize(stream), "Wait for counter initialisation");

        cuda_check(cudaMemcpy(d_T, T.data(), bytes, cudaMemcpyHostToDevice), "Upload T");
        cuda_check(cudaMemcpy(d_T_new, T.data(), bytes, cudaMemcpyHostToDevice),
                   "Upload T_new (fixed boundaries)");
        cuda_check(cudaEventCreate(&start_event), "Create start event");
        cuda_check(cudaEventCreate(&stop_event), "Create stop event");

        const dim3 block(8, 8);
        const dim3 grid(static_cast<unsigned>((nx + block.x - 1) / block.x),
                        static_cast<unsigned>((ny + block.y - 1) / block.y));

        const std::size_t batch_steps = 100;

        const std::size_t full_batches = nsteps / batch_steps;
        const std::size_t remaining_steps = nsteps % batch_steps;

        // Ensure the initial temperature data is ready.
        cuda_check(cudaDeviceSynchronize(), "Initialise GPU data");

        // Create the graph only when at least one full batch exists.
        if (full_batches > 0)
        {
            cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "Begin graph capture");

        // Record 100 consecutive timesteps.
            for (std::size_t local_step = 0; local_step < batch_steps; ++local_step)
            {
                heat_step<<<grid, block, 0, stream>>>(d_T, d_T_new, d_center_log, d_step_base, local_step, static_cast<int>(nx), static_cast<int>(ny),
            cx, cy);
                std::swap(d_T, d_T_new);
            }

            // After the batch, advance the global timestep counter.
            advance_step_base<<<1, 1, 0, stream>>>(d_step_base, batch_steps);

            cuda_check(cudaStreamEndCapture(stream, &graph), "End graph capture");

            cuda_check(cudaGetLastError(), "Capture kernel launches");

            // Prepare the captured graph for repeated execution.
            cuda_check(cudaGraphInstantiate(&graph_exec, graph, 0), "Instantiate CUDA graph");
        }

        const auto kernel_wall_start = std::chrono::steady_clock::now();

        cuda_check(cudaEventRecord(start_event, stream), "Record start event");
        // Execute the captured batch repeatedly.
        for (std::size_t batch = 0; batch < full_batches; ++batch)
        {
            cuda_check(cudaGraphLaunch(graph_exec, stream), "Launch CUDA graph");
        }

        // Process timesteps that don't fit into a full graph batch.
        for (std::size_t local_step = 0; local_step < remaining_steps; ++local_step)
        {
            heat_step<<<grid, block, 0, stream>>>(d_T, d_T_new, d_center_log, d_step_base, local_step,
                static_cast<int>(nx), static_cast<int>(ny), cx, cy);
            std::swap(d_T, d_T_new);
        }

        cuda_check(cudaGetLastError(), "CUDA graph or kernel launch");

        cuda_check(cudaEventRecord(stop_event, stream), "Record stop event");

        cuda_check(cudaEventSynchronize(stop_event), "Wait for GPU completion");

        const auto kernel_wall_end = std::chrono::steady_clock::now();

        float stream_ms = 0.0f;
        cuda_check(cudaEventElapsedTime(&stream_ms, start_event, stop_event),
                   "Measure CUDA event elapsed time");
        cuda_check(cudaMemcpy(T.data(), d_T, bytes, cudaMemcpyDeviceToHost),
                   "Download final temperature");
        cuda_check(cudaMemcpy(center_log.data(), d_center_log,
                              nsteps * sizeof(float), cudaMemcpyDeviceToHost),
                   "Download center log");
        const auto total_end = std::chrono::steady_clock::now();

        const std::string out_dir = "output/heat2d_cuda_graphs_float_constants";
        std::filesystem::create_directories(out_dir);
        write_grid_csv(out_dir + "/final_temperature.csv", T, nx, ny);
        write_csv_two_columns(out_dir + "/heat2d_log.csv", center_log, dt);

        const double kernel_wall_seconds =
            std::chrono::duration<double>(kernel_wall_end - kernel_wall_start).count();
        const double total_seconds =
            std::chrono::duration<double>(total_end - total_start).count();
        std::cout << "\n========== Heat2D CUDA Benchmark ==========\n";
        std::cout << "Grid dimensions: " << nx << " x " << ny << '\n';
        std::cout << "Total grid cells: " << cells << '\n';
        std::cout << "Time steps: " << nsteps << '\n';
        std::cout << "Time step size: " << dt << '\n';
        std::cout << "Simulation end time: " << t_end << '\n';
        std::cout << std::fixed << std::setprecision(6);
        std::cout << "GPU kernel-loop wall time: " << kernel_wall_seconds << " seconds\n";
        std::cout << "GPU stream elapsed time: " << stream_ms / 1000.0f << " seconds\n";
        std::cout << "GPU solver total (allocation + transfers + kernels): "
                  << total_seconds << " seconds\n";
        std::cout << "CSV output: " << out_dir << '\n';
        std::cout << "===========================================\n";

        if (graph_exec) cudaGraphExecDestroy(graph_exec);
        if (graph) cudaGraphDestroy(graph);
        if (stream) cudaStreamDestroy(stream);
        cudaEventDestroy(start_event);
        cudaEventDestroy(stop_event);
        if (d_step_base) cudaFree(d_step_base);
        cudaFree(d_center_log);
        cudaFree(d_T_new);
        cudaFree(d_T);
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "Heat2D CUDA error: " << e.what() << '\n';
        if (start_event) cudaEventDestroy(start_event);
        if (stop_event) cudaEventDestroy(stop_event);
        if (d_center_log) cudaFree(d_center_log);
        if (d_T_new) cudaFree(d_T_new);
        if (d_T) cudaFree(d_T);
        if (graph_exec) cudaGraphExecDestroy(graph_exec);
        if (graph) cudaGraphDestroy(graph);
        if (stream) cudaStreamDestroy(stream);
        if (d_step_base) cudaFree(d_step_base);
        return 1;
    }
}
