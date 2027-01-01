
<h1 align="center" style="margin-bottom: 0.2em;">Heat2D — Heat diffusion across a heated plate</h1>

What happens when one edge of a plate is held at 100 °C while the other three remain at 0 °C? Heat2D simulates how heat spreads from the left edge towards the centre of the plate and tracks how the temperature changes over time.

The starting point for this project was the sequential C++17 solver from Mohammadijoo’s ODE_PDE_Solvers repository. For QUT’s CAB401 High Performance and Parallel Computing unit, I extended the solver with OpenMP and CUDA to investigate how grid size affects performance on the CPU and GPU.
In the original simulation the model assumes that heat travels equally well in all directions and that there are no heat sources inside the plate. The two-dimensional heat equation describes how the temperature $T$ changes at each point over time, where $\alpha$ is the plate’s thermal diffusivity.

The solver divides the plate into a uniform grid and uses the Forward Time, Centred Space (FTCS) method. At each time step, it calculates a new temperature for every interior point using its current temperature and those of its four immediate neighbours. The edge temperatures stay fixed throughout the simulation.

The solver writes the new temperatures to a second grid so that every calculation uses values from the same instant. Once the entire grid is complete, the two grids swap roles. This specification allows room for parallelization.

Because each update reads only from the previous grid, all interior points can be calculated in parallel. Each time step still needs to finish before the next one begins.
- OpenMP (CPU) — I divided the grid updates among multiple CPU threads and tested how thread count affected execution time.
- CUDA (GPU) — I assigned one GPU thread to each interior point. I then used CUDA Graphs to reduce the overhead of repeated kernel launches and compared single-precision (FP32) and double-precision (FP64) calculations.
The optimised FP32 CUDA version recorded the shortest execution times. The performance gap widened as the grid grew.

My [CAB401_Parallelisation_Project_Report.pdf](https://github.com/user-attachments/files/37067601/CAB401_Parallelisation_Project_Report.pdf) covers the implementation, benchmarks and numerical accuracy checks against the sequential solver. Some sections may be limited as I was struggling to meet the word count requirements of QUT and had to remove information. My final score for this report was 38/50.

**Note:** All project files were uploaded to this repository together for assessment submission purposes. As such, the commit history does not accurately reflect the project's development timeline or workflow.
