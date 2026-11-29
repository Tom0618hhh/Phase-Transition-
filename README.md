# Code for partially trainable neural network experiments

## Paper

Preprint: [Phase Transition from Random Features to Fully Trainable Networks](https://arxiv.org/abs/2610.31663)

This repository contains the Python code for the numerical experiments in our paper on partially trainable feed-forward neural networks. It includes the target functions and data generation, initialization, network construction, training, per-run output, and built-in exploratory plots. The scripts generate their own datasets. Large training outputs are generated when the experiments are run and are not included in this source archive.

## Files

| File | Experiment |
| --- | --- |
| `Target1_Depth_Variation_2026_10_18.py` | Depth sweep for \(f_1(x)=x\sin x+\exp(-x^2/10)\) on \([-4,4]\). |
| `Target1_Width_Variation_2026_10_18.py` | Width sweep for \(f_1\). |
| `Target2_Depth_Variation_2026_10_18.py` | Depth sweep for \(f_2(x)=\sin(5x)+0.5\cos(9x)+0.35\sin(13x-0.7)+0.2\cos(17x+0.4)+0.1\sin(21x)\) on \([-2\pi,2\pi]\). |
| `Target2_Width_Variation_2026_10_18.py` | Width sweep for \(f_2\). |
| `Target3_Depth_Variation_2026_10_18.py` | Depth sweep for \(f_3(x,y)=\sin(\pi x)\cos(\pi y)+\exp(-x^2-y^2)\) on \([-2,2]^2\). |
| `Target3_Width_Variation_2026_10_18.py` | Width sweep for \(f_3\). |
| `Spherical_Two_Layer_Network_Tau_Testing_11_29.py` | Spherical biased-ReLU experiment with varying initialization scale \(\tau\), including its data generator and analysis. |

The standalone scripts used for the final paper figures are not included in this repository. The experiment scripts provide the per-run measurements needed to recalculate the plotted quantities. The spherical experiment also generates its own summary tables and plots.

## Requirements

- Python 3 with `numpy`, `torch`, and `matplotlib`.
- A CUDA-capable GPU for the six depth and width training scripts. Their entry points check for CUDA. The spherical script also supports a small CPU smoke test.
- Sufficient time, storage, and GPU memory for the selected sweep. The default depth and width sweeps use 21 repetitions, several activation functions, and 12,000 optimizer steps per configuration.

Install the Python packages in an environment suitable for your GPU and PyTorch installation. The spherical script can generate its built-in plots without LaTeX.

## Run the experiments

From the directory containing the scripts, for example:

```bash
python Target1_Depth_Variation_2026_10_18.py
python Target1_Width_Variation_2026_10_18.py
python Spherical_Two_Layer_Network_Tau_Testing_11_29.py --smoke-test
```

Run the other target scripts by replacing `Target1` with `Target2` or `Target3`. Each depth and width script has an editable `CONFIG` dictionary near the top. The depth sweep uses width 64 and hidden-layer counts 1, 2, 3, 4, 6, 8, 10, 12, and 14. The width sweep uses five hidden layers and widths 32, 64, 128, and 256. All six scripts contain the data-generation function for their own target and train ReLU, GELU, and tanh configurations. Their `CONFIG` values define the trainable-neuron grid, seeds, optimizer, repetitions, and output options. The dataset and configuration are saved in the resulting run directory.

The spherical experiment's *total* depth is 2, meaning one hidden layer and an output layer. Its current top-level `CONFIG` specifies dimension 5, width 64, 21 repetitions, 12,000 full-batch Adam updates, and \(\tau\in\{1.2,7,7.5,8\}\). **This active \(\tau\) list is a supplementary batch**, not the full \(\tau\) grid of the study. The earlier grid is preserved immediately below it as a commented `tau_list`, with values \(1,1.5,2,2.5,3,3.5,4,5,8,9,10\). To reproduce the entire grid, run the relevant batches and retain their outputs. Set the top-level `CONFIG` or pass `--tau-list` for a new run. To run the currently active supplementary batch.
## Results and figure calculations

The depth and width runs create timestamped directories. Useful outputs include `dataset_reference.npz`, `experiment_metadata.json`, `experiment_summary.txt`, and `experiment_results.json`. The width runs also write `all_results.pkl`. The raw per-run rows contain `activation`, `actual_P`, `best_loss`, `seed`, and the architecture settings needed to group runs. The training scripts also generate aggregate summaries and exploratory figures. The final paper curves use the per-run results with the calculation below.

For each repeat \(r\) and proportion \(P\), let \(E_r(P)\) be that run's best training MSE within the training budget. For each target, activation, and architecture, first average the *log losses across repeats*, then calculate the normalized gain from those geometric means:

$$
\mathcal{E}(P)=\exp\left(\frac{1}{R}\sum_{r=1}^R\log \mathcal{E}_r(P)\right),\qquad
G(P)=\frac{\mathcal{E}(0)-\mathcal{E}(P)}{\mathcal{E}(0)-\mathcal{E}(1)}.
$$

Use the actual \(P\) values saved in each run and include both \(P=0\) and \(P=1\) for the same architecture. The spherical run stores per-task JSON files under `PATH_TO_RUN_DIR/mixed_2_4_leverage_width_064/raw_task_results/` and exports per-run `experiment_results.json` in that scenario directory. Group by \(\tau\), trainable count, and repeat to calculate the same geometric-mean training gain. Resample entire repeat IDs, shared across \(P\) and \(\tau\), to obtain the pointwise bootstrap intervals used for the numerical comparison. The 90% threshold is the first measured \(P\) for which \(G(P)\geq 0.9\).

## Reproducibility notes

`P` denotes the fraction of trainable hidden neurons. The output layer is trainable in the experiments. Hidden-layer counts in the depth and width scripts exclude the output layer; the spherical runner's `depths` value includes it. Initializations are shared across relevant \(P\) settings within a repetition, as implemented in each script.

The repository provides code to regenerate datasets and outputs. Full training logs and checkpoints can be large and are not bundled with this source archive. Rerun the experiments to produce the per-run summaries required to audit the reported figures. Numerical results may vary slightly with the PyTorch/CUDA environment and hardware.
