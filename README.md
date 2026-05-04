# Hardware-Aware Reinforcement Learning for Mixed-Precision Quantization

This repository contains our college project on using reinforcement learning to optimize **layer-wise quantization** for a YOLOv8n-style object detection model intended for **edge robotics deployment**. The project is motivated by a practical question:

**How do we keep object detection accurate enough for a robot to make good decisions, while also keeping inference fast enough and light enough to run on a Jetson-class edge device?**

For battery-powered systems such as the **Nova Spot Micro** running on an **NVIDIA Jetson Orin Nano**, low latency, fast inference, and reduced power draw are not optional extras. They directly affect how responsive the robot is, how hot the system gets, and how long it can run in the real world.

This project explores that problem through **Hardware-Aware Quantization (HAQ)**, using a **PPO-based reinforcement learning agent** to assign `FP32`, `FP16`, or `INT8` precision to each layer of a 60-layer YOLOv8n model.

## Why this project is necessary

Running modern computer vision models on edge hardware is difficult because deployment is shaped by competing constraints:

- `FP32` inference preserves accuracy, but it is heavier, slower, and more power-hungry.
- `INT8` inference is much faster and lighter, but aggressive quantization can reduce detection quality.
- Uniform quantization is easy to apply, but it treats all layers as equally important even though they are not.

That last point is the key motivation for this project.

In YOLOv8n, early layers process high-resolution visual features and are generally more sensitive to quantization error. Later layers are often more tolerant of lower precision. So the real optimization problem is not just "pick one precision for the whole model", but:

**Which layers should stay high precision, and which layers can be compressed safely?**

For 60 layers and 3 precision choices per layer, the full search space is `3^60`, which is too large to solve by manual tuning or brute force. This project uses reinforcement learning as an automated search strategy, while grounding the environment in real hardware measurements so the learned policy reflects physical deployment constraints rather than abstract proxy metrics.

## Project idea in one paragraph

We model mixed-precision assignment as a **Markov Decision Process**. At each step, the agent chooses a precision for one YOLOv8n layer: `FP32`, `FP16`, or `INT8`. The environment tracks cumulative latency and power usage using a lookup table derived from Jetson Orin Nano benchmarks. The PPO agent learns to maximize an accuracy proxy while staying within hardware budgets. The result is a **heterogeneous quantization policy** that keeps more sensitive layers at higher precision and compresses more tolerant layers more aggressively.

## What is hardware-aware quantization?

Hardware-aware quantization means quantizing a model with the **actual target hardware** in mind.

Instead of assuming that lower FLOPs or fewer parameters automatically means faster inference, this project uses **measured latency and active inference power** from the Jetson Orin Nano as the optimization signal. That matters because real hardware behavior depends on things like:

- TensorRT execution characteristics
- memory movement and bandwidth
- thermal and power limits
- non-uniform layer sensitivity to quantization

This is what makes the approach "hardware-aware" rather than just mathematically compressed.

## Hardware baseline used in this project

The RL environment is grounded in measured uniform-precision baselines for the Jetson Orin Nano:

| Model configuration | Latency | Active inference power | Accuracy signal used in project |
| --- | ---: | ---: | ---: |
| All `FP32` | `7.2 ms` | `3.4 W` | `100.0%` proxy |
| All `FP16` | `4.7 ms` | `2.4 W` | `99.8%` proxy |
| All `INT8` | `3.7 ms` | `1.7 W` | `97.8%` proxy |

These hardware measurements are used to build a proportional lookup table across 60 layers, allowing the agent to train quickly without requiring a live Jetson connection for every episode.

## Approach

The project pipeline is organized around four pieces:

1. **Empirical hardware grounding**  
   Uniform `FP32`, `FP16`, and `INT8` measurements from the Jetson Orin Nano are encoded into a per-layer lookup table.

2. **Custom RL environment**  
   A `Gymnasium` environment exposes each YOLOv8n layer as a decision step and tracks running latency, power, and a normalized state representation.

3. **PPO optimization**  
   A `Stable-Baselines3` PPO agent learns which precision to assign at each layer in order to maximize accuracy retention under hardware constraints.

4. **Constraint-aware reward design**  
   The final environment includes a **Hardware Safety Interlock**, which prevents actions that would mathematically guarantee budget violations later in the episode.

## Optimization journey

One of the most useful parts of this project is that it does not only show a final answer; it shows the path to getting there.

The report and notebook compare four environment designs:

- **Attempt 1: Sparse rewards**  
  The agent only received a meaningful signal at the end of the episode, which made credit assignment difficult and prevented stable learning.

- **Attempt 2: Sudden-death penalty**  
  A large terminal penalty for missing the latency target caused boundary panic, pushing the agent toward overly conservative all-INT8 behavior.

- **Attempt 3: Linear penalty**  
  This stabilized training, but exposed an infeasible power constraint that caused premature convergence below the desired latency target.

- **Attempt 4: Hardware Safety Interlock**  
  The final design introduced proactive constraint handling, full-horizon reasoning, and a more effective reward structure, producing the best convergence and the best learned policies.

## Final deployment profiles

The trained agent was evaluated for two realistic operating modes:

- **Balanced model**  
  Target: `5.5 ms` latency, `2.8 W` power budget  
  Intended for slower traversal or tasks where preserving accuracy matters more than pushing frame rate.

- **Performance model**  
  Target: `4.2 ms` latency, `2.15 W` power budget  
  Intended for higher-speed, latency-sensitive operation where reaction time matters more.

## Results

The learned mixed-precision policies outperform simple uniform quantization choices by using different precisions in different parts of the network.

| Configuration | Latency | Active inference power | Accuracy proxy | Interpretation |
| --- | ---: | ---: | ---: | --- |
| All `FP32` | `7.2 ms` | `3.4 W` | `100.0%` | Best raw accuracy, but too slow and power-heavy for stricter edge deployment |
| All `FP16` | `4.7 ms` | `2.4 W` | `99.8%` | Strong baseline, but still a uniform compromise |
| All `INT8` | `3.7 ms` | `1.7 W` | `97.8%` | Fastest and lightest, but sacrifices more accuracy |
| **RL Balanced** | **`5.18 ms`** | **`2.53 W`** | **`99.83%`** | Near-FP32 accuracy with meaningfully reduced hardware cost |
| **RL Performance** | **`4.28 ms`** | **`2.02 W`** | **`98.70%`** | Meets a much tighter deployment profile while preserving more accuracy than aggressive uniform quantization |

Two especially important observations emerge from the learned policies:

- The **Balanced** policy keeps the earliest layers at higher precision and uses `FP16` for the rest, approaching full-precision accuracy without paying the full `FP32` cost.
- The **Performance** policy keeps roughly the first half of the network in `FP16` and shifts deeper layers to `INT8`, which gives a better latency-accuracy tradeoff than an all-INT8 model.

## Visual results

![Layer allocation comparison](assets/notebook_output_cell1_1.png)

The learned layer-allocation plot shows a clear structural pattern: early layers remain more precise, while later layers absorb more compression when budgets tighten.

![Pareto frontier](assets/notebook_output_cell1_2.png)

The Pareto frontier highlights the core result of the project: the RL-derived heterogeneous policies sit in better tradeoff regions than the uniform `FP32`, `FP16`, and `INT8` baselines.

![PPO training convergence](assets/notebook_output_cell2_0.png)

The convergence plot shows that the agent initially explores the constraint boundary and then steadily stabilizes toward stronger policies over `350,000` timesteps.

![Ablation study](assets/notebook_output_cell3_1.png)

The ablation study validates that the final Hardware Safety Interlock formulation was the most stable and effective design among the four training setups.

## What this project demonstrates

- Reinforcement learning can be used as a practical search mechanism for hardware-aware model compression.
- Real deployment quality on edge hardware depends on more than just theoretical model size or FLOPs.
- Mixed-precision quantization can outperform uniform quantization by preserving precision where it matters most.
- Reward design and environment constraints matter as much as the choice of RL algorithm.

## Repository contents

- `RL Final Pipeline.ipynb`  
  End-to-end notebook containing the environment, training code, plots, and result generation.

- `RL_Final_Report.pdf`  
  Full project report with motivation, literature grounding, methodology, ablation analysis, and conclusions.

- `RL_Final_Presentation.pdf`  
  Presentation deck summarizing the project.

- `assets/`  
  Extracted figures used in this README.

- `requirements.txt`  
  Python dependencies for reproducing the notebook.

## How to run this project

### 1. Create a Python environment

Use Python `3.8+` and create a virtual environment if you want an isolated setup.

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch Jupyter

```bash
jupyter notebook
```

### 4. Open the notebook

Open:

```text
RL Final Pipeline.ipynb
```

### 5. Run all cells

Run the notebook from top to bottom.

The pipeline will:

- generate the Jetson-inspired hardware lookup data
- train the PPO agent for the two deployment targets
- generate the convergence and ablation plots
- display the layer-allocation and Pareto comparisons

## Expected outputs

When the notebook runs successfully, it generates artifacts such as:

- `jetson_hardware_data.json`
- `ppo_convergence.png`
- `ablation_study.png`

The figures are also shown inline in the notebook.

## Notes

- The notebook is CPU-executable and does not require a live Jetson board to run the simulation pipeline.
- The environment is inspired by measured Jetson Orin Nano hardware behavior rather than direct per-layer TensorRT profiling.
- Accuracy values in this project are presented as **proxy accuracy metrics** derived from the lookup-driven environment used during optimization.

## Related files

- [Project report](RL_Final_Report.pdf)
- [Project presentation](RL_Final_Presentation.pdf)

## Future improvements

- Export the learned precision policy into TensorRT for direct physical deployment
- Replace the single-notebook structure with a modular Python package
- Incorporate richer hardware signals such as memory bandwidth into the state space
- Evaluate the approach on additional models and edge devices
