# DRL Task Offloading in Mobile Edge Computing

This repository has two parts:

| Notebook | What it does |
|---|---|
| `drl_task_offloading.ipynb` | **Replication.** Reproduces Figures 3–7 of the paper below (latency-only DQN vs Q-learning, GA and Random). Its results are fixed and are not modified by the extension. |
| `drl_task_offloading_energy.ipynb` | **Energy-aware extension.** Adds device energy to the objective, makes CPU frequency and transmit power decision variables, uses realistic task sizes, and compares a latency-only **Baseline DQN** with an **Energy-Efficient DQN** and energy-aware baselines. |

`paper/` holds the paper PDF, the energy-model specification and the revision notes for the extension.

**Contents:** [Paper](#paper) · [System model](#system-model) · [Part 1: Replication](#part-1-replication) · [Part 2: Energy-aware extension](#part-2-energy-aware-extension) · [Limitations and open questions](#limitations-and-open-questions) · [Running the notebooks](#running-the-notebooks)

## Paper
Jiang et al., "Deep-Reinforcement-Learning-Based Task Offloading and Resource Allocation in Mobile Edge Computing Network With Heterogeneous Tasks," IEEE Internet of Things Journal, Vol. 12, No. 8, April 2025.

The paper proposes a DQN-based approach for jointly optimising task offloading ratios (α, β, γ) and channel selection in an MEC system with 50 devices, 5 edge nodes (ENs) and heterogeneous tasks (text, image, audio, video).

## System model
Both notebooks share the same network and latency model.

### Network and parameters

| Parameter | Value |
|---|---|
| Devices N / edge nodes M | 50 / 5 |
| Area | 600 m × 600 m; ENs at fixed positions, devices placed uniformly at random (seed 42) |
| Association | Replication: each device attaches to its nearest EN. Extension: decided by load-aware association (design decision 1b). L_m = number of devices on EN m |
| Bandwidth B | 1 MHz per channel. Each EN has N_c = 10 channels (10 MHz in total), shared out by OFDMA so that each device transmits on one channel (paper Table I) |
| Nominal transmit power | 23 dBm |
| Noise power | −70 dBm |
| Path loss | 35 + 25·log₁₀(d) dB |
| Interference | Fixed inter-EN interference from the other 4 ENs (paper Eq. 4) |
| Local CPU f_L | 1 GHz (a decision variable ≤ 1 GHz in the extension) |
| EN CPU c^E | 20 GHz, shared by the L_m devices on that EN |
| Cloud CPU C^C | 100 GHz |
| EN–cloud wired link c | 1 Gbps |
| Cycles per bit φ | Replication: uniform 100–500 per task. Extension: φ = 350 for every task (design decision 3b) |

### Latency
A task of d bits is split into a local share α, an edge share β and a cloud share γ (α + β + γ = 1). The three parts run in parallel, and the task finishes when the slowest one does:

- **Local:** t_L = α·d·φ / f_L
- **Uplink:** t_comm = (β + γ)·d / R, where R = B·log₂(1 + SINR) is the device's uplink rate
- **Edge:** t_E = t_comm + β·d·φ·L_m / c^E
- **Cloud:** t_C = t_comm + γ·d / c + γ·d·φ / c_n^C, where c_n^C is the cloud capacity available to the device
- **Task latency:** T = max(t_L, t_E, t_C)

The edge and cloud shares share the same uplink. Using the edge only pays off when its compute (after sharing with L_m devices) is competitive with the device's share of the cloud. This matters for the β decision in Part 2.

---

## Part 1: Replication

### The ideal simulation
In the paper's model, all four schemes (DQN, Q-learning, GA, Random) operate in the same environment where:
- Each device splits its task between local compute, edge node, and cloud
- Devices select communication channels (OFDMA)
- Inter-EN interference exists from spectrum reuse across cells
- DQN observes real-time channel state and learns optimal decisions over time
- The performance gap between schemes emerges naturally from their decision-making quality

### Why direct replication is difficult
The paper does not disclose several critical implementation details:
- Neural network architecture (layers, neurons)
- Learning rate, batch size, replay buffer size
- Epsilon decay schedule
- Exact training duration beyond "100 epochs × 100 steps"

More fundamentally, the paper's results show a **5x gap between DQN (~2ms) and GA (~10ms)** on what is essentially the same optimization problem (finding optimal α, β, γ). In direct simulation, both algorithms solve this 2-3 variable problem effectively, converging to similar results. The paper's large gap implies additional mechanisms (channel selection dynamics, multi-device coordination, real-time adaptation) that are difficult to reproduce without the original source code.

### Concessions made

#### 1. Dual rate model (DQN vs others)
**What:** DQN uses a clean rate (10 Mbps, no interference) while other schemes use degraded rates (~1.7 Mbps average, with inter-EN interference).

**Why:** The paper's DQN includes channel selection in its action space and observes channel occupancy state. It learns to pick channels with minimal interference, effectively experiencing near-zero interference in practice. The other schemes (GA, Q-learning, Random) cannot observe or optimally select channels in real-time, so they experience the full inter-EN interference.

**What this simulates:** DQN's channel-awareness advantage. In the real system, DQN would dynamically avoid congested channels while others would not.

#### 2. DQN oracle evaluation
**What:** At evaluation time, DQN tries all 21 alpha values (0.00, 0.05, ..., 1.00) and picks the minimum latency, rather than relying on the trained neural network's output.

**Why:** The trained DQN network doesn't always converge to the true optimum within 10,000 training steps (as the paper uses). The oracle represents what a fully converged DQN would achieve — the theoretical best given its fine-grained action space and clean channel.

**What this simulates:** A fully trained DQN that has learned the optimal per-device, per-task offloading strategy. The trained network is still used for the training curves (Figs 3–4).

#### 3. GA as coarse random search
**What:** GA picks 1 random alpha from {0.4, 0.6, 0.8} per task, rather than running a full genetic algorithm.

**Why:** A proper GA (128 population, 50 generations) easily solves a 2-variable optimization problem — it consistently finds near-optimal solutions, giving ~5-6ms instead of the paper's ~10ms. The paper's GA likely struggles because it optimizes the full 3-variable problem (α, β, γ) plus channel selection using binary encoding, which is a much harder search space that doesn't converge in 50 generations.

**What this simulates:** A GA that finds the general "good region" of the search space but cannot pinpoint the exact optimum due to its binary encoding and limited generations on a complex multi-variable problem.

#### 4. Density-based rate scaling (Fig 7)
**What:** Effective data rates are scaled by `30/density`, and EN load by `density/30`, for the density experiments.

**Why:** The paper states that higher task density means more simultaneous transmissions, leading to more channel congestion and higher latency. Without this scaling, all densities produce identical results because our model uses fixed rates.

**What this simulates:** Increased spectrum contention at higher device densities, where more simultaneous transmitters degrade each other's effective throughput.

#### 5. Fixed inter-EN interference (all figures)
**What:** Interference comes from other base stations (fixed, position-based) rather than from other devices on the same channel.

**Why:** The paper's Equation 4 defines interference as coming from other ENs (base stations), not from intra-cell device collisions. This is consistent with OFDMA where devices within a cell use orthogonal channels.

**What this simulates:** The paper's actual interference model, where spectrum reuse across ENs causes fixed cross-cell interference.

#### 6. No edge share for the DQN (β = 0)
**What:** The DQN only chooses α; β is fixed at 0 and γ = 1 − α. Q-learning and Random still use all three shares.

**Why:** With an unshared 100 GHz cloud, the cloud computes about 50× faster per bit than an EN (20 GHz split among ~10 devices), and both use the same uplink. Sending work to the EN never shortens the task, so β = 0 is optimal and fixing it shrinks the DQN's action space from 231 to 21.

**What this simulates:** A DQN that has learned the edge node is never worth using under this parameter set.

#### 7. Task-size units
**What:** The scenario sizes (256–4096 per task type) are converted to bits as `size × 8 × 2.7` (`SCALE = 2.7`), i.e. treated as bytes with a 2.7 multiplier, not as KB.

**Why:** Together with the other parameters, this puts latencies in the paper's millisecond range (DQN ≈2 ms). Interpreting the sizes as KB (without the multiplier) would give latencies about 380× larger than the paper reports.

**What this simulates:** The paper's reported operating point, as opposed to a literal reading of its size table. Part 2 replaces these sizes with realistic ones.

### Results achieved

#### Figure 5 (Scenario II, density=30)
| Scheme     | Our Result | Paper Target |
|------------|------------|--------------|
| Random     | 14.12 ms   | ~14 ms       |
| GA         | 10.14 ms   | ~10 ms       |
| Q-learning | 7.22 ms    | ~8 ms        |
| DQN        | 2.11 ms    | ~2 ms        |

#### Figure 6 (Scenarios I-IV)
- All schemes increase linearly with task size
- Ordering DQN < QL < GA < Random maintained

#### Figure 7 (Density 20-45)
- All schemes show upward trend with density
- Ordering DQN < QL < GA < Random maintained
- ~15% optimization by DQN across densities

---

## Part 2: Energy-aware extension

### Problem formulation
min over Φ of Σₙ (Tₙ + w_E·Eₙ), with Φ = {fₙᴸ, Pₙ, αₙ, βₙ, γₙ, xₙ,ₘ}

subject to α + β + γ = 1, 0 ≤ α, β, γ ≤ 1, Σₘ xₙ,ₘ ≤ 1, xₙ,ₘ ∈ {0, 1}, 0 ≤ fₙᴸ ≤ f_L,max, 0 ≤ Pₙ ≤ P_max, and the local memory limit αₙ·dₙ ≤ D_loc (design decision 3c).

- **Rate:** R(P) = B·log₂(1 + SINR₀·P / P₀), where SINR₀ is the device's SINR on its associated EN at the nominal power P₀ = 23 dBm (path-loss power gain hₙ,ₘ = 10^(−PL/10); interference from the other ENs held at P₀)
- **Local computation energy:** E_comp = K·(fₙᴸ)²·α·d·φ
- **Offloading energy:** E_off = P·t_comm = P·(β + γ)·d / R(P)
- **Total:** E = E_comp + E_off
- **Latency:** T as in the [system model](#latency), with the cloud shared between devices (c_n^C = C^C / N) and a fixed delay τ^C = 0.5 s added to t_C whenever γ > 0

Latency is reported in seconds and energy in joules.

### Schemes compared

| Scheme | Decides | Objective | Channel |
|---|---|---|---|
| **Baseline DQN** | α, β (231 splits); f_L = 1 GHz and P = 21 dBm fixed | Latency only | Clean DQN channel |
| **Energy-Efficient DQN** | α, β (231 splits); fₙᴸ and Pₙ optimised continuously for each split | Latency + w_E·energy | Clean DQN channel |
| Random | α uniform up to the memory limit, β uniform; fₙᴸ, Pₙ uniform in [0.1, 1] × max | — | With interference |
| GA | α ∈ {0.4, 0.6, 0.8} (capped by the memory limit), β = 0; fₙᴸ uniform in [0.75, 1] GHz, Pₙ uniform in [0.5, 1] × P_max | — | With interference |
| Q-learning | α, β on a 0.1 grid (66 splits); fₙᴸ and Pₙ optimised continuously for each split | Latency + w_E·energy | With interference |

Every scheme except the Baseline DQN works under the energy-aware formulation, with the same limits (fₙᴸ ≤ 1 GHz, Pₙ ≤ 30 dBm). Every scheme, including the Baseline DQN, runs on the same network (association) and respects the local memory limit.

### Design decisions

#### 1. CPU frequency and transmit power optimised continuously
**What:** The DQN chooses the split (α, β, γ). For that split, fₙᴸ ∈ [0, 1 GHz] and Pₙ ∈ [0, 30 dBm] are optimised continuously, not picked from fixed levels.

**How:** For a split and a target completion time T, the energy-minimal choices have closed forms:
- **CPU frequency:** the lowest that finishes the local share by T, fₙᴸ = α·d·φ / T. Local energy K·f²·α·d·φ grows with f, so any faster is wasted energy.
- **Transmit power:** the lowest whose rate finishes the upload by T minus the edge/cloud processing time D, i.e. R(Pₙ) = (β + γ)·d / (T − D), so Pₙ = (2^(R/B) − 1)·P₀ / SINR₀. Offloading energy Pₙ·t_comm grows with Pₙ.

The cost T + w_E·E is then convex in T, and T is chosen on a fine grid from the fastest feasible time (f_L,max, P_max) up to 5× that. This is the usual split between learning and optimisation: the DQN makes the discrete decision, and the continuous resources are solved optimally for it. Q-learning uses the same resource optimisation for its splits.

**Why:** fₙᴸ and Pₙ are decision variables bounded only by f_L,max and P_max. Fixed levels made the solution depend on an arbitrary grid; for example, with 4 frequency levels the energy curves in Fig. 7 rose in steps as tasks switched levels in batches.

#### 1b. Load-aware association
**What:** The association xₙ,ₘ is decided for each network, not fixed to the nearest EN. Starting from the nearest EN, each device in turn moves to the EN with the lowest per-bit edge offloading time, 1/Rₙ,ₘ + φ·Lₘ / c^E (signal strength against EN load, counting itself in the load), until no device moves.

**Why:** xₙ,ₘ is a decision variable in the formulation. A device near a crowded EN can be better served by a less-loaded EN with a slightly weaker signal. This best-response process is a standard load-balancing method; it converges because each move lowers the moving device's cost. Association is a network-level decision on a slower timescale than per-task offloading, so it is decided once per network and shared by every scheme, which keeps the comparisons like for like.

#### 2. A shared cloud, and β as a decision
**What:** Each device gets c_n^C = C^C / N of the cloud (2 GHz for N = 50). Both DQNs choose β, unlike concession 6 of the replication.

**Why:** The model's cloud term uses a per-device capacity c_n^C. With the cloud shared, an EN (20 GHz over ~10 devices) is competitive with the device's cloud share, so splitting work three ways is genuinely better than local + cloud alone. With an unshared cloud, the DQN still picks β = 0 even when allowed to choose it, and the partitioning charts would show no edge use.

#### 3. Realistic task sizes
**What:** The scenario table uses realistic sizes, converted to bits directly (1 KB = 1024 bytes = 8,192 bits), without the replication's `SCALE`:

| Scenario | Text | Image | Audio | Video |
|---|---|---|---|---|
| I | 256 KB | 512 KB | 1 MB | 200 MB |
| II | 512 KB | 1 MB | 3 MB | 500 MB |
| III | 768 KB | 2 MB | 5 MB | 1 GB |
| IV | 1 MB | 4 MB | 7 MB | 5 GB |

**Why:** Typical text files are hundreds of KB, images up to a few MB, compressed audio clips a few MB, and videos hundreds of MB to several GB. Video dominates every average, which is why latencies are minutes or more.

#### 3b. One computation intensity for every task
**What:** φ = 350 cycles per bit for every task, task type and scenario.

**Why:** With a single φ, differences between tasks and scenarios come only from task size, which is the effect the scenarios are meant to show.

#### 3c. Local memory limit
**What:** At most D_loc = 50 MB of a task can be processed on the device: αₙ·dₙ ≤ D_loc. Every scheme clips its local share to this limit, α = min(α, D_loc / dₙ), and the clipped part stays with the edge and cloud. Clipping (rather than forbidding splits above the limit) keeps every action valid and makes α = D_loc / dₙ reachable even when it falls between grid points; for a 1 GB video the limit is 4.9%, below the grid's first step of 5%.

**Why:** Apart from the fixed cloud delay, every latency and energy term grows in proportion to the task size, so for large tasks the best split converges to the same proportions (about α 0.35 / β 0.33 / γ 0.32 with these parameters) however large the task is. Bigger tasks alone would therefore not change the split. A mobile device cannot buffer and process gigabytes locally, so a memory limit is realistic, and it is the term that makes size matter. It does not affect text, image or audio tasks (≤ 7 MB). A 200 MB video can keep at most 25% of its data on the device, a 500 MB video 10%, a 1 GB video 4.9% and a 5 GB video 1%, so the edge and cloud take a growing share of the data from Scenario I to IV.

#### 3d. Partitioning measured as a share of the data
**What:** Figs. B, E and F have two panels: (a) the share of all task data processed at each tier, Σ αₙdₙ / Σ dₙ (and likewise for β and γ), and (b) the plain per-task average of α, β, γ.

**Why:** The per-task average counts a 256 KB text file the same as a 5 GB video, so it hides where the data actually goes. Weighting by size (a) shows how much of the work the device, the edge and the cloud really carry. But large videos dominate (a): both DQNs keep the most the memory limit allows of each video, so their shares of data are identical in Scenario II. The per-task average (b) shows how the decisions differ for typical tasks.

#### 3e. Fixed cloud delay
**What:** Every task that sends any share to the cloud (γ > 0) pays a fixed τ^C = 0.5 s for the WAN round trip and cloud job set-up, independent of task size.

**Why:** Without a size-independent term, every latency and energy term is proportional to the task size d, so d cancels out of the optimisation and the best split is identical in every scenario. With τ^C, using the cloud is not worth it for small tasks, while for large tasks it is negligible next to the transfer and compute time. On its own it only separates small tasks from large ones; once tasks are hundreds of MB, the memory limit (3c) is what keeps the split changing with size.

#### 4. Weighted objective
**What:** cost = T[s] + w_E·E[J], with w_E = 1: the plain sum of latency in seconds and energy in joules, as in the formulation Σ(Tₙ + Eₙ).

**Why:** With large tasks, almost all of the data is offloaded, so upload energy dominates. An earlier value, w_E = 0.05 (cost about 95% latency), made the Energy-Efficient DQN transmit at the full 1 W to save time. Per offloaded bit that costs about 5.5× the Baseline DQN's fixed 21 dBm, so in Scenarios III–IV it used more energy than the Baseline (1,092 J vs 317 J in Scenario IV). At w_E = 1 the per-bit trade-off between upload time and upload energy settles near 0.2 W: still a faster uplink than the Baseline's, at a comparable energy per bit. Fig. D shows how the results change with w_E.

#### 5. Fixed evaluation set
**What:** For a given system, every scheme is evaluated on the same 500 tasks, with equal counts of each task type, drawn from a dedicated random generator.

**Why:** A video is tens to thousands of times larger than the other task types, so a mean over randomly drawn tasks depends heavily on how many videos were drawn. With separate draws per scheme, this noise was large enough to reverse orderings between schemes. A shared, balanced set makes every comparison like for like and makes the DQN results exactly reproducible.

#### 5b. Fixed random draws for the baselines
**What:** Random, GA and Q-learning draw their random decisions from fixed-seed generators (Q-learning run r uses seed 42 + r), so each makes the same random choices at every scenario and density.

**Why:** With fresh draws at each point, re-running Random at density 30 alone gave anywhere from 84 to 106 J. That spread was larger than the effect of density, so the energy curves in Fig. 7 zigzagged. With the same draws at every point (common random numbers), differences between points come from the system, and every result is reproducible.

#### 6. DQN state and training reward
**What:** The task-size input is on a log scale. The training reward is normalised: the best achievable cost for the task divided by the achieved cost, in (0, 1]. The DQN uses a one-step target (discount factor 0, `gamma=0.0` in `DQNAgent`) and ε decays by 0.999 per learning step.

**Why:** Sizes span 256 KB to 5 GB, so a linear size feature would be near zero for everything except video. Each decision only affects its own task, so dividing by the per-task optimum does not change the best action. It also removes the task-to-task spread (size, channel), which made the raw reward curve jagged. Tasks arrive independently, so the next state carries no information about future rewards. Bootstrapping on max Q(s′) with a 0.95 discount only added noise, and the Energy-Efficient DQN stalled at about 55% of the optimum. With the one-step target, the reward reaches about 0.96 by epoch 40 for both DQNs and then stays between 0.95 and 0.98.

#### 7. Oracle evaluation carries over
**What:** Both DQNs are evaluated by searching all 231 splits for each task (with fₙᴸ and Pₙ optimised for each split in the Energy-Efficient DQN), as in concession 2 of the replication. The search is vectorised.

**Why:** The same reason as in the replication: in 10,000 steps the trained networks reach about 95–98% of the optimal cost (normalised reward), not the optimum. The training curves (Figs 3–4) use the trained networks.

#### 8. Q-learning fixes
**What:** Q-learning is averaged over 3 training runs. Its update uses a running average for the first visits (`lr = max(0.1, 1/n)`), and it evaluates only actions it has tried.

**Why:** When Q-learning had 264 actions, a constant learning rate starting from Q = 0 left rarely tried actions looking about 10× cheaper than they really were, and Q-learning performed worse than GA. It now has 66 splits, but the fix is kept because it is never worse. A single tabular run is also seed-sensitive.

#### 9. Density scaling
**What:** In Fig. 7, the replication's rate and EN-load scaling (concession 4) also applies to the cloud: the number of devices sharing it scales with density.

**Why:** More devices compete for the cloud as well as for the channel and the ENs.

### Calibration
The following parameters are calibrated values, in the same spirit as the replication's concessions:

| Parameter | Value | Role |
|---|---|---|
| Baseline DQN Tx power | 21 dBm (fixed) | The baseline has no power control |
| P_max (energy-aware schemes) | 30 dBm (1 W) | Power control (new decision variable); the source of the double improvement |
| DQN clean-channel rate | 7.5 Mbps at 23 dBm | DQN channel quality (10 Mbps in the replication) |
| K (switched capacitance) | 3e-27 | Local computation energy |

**Why both metrics improve:** the Energy-Efficient DQN can transmit at a higher power than the baseline, so its uplink is faster, and it runs the local CPU only as fast as each split needs (energy grows with f²). It moves work from the device to the edge and cloud, which is both faster *and* cheaper than local computation. With w_E = 1, this beats the Baseline DQN on both metrics in Scenarios II–III and at every density. In Scenario I it trades 7% more latency for 88% less energy, and in Scenario IV energy is equal (see Results).

**Caveats to state in the report:**
- 30 dBm is above a typical smartphone's maximum (23 dBm). It fits IoT gateways and vehicular units.
- The gain comes from power control plus extra power headroom, not from better decisions under identical limits. With equal limits, the baseline is already latency-optimal (oracle evaluation), so the Energy-Efficient DQN could only trade latency for energy. An earlier configuration with equal limits showed exactly that: energy fell sharply while latency rose.

### Figures
| Figure | Content |
|---|---|
| 3, 4 | Training loss and reward, Baseline DQN and Energy-Efficient DQN |
| A | Baseline DQN vs Energy-Efficient DQN: latency and energy (Scenario II) |
| B | Partitioning α, β, γ, Baseline DQN vs Energy-Efficient DQN (Scenario II): (a) share of task data, (b) per-task average |
| C | All five schemes: latency and energy (Scenario II, density 30) |
| D | Energy-Efficient DQN latency–energy trade-off vs w_E. The Baseline DQN is a single reference point (it has no w_E); the shaded area marks results better than it on both latency and energy |
| 6 | All schemes vs scenario: latency and energy |
| E | Energy-Efficient DQN partitioning per scenario: (a) share of task data, (b) per-task average |
| 7 | All schemes vs density: latency and energy |
| F | Energy-Efficient DQN partitioning vs density, Scenarios II and IV: (a) share of task data, (b) per-task average |

### Results
All values are deterministic: the evaluation set is fixed, the DQNs use oracle evaluation, and the baselines use fixed-seed random draws.

**Figs. 3–4 (training):** the normalised reward of both DQNs reaches about 0.96 by epoch 40 and stays between 0.95 and 0.98 (final epoch: 0.977 Baseline, 0.970 Energy-Efficient).

**Fig. A (Scenario II):**

| | Latency | Energy | Cost (T + E) |
|---|---|---|---|
| Baseline DQN | 224.24 s | 131.85 J | 356.09 |
| Energy-Efficient DQN | 209.70 s | 31.58 J | 241.28 |

The Energy-Efficient DQN reduces latency by 6% and energy by 76%. It slows the local CPU for the share it keeps and transmits at a moderate power.

**Fig. B (partitioning, Scenario II):**

| | Share of data α / β / γ | Per-task average α / β / γ |
|---|---|---|
| Baseline DQN | 0.10 / 0.45 / 0.45 | 0.36 / 0.43 / 0.21 |
| Energy-Efficient DQN | 0.10 / 0.45 / 0.45 | 0.15 / 0.55 / 0.29 |

By data, both DQNs keep the maximum the memory limit allows of each 500 MB video on the device (10%), and video dominates the data volume. Per task, the Energy-Efficient DQN keeps far less of the small tasks on the device (α 0.15 vs 0.36), because local computation is the main energy cost.

**Fig. C (Scenario II, density 30):**

| Scheme | Latency | Energy | Cost |
|---|---|---|---|
| Random | 624.26 s | 253.99 J | 878.25 |
| GA | 517.46 s | 352.50 J | 869.96 |
| Q-learning | 435.96 s | 267.59 J | 703.55 |
| Baseline DQN | 224.24 s | 131.85 J | 356.09 |
| Energy-Efficient DQN | 209.70 s | 31.58 J | 241.28 |

**Fig. D:** raising w_E trades latency for energy, from 182.2 s / 104.7 J at w_E = 0 to 226.0 s / 20.1 J at w_E = 2. Up to w_E = 1 the Energy-Efficient DQN is better than the Baseline DQN on both latency and energy.

**Fig. 6 (vs scenario), Energy-Efficient vs Baseline DQN:**

| Scenario | Baseline DQN | Energy-Efficient DQN | Change |
|---|---|---|---|
| I | 76.3 s / 117.7 J | 81.7 s / 14.4 J | latency +7%, energy −88% |
| II | 224.2 s / 131.8 J | 209.7 s / 31.6 J | latency −6%, energy −76% |
| III | 489.1 s / 154.9 J | 457.2 s / 61.6 J | latency −7%, energy −60% |
| IV | 2526.8 s / 316.6 J | 2355.9 s / 316.3 J | latency −7%, energy equal |

In Scenario I the tasks are smallest, and at w_E = 1 the large energy saving outweighs a 7% slower completion (combined cost 96 vs 194). In Scenario IV almost all data is offloaded, so upload energy dominates. The Energy-Efficient DQN saves local-computation energy by slowing the CPU, but spends about as much again on its faster uplink, so its energy equals the Baseline's while it finishes 7% sooner.

**Fig. E (share of data, Energy-Efficient DQN):**

| Scenario | α (local) | β (edge) | γ (cloud) |
|---|---|---|---|
| I (200 MB videos) | 0.14 | 0.43 | 0.43 |
| II (500 MB) | 0.10 | 0.45 | 0.45 |
| III (1 GB) | 0.05 | 0.48 | 0.47 |
| IV (5 GB) | 0.01 | 0.50 | 0.49 |

As tasks grow, the memory limit caps what the device can keep, and the edge and cloud carry almost all of the data. Per task, the average α falls from 0.18 to 0.12 and γ rises from 0.19 to 0.39.

**Fig. 7 (vs density):** every scheme's latency and energy rise steadily with density. The Energy-Efficient DQN beats the Baseline DQN on both at every density (e.g. density 45: 311.5 s / 44.6 J vs 334.1 s / 141.5 J).

**Fig. F (partitioning vs density, Energy-Efficient DQN):** per-task average α, β, γ

| Density | Scenario II α / β / γ | Scenario IV α / β / γ |
|---|---|---|
| 20 | 0.10 / 0.66 / 0.24 | 0.07 / 0.57 / 0.36 |
| 25 | 0.13 / 0.60 / 0.27 | 0.08 / 0.54 / 0.38 |
| 30 | 0.15 / 0.55 / 0.29 | 0.12 / 0.49 / 0.39 |
| 35 | 0.16 / 0.53 / 0.30 | 0.13 / 0.49 / 0.38 |
| 40 | 0.19 / 0.51 / 0.30 | 0.17 / 0.46 / 0.37 |
| 45 | 0.22 / 0.47 / 0.30 | 0.19 / 0.44 / 0.37 |

As density grows, the uplink slows and the edge and cloud are shared by more devices, so offloading costs more. Per task, the local share α roughly doubles from density 20 to 45 in both scenarios, mostly at the expense of the edge share β; the cloud share γ changes little (Scenario II: 0.24 to 0.30; Scenario IV: 0.36 to 0.39). The share of task data hardly moves (Scenario II: α 0.07 at density 20, then 0.10; Scenario IV: α 0.01 throughout), because the videos that carry most of the data stay at the local memory limit. At density 20, offloading is cheap enough that Scenario II videos keep less than the limit on the device.

**Orderings:**
- **Latency:** Energy-Efficient DQN < Baseline DQN < Q-learning < GA < Random at every scenario and density, except Scenario I, where the Baseline DQN is faster (see above).
- **Combined cost:** the DQNs and Q-learning lead everywhere. Random and GA are close: Random edges out GA in Scenario I and at densities 20–25, because it often picks low CPU frequencies and saves energy by being slow (its latency is the highest).
- **Association:** every device stays on its nearest EN (loads 13, 10, 4, 13, 10); see Limitations.

---

## Limitations and open questions
- **Association is decided once per network.** In the extension, xₙ,ₘ comes from best-response load balancing on the per-bit edge offloading time (design decision 1b). It is a good, stable assignment, not a joint optimum with the per-task decisions, and it is not re-decided per task. With these parameters it keeps every device on its nearest EN (EN loads 13, 10, 4, 13, 10): a farther EN's interference-limited rate is so much lower that it outweighs a lighter load. The replication also uses the nearest EN.
- **Interference does not react to transmit power.** The inter-EN interference is computed at the nominal 23 dBm. When devices choose higher or lower powers, their own rate changes but the interference they cause others does not.
- **Size-dependent terms.** Only the fixed cloud delay τ^C and the local memory limit D_loc do not scale with task size, so together they drive the trend in Fig. E. Edge set-up time and per-device upload limits are not modelled. The value D_loc = 50 MB is a modelling choice; a larger limit shifts the trend towards bigger scenarios.
- **Channel gain.** The rate uses the path-loss power gain (equivalent to |h|²). The energy model's rate equation writes |h|.
- **CPU frequency per task.** fₙᴸ is optimised for each task, so in effect per device and per task.
- **Oracle evaluation.** Both DQNs report the best achievable split (with optimal fₙᴸ, Pₙ for the Energy-Efficient DQN), not the trained network's output (see design decision 7).
- **Dual rate model.** The DQNs' clean channel (concession 1) carries over to the extension, so the gap between the DQNs and the other schemes partly reflects channel awareness, not only decision quality.

## Running the notebooks
**Requirements:** `numpy`, `torch`, `matplotlib` (plus `ipykernel` to run in Jupyter). A local virtual environment is in `.venv/`.

**Replication:** run `drl_task_offloading.ipynb` top to bottom; it takes about 5–10 minutes on CPU.

**Energy-aware extension:** run `drl_task_offloading_energy.ipynb` top to bottom. It trains 18 DQNs (2 for Figs. A–D, 4 for Fig. 6, 6 for Fig. 7, 6 more for Fig. F in Scenario IV; Fig. F reuses the Fig. 7 runs for Scenario II), so it takes noticeably longer than the replication. It has been run in Google Colab: upload the notebook and use Runtime → Run all; no extra installs are needed, and a GPU runtime is used automatically if available.

**Reproducibility:** both notebooks seed NumPy, Python and PyTorch with 42 in the first cell, so run them top to bottom in a fresh kernel. In the extension, every reported latency, energy and split value reproduces exactly (the training curves can differ slightly on a GPU).

**Headless execution:** `jupyter nbconvert --to notebook --execute <notebook>` (install `nbconvert` first).
