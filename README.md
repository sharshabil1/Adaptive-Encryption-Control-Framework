
# Adaptive Encryption-Control Framework Simulation

A real-time **Cyber-Physical System (CPS)** simulation implemented in Python. This project visualizes a multi-agent formation where autonomous agents dynamically switch encryption protocols based on environmental threats, network bandwidth, and physical formation integrity.

##  Overview

In distributed multi-agent systems (like drone swarms or autonomous convoys), there is a constant trade-off between **security** and **performance**:

* **High Security (RSA):** Protects against threats but introduces computational delays, causing the formation to lag or oscillate.
* **Low Security (AES):** Fast and responsive, but leaves the agents vulnerable in high-threat environments.

This simulation uses a decentralized control algorithm where every agent independently assesses its local situation to choose the optimal encryption method, affecting its physical movement in real-time.

---

##  Decision-Making Logic (The Algorithm)

The core of this simulation is the **Adaptive Selection Algorithm**. Each agent calculates a dynamic **Decision Score** every frame (approx. 50ms) to select an encryption layer.

### 1. The Scoring Factors
The agent calculates a score based on four weighted inputs:

1.  **Local Threat Level (0-40 pts)**
    * **Source:** User slider + Sinusoidal variance ($\sin(t)$).
    * **Logic:** Simulates fluctuating local interference or jamming. Higher threat $\to$ Higher score (Need for security).

2.  **Neighbor Distance (0-20 pts)**
    * **Source:** Euclidean distance to connected neighbors.
    * **Logic:** If an agent drifts too far ($>1.5 \times$ spacing), it is considered "isolated" and vulnerable, triggering a higher security score.

3.  **Formation Error (0-15 pts)**
    * **Source:** Distance between *Actual Position* and *Desired Position*.
    * **Logic:** High physical error implies the agent is struggling to keep up or under attack, triggering a higher security state.

4.  **Bandwidth Penalty (-25 pts)**
    * **Source:** User slider (0.0 to 1.0).
    * **Logic:** If network bandwidth is low, the system penalizes the score to force lighter encryption methods (AES/DES) to maintain basic connectivity.

### 2. The Selection Thresholds
Based on the calculated `Total Score`, the agent selects an encryption protocol:

| Score Range | Encryption | Security | Cyber-Physical Impact |
| :--- | :--- | :--- | :--- |
| **Score ≥ 50** | **RSA** | High | **50ms Delay** (Heavy Lag/Sluggishness) |
| **25 ≤ Score < 50** | **DES** | Medium | **15ms Delay** (Moderate Lag) |
| **Score < 25** | **AES** | Low | **5ms Delay** (Real-time/Fast) |

*Safety Override: If Bandwidth drops below 30%, the system overrides all decisions and forces AES to prevent connection loss.*

---

##  Physics & Control Dynamics

The agents move based on **Double Integrator Dynamics** combined with a **Laplacian Consensus Protocol**.

### The Control Law
The acceleration $u_i$ for agent $i$ is calculated as:

$$u_i = \alpha_{delay} \cdot \left( -k_1 (p_i - p_{desired}) - k_2 v_i - \sum_{j \in N_i} (p_i - p_j - \Delta_{ij}) \right)$$

Where:
* **$k_1, k_2$:** Proportional and Derivative gains (Position/Velocity damping).
* **Consensus Term ($\sum$):** Keeps the agent aligned relative to its neighbors (Swarming behavior).
* **$\alpha_{delay}$:** The **Cyber-Physical Coupling factor**. This reduces control authority based on the chosen encryption complexity (RSA results in lower $\alpha$, making the agent slower to react).

---

##  Features

* **Real-Time Visualization:** Smooth 60fps animation using `tkinter` canvas.
* **Live Data Analysis:** Embedded `matplotlib` graphs updating in real-time:
    * *Current Encryption:* Bar chart of active protocols.
    * *Decision Scores:* Live visualization of agent scores vs. RSA/DES thresholds.
    * *Formation Error:* Historical line chart of physical stability.
* **Interactive Control Panel:**
    * **Sliders:** Adjust Threat, Bandwidth, and Agent Spacing on the fly.
    * **Zoom Controls:** Zoom in/out of the tactical view.
    * **Save Graphs:** Export the current performance analytics to an image file.

---

##  Installation & Usage

### 1. Prerequisites
Ensure you have Python installed. You will need the following libraries:

```bash
pip install numpy matplotlib
(Note: tkinter is usually included with standard Python installations. If you are on Linux and get an error, install python3-tk.)
