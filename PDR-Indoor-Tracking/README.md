# 🚶‍♂️ Pedestrian Dead Reckoning (PDR) System

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)

An advanced, real-time Pedestrian Dead Reckoning (PDR) simulator that estimates indoor position using smartphone sensors. This project implements two different Inertial Navigation System (INS) architectures to demonstrate the impact of sensor fusion on trajectory tracking.

---

## 🎯 Theoretical Background

### What is Pedestrian Dead Reckoning (PDR)?
Dead Reckoning is the process of estimating one's current position based upon a previously determined position, and advancing that position based upon known or estimated speeds, elapsed time, and course. 
In the context of indoor positioning (where GPS signals are unavailable), **Pedestrian Dead Reckoning (PDR)** leverages the internal sensors of a mobile device (IMU) to track a user's movement.

A standard PDR algorithm operates on a cycle of three fundamental tasks:
1. **Step Detection**: Identifying when the user takes a step. This project uses a **Sliding Window Sum (SWS)** algorithm on the vertical acceleration. It generates a square wave to detect peaks and employs a temporal filter to discard false positives (e.g., frequencies > 5Hz).
2. **Step Length Estimation**: Calculating the distance covered in a single stride. It uses dynamic empirical models (like Weinberg or variance-based formulas) that combine step frequency and acceleration variance.
3. **Heading Estimation**: Determining the direction the user is facing. This is the most critical and error-prone task, relying heavily on gyroscopes and Error-State Extended Kalman Filters (EKF).

### Architecture 1: INS-1 (Pure Inertial Navigation)
**INS-1** relies exclusively on a **6-DOF IMU** (Accelerometer and Gyroscope). 
It uses a **12-state Error-State EKF** to track orientation errors, velocity errors, and sensor biases. When a step is detected, the system assumes the user's foot is briefly stationary, triggering a **Zero-Velocity Update (ZUPT)** to correct velocity drift.

*   **Expected Behavior**: Because gyroscopes measure angular velocity, determining the absolute heading requires continuous integration. Minor sensor noise integrates over time, causing an inevitable and unbounded **Yaw Drift**. The resulting trajectory will eventually curve and deviate significantly from the real path.

> **INS-1 Simulation Result:**
> Notice how the trajectory (red) slowly drifts away from the intended path due to accumulated gyroscope errors.
> ![INS1 Result](docs/assets/ins1_result.png)

```mermaid
graph TD
    A[Accelerometer] -->|Linear Accel| C(Step Detection SWS)
    A -->|Linear Accel| D(Step Length)
    G[Gyroscope] -->|Angular Vel| E(Quat Integration)
    C -->|ZUPT Trigger| F{12-State EKF}
    E -->|Predicted Orientation| F
    F -->|State Correction| H((Estimated Position))
    D --> H
```

### Architecture 2: INS-2 (Magnetic Sensor Fusion)
**INS-2** upgrades the system to a **9-DOF MARG** (Magnetic, Angular Rate, and Gravity) by introducing the **Magnetometer**.
To prevent the local magnetic disturbances (typical of indoor environments) from destabilizing the entire filter, this architecture employs a **Cascade Filter** approach:
1.  **Stage 1 (Scalar EKF)**: A specialized 1D Kalman Filter isolates the Magnetometer readings to estimate the coarse angle error with respect to the Magnetic North.
2.  **Stage 2 (15-state EKF)**: Expands the INS-1 filter to include the Stage 1 heading correction alongside the ZUPT. 

*   **Expected Behavior**: By anchoring the gyroscope integration to the absolute magnetic North, the Yaw drift is virtually eliminated. The resulting trajectory is highly stable and faithfully mimics the ground truth.

> **INS-2 Simulation Result:**
> With Magnetometer fusion enabled, the trajectory remains perfectly aligned and stable throughout the entire walk.
> ![INS2 Result](docs/assets/ins2_result.png)

```mermaid
graph TD
    M[Magnetometer] --> S1[Stage 1: Scalar EKF]
    G[Gyroscope] --> S2[Stage 2: 15-State EKF]
    A[Accelerometer] --> S2
    S1 -->|Heading Correction| S2
    S2 -->|Corrected Yaw| P((Stable Position))
```

---

## 📂 Project Structure
```text
├── data/                   # Directory for CSV sensor datasets (Accel, Gyro, Mag)
├── src/                    # Source code
│   ├── online_pdr_ins1.py  # Real-time simulator for INS-1 (Pure IMU)
│   ├── online_pdr_ins2.py  # Real-time simulator for INS-2 (IMU + Mag)
│   ├── draw_ground_truth.py # Interactive tool to draw map waypoints
│   └── utils/              # Data parsing and calibration modules
├── requirements.txt        # Python dependencies
└── README.md
```

## 🚀 Getting Started

### 1. Clone the Repository
Open your terminal and clone the repository to your local machine:
```bash
git clone https://github.com/your-username/PDR-System.git
cd PDR-System
```

### 2. Install Dependencies
It is highly recommended to use a virtual environment. Install the required mathematical and plotting libraries:
```bash
pip install -r requirements.txt
```

### 3. Setup Dataset
The project is configured to read sensor data logs from the `data/` folder. Ensure your CSV files (`Accelerometer.csv`, `Gyroscope.csv`, `Magnetometer.csv`) are placed there.

---

## 🎮 Usage

### Step 1: Draw the Ground Truth (Optional but Recommended)
Before running the simulations, you can interactively draw your real-world path. The simulators will load this path as a visual reference (a blue dashed line) to compare against the algorithms.
```bash
python src/draw_ground_truth.py
```
*(Click on the map to define waypoints, then close the window to save).*

### Step 2: Run the Trackers
Launch the simulators to watch the PDR algorithm reconstruct your trajectory in real-time.

**Test INS-1 (Watch the drift occur):**
```bash
python src/online_pdr_ins1.py
```

**Test INS-2 (Watch the corrected trajectory):**
```bash
python src/online_pdr_ins2.py
```
