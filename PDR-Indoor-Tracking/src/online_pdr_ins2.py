import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from scipy.linalg import block_diag
import time
import collections

# Importiamo lo streamer e la calibrazione
from online_sensor_data import SensorDataStreamer
from MagCali import MagCali

# --- SUPPORT FUNCTIONS ---
def quat_to_dcm(q):
    q = np.array(q).flatten()
    q_norm = np.linalg.norm(q)
    if q_norm < 1e-8: return np.eye(3)
    q = q / q_norm
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y ** 2 + z ** 2), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x ** 2 + z ** 2), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x ** 2 + y ** 2)]
    ])

def quat_to_euler(q):
    w, x, y, z = np.array(q).flatten()
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x ** 2 + y ** 2))
    sinp = 2 * (w * y - z * x)
    pitch = np.arcsin(np.clip(sinp, -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y ** 2 + z ** 2))
    return np.array([roll, pitch, yaw])

def small_angle_to_quat(d_alpha):
    d_alpha = np.array(d_alpha).flatten()
    d_alpha_norm = np.linalg.norm(d_alpha)
    if d_alpha_norm < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    w = np.cos(d_alpha_norm / 2)
    xyz_vec = np.sin(d_alpha_norm / 2) * (d_alpha / d_alpha_norm)
    return np.concatenate(([w], xyz_vec))

def quatmultiply(q1, q2):
    w1, x1, y1, z1 = np.array(q1).flatten()
    w2, x2, y2, z2 = np.array(q2).flatten()
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return np.array([w, x, y, z])

def draw_background(ax):
    colore_arancione_riempimento = np.array([255, 178, 102]) / 255
    colore_verde_chiaro = np.array([144, 238, 144]) / 255
    colore_verde_scuro = np.array([0, 100, 0]) / 255
    colore_blu_chiaro = np.array([173, 216, 230]) / 255
    colore_blu_scuro = np.array([0, 0, 139]) / 255
    colore_giallo = np.array([255, 255, 0]) / 255
    colore_giallo_scuro = np.array([255, 165, 0]) / 255

    alpha_sfumato = 0.6
    spessore_medio = 2.0
    spessore_leggero = 1.5

    x_globale, y_globale, larghezza_globale, altezza_globale = -2.0, 0.0, 6.0, 6.0
    ax.add_patch(Rectangle((x_globale, y_globale), larghezza_globale, altezza_globale,facecolor=colore_arancione_riempimento, alpha=alpha_sfumato,edgecolor='k', linewidth=spessore_medio))

    centro_x_cerchio, centro_y_cerchio, raggio_cerchio = 3.0, 1.0, 0.5
    ax.add_patch(Circle((centro_x_cerchio, centro_y_cerchio), raggio_cerchio,facecolor=[*colore_blu_chiaro, alpha_sfumato],edgecolor=colore_blu_scuro, linewidth=spessore_leggero))

    x_rett_vert, y_rett_vert, larghezza_rett_vert, altezza_rett_vert = -1.0, 2.0, 0.5, 1.5
    ax.add_patch(Rectangle((x_rett_vert, y_rett_vert), larghezza_rett_vert, altezza_rett_vert,facecolor=colore_verde_chiaro, alpha=alpha_sfumato,edgecolor=colore_verde_scuro, linewidth=spessore_leggero))

    x_letto, y_letto, larghezza_letto, altezza_letto = 2.8, 3.5, 0.8, 2.0
    ax.add_patch(Rectangle((x_letto, y_letto), larghezza_letto, altezza_letto,facecolor=colore_giallo, alpha=alpha_sfumato,edgecolor=colore_giallo_scuro, linewidth=spessore_leggero))

# --- ONLINE PDR FILTER CLASS ---
class OnlinePDR:
    def __init__(self, b_mag, Q_mag):
        # Stato attuale
        self.accel = np.zeros(3)
        self.gyro = np.zeros(3)
        self.mag = np.zeros(3)
        
        self.accel_time = 0.0
        self.gyro_time = 0.0
        self.last_accel_time = 0.0
        self.last_gyro_time = 0.0
        
        self.quat = np.array([1.0, 0.0, 0.0, 0.0])
        self.pos = np.zeros(2)
        self.speed = np.zeros(3)
        
        self.bias_accel = np.zeros(3)
        self.bias_gyro = np.zeros(3)
        
        self.b_mag = b_mag
        self.Q_mag = Q_mag
        
        # Filtro EKF e Parametri
        self.Ts = 0.011
        
        # Variabili Stage 1 (Mag)
        self.X1_est = 0.0
        self.P1_est = 1.0
        self.beta_mag = 0.01
        self.sigma_mag = 0.1
        self.sigma_pro_mag = 100 * 0.001
        self.Q1 = self.sigma_pro_mag ** 2
        self.V1 = self.sigma_mag ** 2
        
        # Variabili Stage 2 (IMU)
        self.beta_gy, self.beta_ac = 0.01, 0.02
        sigma_gy, sigma_ac = 0.001, 0.001
        gamma_gy, gamma_ac = 0.0001, 0.0001
        sigma_y = 0.1
        
        self.Q2 = block_diag((sigma_gy ** 2) * np.eye(3), (sigma_ac ** 2) * np.eye(3), 
                             (gamma_gy ** 2) * np.eye(3), (gamma_ac ** 2) * np.eye(3))
        self.V = (sigma_y ** 2) * np.eye(3)
        
        self.X2_est = np.zeros(12)
        P0_ori, P0_vel = 1e-3 * np.ones(3), 1e-3 * np.ones(3)
        P0_bgy, P0_bac = np.ones(3), np.ones(3)
        self.P2_est = np.diag(np.concatenate([P0_ori, P0_vel, P0_bgy, P0_bac]))

        # Step Detection variables
        self.window_size = 9
        self.threshold = 100
        self.accel_z_buffer = collections.deque(maxlen=self.window_size)
        self.accel_NED_buffer = collections.deque(maxlen=5000) # Buffer largo per coprire l'intero intervallo tra valid steps
        self.step_detected = False
        self.mag_detected = False
        self.last_raw_peak_time = 0.0
        self.first_peak_processed = False
        self.last_step_event = 0 # 0=no step, 1=step

    def update(self, row):
        sensor = row['sensor']
        t = row['seconds_elapsed']
        
        # Update raw sensor data
        if sensor == "accel":
            self.last_accel_time = self.accel_time
            self.accel_time = t
            self.accel = np.array([row.x, row.y, row.z])
        elif sensor == "gyro":
            self.last_gyro_time = self.gyro_time
            self.gyro_time = t
            self.gyro = np.array([row.x, row.y, row.z])
        elif sensor == "mag":
            m_raw = np.array([row.x - self.b_mag[0], row.y - self.b_mag[1], row.z - self.b_mag[2]])
            self.mag = np.linalg.inv(self.Q_mag) @ m_raw
            self.mag_detected = True

        # Unconditional append to mimic INS2 accel_sws.append(a_raw)
        self.accel_z_buffer.append(self.accel)

        a_cor = self.accel - self.bias_accel
        g_cor = self.gyro - self.bias_gyro

        # Quat integration
        delta_tg = self.gyro_time - self.last_gyro_time if self.last_gyro_time > 0 else self.gyro_time
        omx, omy, omz = g_cor
        Ohm = np.array([[0, -omx, -omy, -omz], [omx, 0, omz, -omy], [omy, -omz, 0, omx], [omz, omy, -omx, 0]])
        self.quat = self.quat + 0.5 * (Ohm @ self.quat) * delta_tg
        self.quat = self.quat / np.linalg.norm(self.quat)

        dcm = quat_to_dcm(self.quat)
        a_NED = dcm @ a_cor
        self.accel_NED_buffer.append(a_NED)

        delta_ta = self.accel_time - self.last_accel_time if self.last_accel_time > 0 else self.accel_time
        self.speed = self.speed + a_NED * delta_ta

        roll, pitch, yaw = quat_to_euler(self.quat)

        # Magnetometer Heading Update
        mx, my, mz = self.mag
        if (abs(pitch) <= 0.1) and (abs(roll) <= 0.1):
            heading = np.arctan2(my, mx)
        else:
            mx_c = mx * np.cos(pitch) + mz * np.sin(pitch)
            my_c = mx * np.sin(roll) * np.sin(pitch) + my * np.cos(roll) - mz * np.sin(roll) * np.cos(pitch)
            heading = np.arctan2(-my_c, mx_c)

        # Stage 1: Course angle error estimation
        Ak1 = 1 + (-self.beta_mag * self.Ts)
        Ck1 = 1.0
        x_hat_k_s1 = Ak1 * self.X1_est
        P_k_s1 = Ak1 * self.P1_est * Ak1 + (self.Ts ** 2) * self.Q1

        if self.mag_detected:
            Lk1 = P_k_s1 * Ck1 / (Ck1 * P_k_s1 * Ck1 + self.V1)
            y_hat_k_s1 = Ck1 * x_hat_k_s1
            y_k_s1 = heading - yaw
            self.X1_est = x_hat_k_s1 + Lk1 * (y_k_s1 - y_hat_k_s1)
            self.P1_est = P_k_s1 - Lk1 * Ck1 * P_k_s1
        else:
            self.X1_est = x_hat_k_s1
            self.P1_est = P_k_s1

        # Step Detection (SWS)
        current_step_event = 0
        if len(self.accel_z_buffer) == self.window_size:
            win_data = np.array(self.accel_z_buffer)
            sws_signal = np.sum(np.abs(win_data[:, 2]))
            if sws_signal > self.threshold:
                current_step_event = 1

        self.step_detected = False
        new_step_triggered = False
        if current_step_event == 1 and self.last_step_event == 0:
            self.step_detected = True
            new_step_triggered = True
        self.last_step_event = current_step_event

        # L'aggiornamento della posizione deve avvenire DOPO l'EKF (Stage 2)
        # in modo da utilizzare il quaternione (e quindi lo yaw) CORRETTO!
        # Salviamo i flag per processarli alla fine della funzione.

        # Stage 2: Error-state EKF
        aN, aE, aD = a_NED
        Skew = np.array([[0, -aD, aE], [aD, 0, -aN], [-aE, aN, 0]])

        F = np.zeros((12, 12))
        F[0:3, 6:9] = -dcm
        F[3:6, 0:3] = Skew
        F[3:6, 9:12] = dcm
        F[6:9, 6:9] = -np.eye(3) * self.beta_gy
        F[9:12, 9:12] = -np.eye(3) * self.beta_ac

        G = np.block([
            [-dcm, np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3))],
            [np.zeros((3, 3)), dcm, np.zeros((3, 3)), np.zeros((3, 3))],
            [np.zeros((3, 3)), np.zeros((3, 3)), np.eye(3), np.zeros((3, 3))],
            [np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3)), np.eye(3)]
        ])

        Hv = np.zeros((3, 12))
        Hv[:, 3:6] = np.eye(3)
        Hm = np.array([roll, roll * yaw, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0])

        Ak2 = np.eye(12) + self.Ts * F
        P_pre = Ak2 @ self.P2_est @ Ak2.T + (G @ self.Q2 @ G.T) * (self.Ts ** 2)

        if self.step_detected:
            Ck = Hv
            S = Ck @ P_pre @ Ck.T + self.V
            Lk = P_pre @ Ck.T @ np.linalg.inv(S)
            y_hat_k = self.speed
            y_k = np.zeros(3)
            x_hat_kk = Lk @ (y_k - y_hat_k)
            self.P2_est = P_pre - Lk @ Ck @ P_pre

            delta_q = small_angle_to_quat(x_hat_kk[0:3])
            self.quat = quatmultiply(self.quat, delta_q)
            self.quat = self.quat / np.linalg.norm(self.quat)
            self.speed = np.zeros(3)
            self.bias_gyro = self.bias_gyro - x_hat_kk[6:9].flatten()
            self.bias_accel = self.bias_accel - x_hat_kk[9:12].flatten()
        else:
            Ck = Hm.reshape(1, -1)
            S_scalar = (Ck @ P_pre @ Ck.T)[0,0] + self.P1_est
            Lk_col = (P_pre @ Ck.T) / S_scalar
            y_hat_k = 0
            y_k = self.X1_est
            x_hat_kk = Lk_col * (y_k - y_hat_k)
            self.P2_est = (np.eye(12) - Lk_col @ Ck) @ P_pre

            delta_q = small_angle_to_quat(x_hat_kk[0:3])
            self.quat = quatmultiply(self.quat, delta_q)
            self.quat = self.quat / np.linalg.norm(self.quat)
            self.bias_gyro = self.bias_gyro - x_hat_kk[6:9].flatten()

        self.mag_detected = False # Reset for next cycle
        
        self.valid_step_detected = False
        # --- Step Length & Position Update ---
        if new_step_triggered:
            _, _, yaw_corrected = quat_to_euler(self.quat)
            
            if self.first_peak_processed:
                diff_t = t - self.last_raw_peak_time
                f = 1.0 / diff_t if diff_t > 0 else 0
                
                if f <= 5.0 and f > 0:
                    self.valid_step_detected = True
                    buffer_arr = np.array(self.accel_NED_buffer)
                    # in INS2: accel_NED_arr[prev_i:i, 2]. Esclude l'elemento i, include prev_i.
                    var_accel_NED = np.var(buffer_arr[:-1, 2]) if len(buffer_arr) > 1 else 0
                    
                    alpha, beta, gamma = 0.3, 0.01, 0.5
                    step_length = alpha * f + beta * var_accel_NED + gamma
                    
                    displacement = step_length * np.array([np.cos(yaw_corrected), np.sin(yaw_corrected)])
                    self.pos = self.pos + displacement
                    
                    # Conserviamo l'ultimo elemento per il prossimo calcolo di varianza (per includere prev_i)
                    last_elem = self.accel_NED_buffer[-1]
                    self.accel_NED_buffer.clear()
                    self.accel_NED_buffer.append(last_elem)
            else:
                f = 1.0 / t if t > 0 else 0
                if f <= 5.0 and f > 0:
                    self.valid_step_detected = True
                    buffer_arr = np.array(self.accel_NED_buffer)
                    var_accel_NED = np.var(buffer_arr[:-1, 2]) if len(buffer_arr) > 1 else 0
                    step_length = 0.3 * f + 0.01 * var_accel_NED + 0.5
                    displacement = step_length * np.array([np.cos(yaw_corrected), np.sin(yaw_corrected)])
                    self.pos = self.pos + displacement
                    
                    last_elem = self.accel_NED_buffer[-1]
                    self.accel_NED_buffer.clear()
                    self.accel_NED_buffer.append(last_elem)
                self.first_peak_processed = True
                
            self.last_raw_peak_time = t

        return self.pos

# --- MAIN EXECUTION (LIVE PLOTTING) ---
if __name__ == "__main__":
    plt.ion() # Enable interactive mode
    fig, ax = plt.subplots(figsize=(8.5, 11))
    draw_background(ax)
    
    ax.set_title('Online PDR Trajectory (Live)')
    ax.set_xlabel('East (m)')
    ax.set_ylabel('North (m)')
    ax.axis('equal')
    ax.grid(True)
    start_point, = ax.plot(0.0, 0.0, 'go', markersize=10, label='Start (0,0)')
    
    # Linee che verranno aggiornate in tempo reale
    traj_line, = ax.plot([], [], 'r-', linewidth=2, label='Estimated Trajectory')
    current_point, = ax.plot([], [], 'ro', markersize=6, label='Current Position')
    ax.legend()
    
    # Vettori per salvare la traiettoria storicizzata da plottare
    pos_history_x = [0.0]
    pos_history_y = [0.0]
    start_point.set_data([0.0], [0.0])

    # --- Caricamento Ground Truth (se presente) ---
    import os
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
    gt_path = os.path.join(data_dir, 'ground_truth.npy')
    if os.path.exists(gt_path):
        gt_data = np.load(gt_path)
        ax.plot(gt_data[1], gt_data[0], 'b--', alpha=0.5, linewidth=2, label='Ground Truth')
        ax.legend()

    print("Caricamento filtri e calibrazione in corso...")
    Q_mag, b_mag = MagCali()
    
    data_folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
    streamer = SensorDataStreamer(data_folder)
    pdr = OnlinePDR(b_mag, Q_mag)
    
    print("Inizio Simulazione PDR Online (Max Speed)...")
    try:
        # realtime=False per non introdurre ritardi artificiali che potrebbero alterare i buffer
        for idx, row in enumerate(streamer.stream_data(realtime=False)):
            if idx == 0:
                continue # Salta la prima riga per simulare range(1, n) di INS2
            pos = pdr.update(row)
            
            # Aggiorniamo il plot solo quando la posizione cambia significativamente
            # oppure ogni N cicli per non sovraccaricare matplotlib
            if pdr.valid_step_detected:
                pos_history_x.append(pos[1]) # East
                pos_history_y.append(pos[0]) # North
                
                traj_line.set_data(pos_history_x, pos_history_y)
                current_point.set_data([pos[1]], [pos[0]])
                
                # Ricalcola i limiti della finestra per seguire la traiettoria
                ax.relim()
                ax.autoscale_view()
                
                fig.canvas.flush_events()
        np.save('pos_online.npy', np.array([pos_history_y, pos_history_x]))
                
    except KeyboardInterrupt:
        print("Simulazione interrotta dall'utente.")
        
    print("Simulazione terminata.")
    # Salva il plot per la documentazione
    docs_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs', 'assets')
    os.makedirs(docs_dir, exist_ok=True)
    fig.savefig(os.path.join(docs_dir, 'ins2_result.png'))
    
    plt.ioff()
    plt.show()
