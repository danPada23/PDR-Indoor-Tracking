#Modulo per calibrazione del magnetometro usato in INS 2

import numpy as np
import pandas as pd
import os

def MagCali():
    try:
        # Load sensor data for calibration from the data folder
        data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
        csv_path = os.path.join(data_dir, 'MagCal_Magnetometer.csv')
        sensorData = pd.read_csv(csv_path)
    except Exception as e:
        print(f"Could not load sensor data for MagCali. Returning default values. Error: {e}")
        return np.eye(3), np.zeros(3)

    # Modulo teorico del campo magnetico terrestre in µT
    module_m0 = 47.0

    # Componenti magnetiche non calibrate
    mx = sensorData['x'].values
    my = sensorData['y'].values
    mz = sensorData['z'].values

    # Costruzione matrice Phi
    num_rows = len(sensorData)
    Phi = np.zeros((num_rows, 10))

    for k in range(num_rows):
        x = mx[k]
        y = my[k]
        z = mz[k]
        Phi[k, :] = [x ** 2, y ** 2, z ** 2, x * y, x * z, y * z, x, y, z, 1]

    # Stima parametri ellissoide
    D_vals, V_vecs = np.linalg.eig(Phi.T @ Phi)

    # Sort eigenvalues in ascending order and get their original indices
    sortedIndexes = np.argsort(D_vals)

    # The solution is the eigenvector corresponding to the smallest eigenvalue
    thetastar = V_vecs[:, sortedIndexes[0]]

    thetastar = thetastar / np.linalg.norm(thetastar)

    # Estrazione dei parametri
    a1 = thetastar[0]
    a2 = thetastar[1]
    a3 = thetastar[2]
    a4 = thetastar[3]
    a5 = thetastar[4]
    a6 = thetastar[5]
    a7 = thetastar[6]
    a8 = thetastar[7]
    a9 = thetastar[8]
    a10 = thetastar[9]

    # Matrice quadratica simmetrica
    p11, p22, p33 = a1, a2, a3
    p12, p13, p23 = a4 / 2, a5 / 2, a6 / 2
    Ptilde = np.array([
        [p11, p12, p13],
        [p12, p22, p23],
        [p13, p23, p33]
    ])

    # Hard iron offset
    b = -0.5 * np.linalg.solve(Ptilde, np.array([a7, a8, a9]))

    # Soft iron scaling
    gamma = 1 / (b.T @ Ptilde @ b - a10)
    P = gamma * Ptilde

    # Cholesky decomposition. NumPy's cholesky returns lower triangular by default.
    L = np.linalg.cholesky(P)

    # The final soft-iron correction matrix
    Q = L.T * module_m0

    return Q, b