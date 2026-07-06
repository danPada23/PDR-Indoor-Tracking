import pandas as pd
import time

class SensorDataStreamer:
    def __init__(self, data_folder):
        """
        Inizializza lo streamer caricando i dati CSV dalla cartella specificata.
        """
        import os
        self.csv_path_accel = os.path.join(data_folder, "Accelerometer.csv")
        self.csv_path_gyro = os.path.join(data_folder, "Gyroscope.csv")
        self.csv_path_mag = os.path.join(data_folder, "Magnetometer.csv")

        self.data_frame = self._load_and_prepare_data()

    def _load_and_prepare_data(self):
        try:
            AccelTable = pd.read_csv(self.csv_path_accel)
            GyroTable = pd.read_csv(self.csv_path_gyro)
            MagTable = pd.read_csv(self.csv_path_mag)
        except FileNotFoundError as e:
            print(f"ERROR: File CSV non trovati. {e}")
            return pd.DataFrame()

        # Rename columns
        accel_cols = AccelTable.columns.tolist()
        accel_cols[0] = 'sensor'
        AccelTable.columns = accel_cols

        gyro_cols = GyroTable.columns.tolist()
        gyro_cols[0] = 'sensor'
        GyroTable.columns = gyro_cols

        mag_cols = MagTable.columns.tolist()
        mag_cols[0] = 'sensor'
        MagTable.columns = mag_cols

        # Assign zero a reference value
        ref_cols = ['sensor', 'seconds_elapsed', 'z', 'y', 'x']
        refAcc = pd.DataFrame([["accel", 0.0, 0.0, 0.0, 0.0]], columns=ref_cols)
        refGyro = pd.DataFrame([["gyro", 0.0, 0.0, 0.0, 0.0]], columns=ref_cols)
        refMag = pd.DataFrame([["mag", 0.0, 0.0, 0.0, 0.0]], columns=ref_cols)

        AccelTable = pd.concat([refAcc, AccelTable], ignore_index=True)
        GyroTable = pd.concat([refGyro, GyroTable], ignore_index=True)
        MagTable = pd.concat([refMag, MagTable], ignore_index=True)

        AccelTable['sensor'] = 'accel'
        GyroTable['sensor'] = 'gyro'
        MagTable['sensor'] = 'mag'

        dataFrame = pd.concat([AccelTable, GyroTable, MagTable], ignore_index=True)
        dataFrame = dataFrame.sort_values(by='seconds_elapsed', kind='stable').reset_index(drop=True)
        return dataFrame

    def stream_data(self, realtime=True):
        """
        Generatore che simula uno stream di dati in tempo reale.
        Se realtime=True, utilizza time.sleep per simulare il passaggio del tempo
        reale in base al campo 'seconds_elapsed'.
        """
        if self.data_frame.empty:
            print("Streamer vuoto: nessun dato caricato.")
            return

        last_time = 0.0
        
        for index, row in self.data_frame.iterrows():
            current_time = row['seconds_elapsed']
            
            if realtime and current_time > last_time:
                time_diff = current_time - last_time
                # Limite di ritardo per evitare sleep troppo lunghi su buchi nei dati
                if time_diff < 1.0: 
                    time.sleep(time_diff)
            
            last_time = current_time
            yield row

# Test dello streamer
if __name__ == "__main__":
    # Supponiamo che i dati siano in "Data"
    streamer = SensorDataStreamer(r"C:\Users\danil\Desktop\Positioning_Systems\progetto_positioning_MATLAB\Dati-2025-05-17_14-52-11")
    
    print("Inizio ricezione streaming dati (Real-Time)...")
    count = 0
    start_wall_time = time.time()
    
    for row in streamer.stream_data(realtime=True):
        print(f"Ricevuto: {row['sensor']} @ t={row['seconds_elapsed']:.3f} s")
        count += 1
        if count > 50: # Testiamo solo i primi 50 pacchetti
            break
            
    end_wall_time = time.time()
    print(f"Test completato. Wall time trascorso: {end_wall_time - start_wall_time:.3f} s")
