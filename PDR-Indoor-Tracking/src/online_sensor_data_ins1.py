import pandas as pd
import time
import os

class SensorDataStreamerINS1:
    def __init__(self, data_folder):
        self.csv_path_accel = os.path.join(data_folder, "Accelerometer.csv")
        self.csv_path_gyro = os.path.join(data_folder, "Gyroscope.csv")
        self.data_frame = self._load_and_prepare_data()

    def _load_and_prepare_data(self):
        try:
            AccelTable = pd.read_csv(self.csv_path_accel)
            GyroTable = pd.read_csv(self.csv_path_gyro)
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

        # Assign zero a reference value
        ref_cols = ['sensor', 'seconds_elapsed', 'z', 'y', 'x']
        refAcc = pd.DataFrame([["accel", 0.0, 0.0, 0.0, 0.0]], columns=ref_cols)
        refGyro = pd.DataFrame([["gyro", 0.0, 0.0, 0.0, 0.0]], columns=ref_cols)

        AccelTable = pd.concat([refAcc, AccelTable], ignore_index=True)
        GyroTable = pd.concat([refGyro, GyroTable], ignore_index=True)

        AccelTable['sensor'] = 'accel'
        GyroTable['sensor'] = 'gyro'

        dataFrame = pd.concat([AccelTable, GyroTable], ignore_index=True)
        dataFrame = dataFrame.sort_values(by='seconds_elapsed', kind='stable').reset_index(drop=True)
        return dataFrame

    def stream_data(self, realtime=True):
        if self.data_frame.empty:
            print("Streamer vuoto: nessun dato caricato.")
            return

        last_time = 0.0
        for index, row in self.data_frame.iterrows():
            current_time = row['seconds_elapsed']
            if realtime and current_time > last_time:
                time_diff = current_time - last_time
                if time_diff < 1.0: 
                    time.sleep(time_diff)
            last_time = current_time
            yield row
