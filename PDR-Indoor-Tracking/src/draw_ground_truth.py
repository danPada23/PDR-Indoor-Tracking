import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import os

# Importiamo la funzione per disegnare la mappa dal modulo online_pdr_ins2
from online_pdr_ins2 import draw_background

waypoints_x = []
waypoints_y = []

def onclick(event):
    if event.xdata is None or event.ydata is None:
        return # Clicked outside the axes
        
    # Appendi i waypoints (Nota: la mappa ha East sulle X (index 1) e North sulle Y (index 0))
    # Ma per visualizzazione li salviamo come X e Y della mappa.
    waypoints_x.append(event.xdata)
    waypoints_y.append(event.ydata)
    
    # Aggiorna il plot interattivamente
    ax.plot(event.xdata, event.ydata, 'bo') # Disegna un pallino blu
    if len(waypoints_x) > 1:
        ax.plot(waypoints_x[-2:], waypoints_y[-2:], 'b--', alpha=0.5) # Collega l'ultimo punto
        
    fig.canvas.draw()
    print(f"Waypoint aggiunto: Est={event.xdata:.2f}, Nord={event.ydata:.2f}")

if __name__ == '__main__':
    print("=====================================================")
    print(" MODALITA' CREAZIONE GROUND TRUTH INTERATTIVA")
    print("=====================================================")
    print("Istruzioni:")
    print("1. Clicca sulla mappa per aggiungere i waypoints del tuo percorso reale.")
    print("2. Chiudi la finestra della mappa quando hai finito.")
    print("=====================================================")
    
    fig, ax = plt.subplots(figsize=(8.5, 11))
    draw_background(ax)
    
    ax.set_title('Clicca sulla mappa per tracciare la Ground Truth\n(Chiudi la finestra quando hai finito)')
    ax.set_xlabel('East (m)')
    ax.set_ylabel('North (m)')
    ax.axis('equal')
    ax.grid(True)
    
    # Inizializza il punto di partenza (0, 0)
    waypoints_x.append(0.0)
    waypoints_y.append(0.0)
    ax.plot(0.0, 0.0, 'go', markersize=10, label='Partenza (0,0)')
    ax.legend()
    
    # Connetti l'evento del mouse
    cid = fig.canvas.mpl_connect('button_press_event', onclick)
    
    plt.show() # Blocca l'esecuzione finché la finestra non viene chiusa
    
    # Salvataggio
    if len(waypoints_x) > 1:
        data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
        os.makedirs(data_dir, exist_ok=True)
        save_path = os.path.join(data_dir, 'ground_truth.npy')
        
        # Salviamo come array numpy 2D: [[Y (North)], [X (East)]] per consistenza con pos_vec
        gt_array = np.array([waypoints_y, waypoints_x])
        np.save(save_path, gt_array)
        print(f"\nGround Truth salvata con successo in: {save_path}")
        print(f"Hai salvato {len(waypoints_x)} waypoints.")
    else:
        print("\nNessun nuovo waypoint inserito. Salvataggio annullato.")
