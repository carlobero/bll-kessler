import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# 1. Startbestände N0 und Drag-Koeffizienten k_D nach LEO-Schichten (Objekte > 10 cm)
leo_schichten = {
    "200-400":   {"h_min": 200,  "h_max": 400,  "N0": 1388,  "kD": 5.0},
    "400-600":   {"h_min": 400,  "h_max": 600,  "N0": 12901, "kD": 0.25},
    "600-800":   {"h_min": 600,  "h_max": 800,  "N0": 4576,  "kD": 0.015},
    "800-1000":  {"h_min": 800,  "h_max": 1000, "N0": 4425,  "kD": 0.002},
    "1000-1200": {"h_min": 1000, "h_max": 1200, "N0": 1974,  "kD": 0.0003},
    "1200-2000": {"h_min": 1200, "h_max": 2000, "N0": 2710,  "kD": 0.00005}
}

# 2. Empirische jährliche Zugangsrate S (Mittelwert 2021–2026: Payloads + Breakup-Debris)
S_empirisch_5J = {
    "200-400":   115,
    "400-600":   2720,
    "600-800":   445,
    "800-1000":  265,
    "1000-1200": 165,
    "1200-2000": 57
}

# Schicht auswählen ("200-400", "400-600", "600-800", "800-1000", "1000-1200", "1200-2000")
ausgewaehlte_schicht = "400-600"

daten = leo_schichten[ausgewaehlte_schicht]
N0 = daten["N0"]
k_D = daten["kD"]
h_min = daten["h_min"]
h_max = daten["h_max"]
S_emp = S_empirisch_5J[ausgewaehlte_schicht]

# 3. Physikalische Berechnung des Kollisionskoeffizienten alpha
R_E = 6371.0  # Erdradius in km
V_km3 = (4/3) * np.pi * ((R_E + h_max)**3 - (R_E + h_min)**3)
V_m3 = V_km3 * 1e9  # Volumen der Kugelschale in m^3

sigma = 4.0                         # Realistischer mittlerer Kollisionsquerschnitt in m^2
v_rel = 10000.0 * 365.25 * 86400.0  # Relativgeschwindigkeit (10 km/s) in m/Jahr
eta = 150.0                         # Mittlere Anzahl neuer Fragmente (> 10 cm) pro Kollision

alpha = (sigma * v_rel * (eta - 2)) / (2 * V_m3)

# 4. Stabilitätsanalyse und Schwellenwerte
N_crit = k_D / alpha                # Kritische Objektzahl bei Start-Stopp (S = 0)
S_max = (k_D**2) / (4 * alpha)      # Maximal tragfähige jährliche Startrate

print(f"=== Analyse für LEO-Schicht {ausgewaehlte_schicht} km (sigma = {sigma} m²) ===")
print(f"Startbestand N0:                 {N0:,} Objekte")
print(f"Drag-Koeffizient k_D:            {k_D} / Jahr")
print(f"Empirische Zugangsrate S_emp:    {S_emp:,} Objekte / Jahr")
print(f"Kollisionskoeffizient alpha:     {alpha:.3e} / (Objekt * Jahr)")
print(f"Kritische Anzahl N_crit (S=0): {int(N_crit):,} Objekte")
print(f"Max. tragfähige Rate S_max:      {int(S_max):,} Objekte / Jahr")

diskriminante = k_D**2 - 4 * alpha * S_emp
if diskriminante >= 0:
    N_eq = (k_D - np.sqrt(diskriminante)) / (2 * alpha)
    print(f"Stabiles Gleichgewicht (S_emp):  {int(N_eq):,} Objekte\n")
else:
    print("Status: S_emp > S_max -> Kein stabiles Gleichgewicht (Runaway-Kaskade)!\n")

# 5. Differentialgleichung und Abbruchbedingung bei Kaskaden-Explosion
def kessler_dgl(t, N, S, k_D, alpha):
    return S - k_D * N[0] + alpha * (N[0]**2)

def kaskaden_limit(t, N, S, k_D, alpha):
    return N[0] - 1000000  # Stoppt Integration bei 1.000.000 Objekten (Runaway-Kaskade)

kaskaden_limit.terminal = True
kaskaden_limit.direction = 1

t_span = (0, 100)
t_eval = np.linspace(0, 100, 1000)

# Basisszenarien (für alle Schichten)
sol_nolaunch = solve_ivp(kessler_dgl, t_span, [N0], args=(0, k_D, alpha),
                         t_eval=t_eval, events=kaskaden_limit)
sol_emp      = solve_ivp(kessler_dgl, t_span, [N0], args=(S_emp, k_D, alpha),
                         t_eval=t_eval, events=kaskaden_limit)

# 6. Visualisierung für die BLL
plt.figure(figsize=(10, 6))

plt.plot(sol_nolaunch.t, sol_nolaunch.y[0],
         label="Szenario 1: No-Launch (S = 0 / Jahr)", color="green", linewidth=2)
plt.plot(sol_emp.t, sol_emp.y[0],
         label=f"Szenario 2: Empirischer 5J-Trend (S = {S_emp:,} / Jahr)", color="blue", linewidth=2.5)

# Zusätzliche Wachstumsszenarien nur für Schichten unterhalb von 600 km
if h_min < 600:
    sol_doppelt  = solve_ivp(kessler_dgl, t_span, [N0], args=(2 * S_emp, k_D, alpha),
                             t_eval=t_eval, events=kaskaden_limit)
    sol_dreifach = solve_ivp(kessler_dgl, t_span, [N0], args=(3 * S_emp, k_D, alpha),
                             t_eval=t_eval, events=kaskaden_limit)

    plt.plot(sol_doppelt.t, sol_doppelt.y[0],
             label=f"Szenario 3: Verdopplung (2x S_emp = {2*S_emp:,} / Jahr)", color="orange", linewidth=2)
    plt.plot(sol_dreifach.t, sol_dreifach.y[0],
             label=f"Szenario 4: Verdreifachung (3x S_emp = {3*S_emp:,} / Jahr)", color="red", linewidth=2)
    plt.ylim(0, max(N_crit * 1.2, N0 * 4))
else:
    plt.ylim(0, max(N_crit * 1.3, N0 * 6, 30000))

plt.axhline(y=N_crit, color="black", linestyle="--",
            label=f"Kritische Anzahl N_crit ({int(N_crit):,} Obj.)")

plt.title(f"Kessler-Simulation für LEO-Schicht {ausgewaehlte_schicht} km ($N_0 = {N0:,}$, $\\sigma = {sigma}\\,\\mathrm{{m}}^2$)", fontsize=13)
plt.xlabel("Zeit in Jahren", fontsize=11)
plt.ylabel("Anzahl der Objekte N(t) (> 10 cm)", fontsize=11)
plt.grid(True, linestyle=":", alpha=0.7)
plt.legend(fontsize=9.5)
plt.tight_layout()
plt.show()