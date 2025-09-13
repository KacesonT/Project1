import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def make_power_profile(kind, params):
    if kind == "step":
        P_idle = params["P_idle"]; P_load = params["P_load"]; t0 = params["t0"]
        return lambda t: P_idle if t < t0 else P_load
    elif kind == "square":
        P_low = params["P_low"]; P_high = params["P_high"]
        period = params["period"]; duty = params["duty"]
        return lambda t: P_high if (t % period) < duty*period else P_low
    else:
        P_const = params["P_const"]
        return lambda t: P_const

def solve_thermal (T_amb, R_th, C_th, eta, T0, power_fn, T_end=300, N=2000, method="RK45"):
    def f(t, T):
        return -(T[0] - T_amb)/(R_th*C_th) + (eta/C_th)*power_fn(t)
    t_eval = np.linspace(0, T_end, N)
    sol = solve_ivp(f, [0, T_end], [T0], t_eval=t_eval, method=method, rtol=1e-6, atol=1e-9)
    return sol.t, sol.y[0]

def demo():
    T_amb = 25.0
    R_th = 0.5
    C_th = 60.0
    eta = 1.0
    T0 = 25.0
    kind = "step"
    params = {"P_idle": 10.0, "P_load": 65.0, "t0": 20.0}

    P = make_power_profile(kind, params)
    t, T = solve_thermal(T_amb, R_th, C_th, eta, T0, P, T_end=300)

    t2, T2 = solve_thermal(T_amb, R_th, C_th, eta, T0, P, T_end=300, method="RK23")

    T2_interp = np.interp(t, t2, T2)
    max_diff = np.max(np.abs(T - T2_interp))

    fig, ax1 = plt.subplots()
    ax1.plot(t, T, label="CPU Temp (RK45)")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Temperature (°C)")
    ax1.grid(True)

    ax2 = ax1.twinx()
    P_vals = np.array([P(tt) for tt in t])
    ax2.plot(t, P_vals, linestyle="--", label="Power (W)")
    ax2.set_ylabel("Power (W)")

    tau = R_th * C_th
    ax1.axvline(tau, linestyle=":", label=f"Time constant τ≈{tau:.1f}s")
    if kind == "step":
        T_inf = T_amb + eta * params["P_load"] * R_th
        ax1.axhline(T_inf, linestyle=":", label=f"Steady state ≈ {T_inf:.1f}°C")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")

    plt.title(f"CPU thermal response • Max |Δ| vs RK23 = {max_diff:.3e} °C")
    plt.show()

if __name__ == "__main__":
    demo()






