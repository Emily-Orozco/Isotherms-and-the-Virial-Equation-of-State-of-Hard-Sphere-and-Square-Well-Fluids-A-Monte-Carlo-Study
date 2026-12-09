import numpy as np
import matplotlib.pyplot as plt
from importlib.machinery import SourceFileLoader

#Importamos las funciones de inicialización FCC y paso Monte Carlo NVT desde el archivo 1
sim_mod = SourceFileLoader("sim_mod", "Simulacion_MC.py").load_module()
initialize_fcc = sim_mod.initialize_fcc
mc_step_nvt = sim_mod.mc_step_nvt

print("\n\t\tModelado Molecular: Isotermas, Coeficientes Viriales y Simulación Monte Carlo NVT\t\t\n")
print("\t\t\t\tTermodinámica\t\tDr. Ramón Castañeda Priego\n")

#Cargamos los resultados precalculados de las 11 densidades (6000 ciclos de producción por punto)
datos = np.load("datos_simulacion_mc.npz")

num_cells_sim = int(datos["num_cells_sim"])
rho_corte = float(datos["rho_corte"])
densidades_sim = datos["densidades_sim"]
rho_grid = np.linspace(0.0, 0.78, 200)  #Malla fina para dibujar las curvas teóricas suaves

#Variables Esferas Duras (HS)
T_hs = float(datos["T_hs"])
B2_hs_val, B3_hs_val = float(datos["B2_hs_val"]), float(datos["B3_hs_val"])
Z_mc_hs, Z_err_hs = datos["Z_mc_hs"], datos["Z_err_hs"]
rdf_hs = (float(datos["rdf_hs_rho"]), datos["rdf_hs_r"], datos["rdf_hs_g"])
B2_fit_hs, dB2_hs = float(datos["B2_fit_hs"]), float(datos["dB2_hs"])
B3_fit_hs, dB3_hs = float(datos["B3_fit_hs"]), float(datos["dB3_hs"])
rho_dil_hs, Y_dil_hs, Y_err_hs = datos["rho_dil_hs"], datos["Y_dil_hs"], datos["Y_err_hs"]
B2_ex_hs, B3_ex_hs = float(datos["B2_ex_hs"]), float(datos["B3_ex_hs"])

#Variables Pozo Cuadrado (SW)
T_sw, lam_sw = float(datos["T_sw"]), float(datos["lam_sw"])
B2_sw_val, B3_sw_val = float(datos["B2_sw_val"]), float(datos["B3_sw_val"])
Z_mc_sw, Z_err_sw = datos["Z_mc_sw"], datos["Z_err_sw"]
rdf_sw = (float(datos["rdf_sw_rho"]), datos["rdf_sw_r"], datos["rdf_sw_g"])
B2_fit_sw, dB2_sw = float(datos["B2_fit_sw"]), float(datos["dB2_sw"])
B3_fit_sw, dB3_sw = float(datos["B3_fit_sw"]), float(datos["dB3_sw"])
rho_dil_sw, Y_dil_sw, Y_err_sw = datos["rho_dil_sw"], datos["Y_dil_sw"], datos["Y_err_sw"]
B2_ex_sw, B3_ex_sw = float(datos["B2_ex_sw"]), float(datos["B3_ex_sw"])

#Imprimimos las tablas comparativas en terminal
print("\n=== TABLA COMPARATIVA DE COEFICIENTES VIRIALES: ESFERAS DURAS ===")
print(f"{'Método':<28} | {'B2*':>18} | {'B3*':>18}")
print("-" * 70)
print(f"{'Analítico Exacto':<28} | {B2_ex_hs:18.4f} | {B3_ex_hs:18.4f}")
print(f"{'Integración / MC Mayer':<28} | {B2_hs_val:18.4f} | {B3_hs_val:18.4f}")
print(f"{'Ajuste Ponderado (w=1/sig)':<28} | {B2_fit_hs:8.4f} +/- {dB2_hs:.4f} | {B3_fit_hs:8.4f} +/- {dB3_hs:.4f}")

print(f"\n=== TABLA COMPARATIVA DE COEFICIENTES VIRIALES: POZO CUADRADO (T*={T_sw}) ===")
print(f"{'Método':<28} | {'B2*':>18} | {'B3*':>18}")
print("-" * 70)
print(f"{'Analítico Exacto (Kihara)':<28} | {B2_ex_sw:18.4f} | {B3_ex_sw:18.4f}")
print(f"{'Integración / MC Mayer':<28} | {B2_sw_val:18.4f} | {B3_sw_val:18.4f}")
print(f"{'Ajuste Ponderado (w=1/sig)':<28} | {B2_fit_sw:8.4f} +/- {dB2_sw:.4f} | {B3_fit_sw:8.4f} +/- {dB3_sw:.4f}")


#------------------------------------ FIGURA 1: Isotermas y funciones g(r) ---------------------------------------
fig1, axes1 = plt.subplots(2, 2, figsize=(13, 10))  #Lienzo de 2x2 subgráficas

#Subgráfica 1: Isoterma de Esferas Duras
ax = axes1[0, 0]
ax.errorbar(densidades_sim, Z_mc_hs, yerr=Z_err_hs, fmt='ko', capsize=4,
            markersize=6, label='Simulación MC $NVT$ ($\\pm 1\\sigma$)')
ax.plot(rho_grid, 1.0 + B2_hs_val * rho_grid, 'b--', linewidth=1.6, label='Virial orden 2 ($B_2^*$)')
ax.plot(rho_grid, 1.0 + B2_hs_val * rho_grid + B3_hs_val * (rho_grid**2),
        'r-', linewidth=2.0, label='Virial orden 3 ($B_2^*, B_3^*$)')
ax.set_xlabel('Densidad reducida $\\rho^*$')
ax.set_ylabel('Factor de compresibilidad $Z$')
ax.set_title('Isoterma Esferas Duras: MC con Barras de Error vs. Virial')
ax.grid(True, alpha=0.4)
ax.legend()

#Subgráfica 2: Función de distribución radial g(r) de Esferas Duras
ax = axes1[0, 1]
rho_ex, r_ex, g_ex = rdf_hs
ax.plot(r_ex, g_ex, 'b-', linewidth=1.8, label=f'MC $g(r)$ a $\\rho^*={rho_ex:.2f}$')
ax.axvline(1.0, color='k', linestyle=':', label='Contacto $r = \\sigma$')
ax.axhline(1.0, color='gray', linestyle='--', alpha=0.6)
ax.set_xlim(0.8, 3.0)
ax.set_xlabel('Distancia reducida $r / \\sigma$')
ax.set_ylabel('$g(r)$')
ax.set_title('Función de Distribución Radial (Esferas Duras)')
ax.grid(True, alpha=0.4)
ax.legend()

#Subgráfica 3: Isoterma de Pozo Cuadrado
ax = axes1[1, 0]
ax.errorbar(densidades_sim, Z_mc_sw, yerr=Z_err_sw, fmt='ko', capsize=4,
            markersize=6, label=f'Simulación MC $NVT$ ($T^*={T_sw}, \\pm 1\\sigma$)')
ax.plot(rho_grid, 1.0 + B2_sw_val * rho_grid, 'b--', linewidth=1.6, label='Virial orden 2 ($B_2^*$)')
ax.plot(rho_grid, 1.0 + B2_sw_val * rho_grid + B3_sw_val * (rho_grid**2),
        'r-', linewidth=2.0, label='Virial orden 3 ($B_2^*, B_3^*$)')
ax.set_xlabel('Densidad reducida $\\rho^*$')
ax.set_ylabel('Factor de compresibilidad $Z$')
ax.set_title(f'Isoterma Pozo Cuadrado ($T^*={T_sw}$): MC con Barras de Error vs. Virial')
ax.grid(True, alpha=0.4)
ax.legend()

#Subgráfica 4: Función de distribución radial g(r) de Pozo Cuadrado
ax = axes1[1, 1]
rho_ex, r_ex, g_ex = rdf_sw
ax.plot(r_ex, g_ex, 'r-', linewidth=1.8, label=f'MC $g(r)$ a $\\rho^*={rho_ex:.2f}$')
ax.axvline(1.0, color='k', linestyle=':', label='Núcleo $r = \\sigma$')
ax.axvline(lam_sw, color='g', linestyle='--', label=f'Borde pozo $r = {lam_sw}\\sigma$')
ax.axhline(1.0, color='gray', linestyle='--', alpha=0.6)
ax.set_xlim(0.8, 3.0)
ax.set_xlabel('Distancia reducida $r / \\sigma$')
ax.set_ylabel('$g(r)$')
ax.set_title('Función de Distribución Radial (Pozo Cuadrado)')
ax.grid(True, alpha=0.4)
ax.legend()

plt.tight_layout()


#------------------------------------ FIGURA 2: Ajuste Lineal Ponderado del Virial -------------------------------
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))   #Lienzo de 1x2 subgráficas
rho_line = np.linspace(0.0, rho_corte + 0.05, 100)  #Rango de densidad para graficar las rectas ajustadas

#Subgráfica 1: Linealización del virial en Esferas Duras
ax = axes2[0]
Y_all_hs = (Z_mc_hs - 1.0) / densidades_sim
Y_all_err_hs = Z_err_hs / densidades_sim
ax.errorbar(densidades_sim, Y_all_hs, yerr=Y_all_err_hs, fmt='ko', alpha=0.35, capsize=3,
            label='Todos los puntos MC')
ax.errorbar(rho_dil_hs, Y_dil_hs, yerr=Y_err_hs, fmt='bo', capsize=4, markersize=6,
            label=f'Puntos ajuste ($\\rho^* \\leq {rho_corte}$)')
ax.plot(rho_line, B2_fit_hs + B3_fit_hs * rho_line, 'b-', linewidth=2,
        label=f'WLS: $B_2^*={B2_fit_hs:.2f}\\pm{dB2_hs:.2f}$, $B_3^*={B3_fit_hs:.2f}\\pm{dB3_hs:.2f}$')
ax.plot(rho_line, B2_ex_hs + B3_ex_hs * rho_line, 'r--', linewidth=1.8,
        label=f'Exacto: $B_2^*={B2_ex_hs:.2f}$, $B_3^*={B3_ex_hs:.2f}$')
ax.set_xlabel('Densidad reducida $\\rho^*$')
ax.set_ylabel('$(Z_{\\mathrm{MC}} - 1) / \\rho^*$')
ax.set_title('Ajuste Ponderado del Virial (Esferas Duras)')
ax.grid(True, alpha=0.4)
ax.legend()

#Subgráfica 2: Linealización del virial en Pozo Cuadrado
ax = axes2[1]
Y_all_sw = (Z_mc_sw - 1.0) / densidades_sim
Y_all_err_sw = Z_err_sw / densidades_sim
ax.errorbar(densidades_sim, Y_all_sw, yerr=Y_all_err_sw, fmt='ko', alpha=0.35, capsize=3,
            label='Todos los puntos MC')
ax.errorbar(rho_dil_sw, Y_dil_sw, yerr=Y_err_sw, fmt='go', capsize=4, markersize=6,
            label=f'Puntos ajuste ($\\rho^* \\leq {rho_corte}$)')
ax.plot(rho_line, B2_fit_sw + B3_fit_sw * rho_line, 'g-', linewidth=2,
        label=f'WLS: $B_2^*={B2_fit_sw:.2f}\\pm{dB2_sw:.2f}$, $B_3^*={B3_fit_sw:.2f}\\pm{dB3_sw:.2f}$')
ax.plot(rho_line, B2_ex_sw + B3_ex_sw * rho_line, 'r--', linewidth=1.8,
        label=f'Exacto: $B_2^*={B2_ex_sw:.2f}$, $B_3^*={B3_ex_sw:.2f}$')
ax.set_xlabel('Densidad reducida $\\rho^*$')
ax.set_ylabel('$(Z_{\\mathrm{MC}} - 1) / \\rho^*$')
ax.set_title(f'Ajuste Ponderado del Virial (Pozo Cuadrado $T^*={T_sw}$)')
ax.grid(True, alpha=0.4)
ax.legend()

plt.tight_layout()
plt.show()


######################################## SECCIÓN 7: Modelado molecular 3D #############################################

#Dibuja las aristas de la caja cúbica periódica [0, L]^3 en un eje 3D
def draw_periodic_box(ax, L):
    r = [0.0, L]
    for s in r:
        for t in r:
            ax.plot([s, s], [t, t], [0, L], color='gray', linestyle='--', linewidth=0.9, alpha=0.7)
            ax.plot([s, s], [0, L], [t, t], color='gray', linestyle='--', linewidth=0.9, alpha=0.7)
            ax.plot([0, L], [s, s], [t, t], color='gray', linestyle='--', linewidth=0.9, alpha=0.7)


#------------------------------------ EJECUCIÓN DE LA ANIMACIÓN 3D ------------------------------------
np.random.seed(42)
modelo_anim = "sw"      #Podemos cambiar entre "hs" (Esferas Duras) o "sw" (Pozo Cuadrado)
T_anim = 2.0            #Temperatura reducida
lam_anim = 1.5          #Alcance del pozo atractivo
total_frames = 250      #Número de cuadros que durará la animación
cycles_per_frame = 2    #Ciclos MC ejecutados entre cada actualización visual

#Inicializamos las dos cajas usando initialize_fcc (ya definida en la Sección 2 de Simulación_MC.py)
pos_dil, L_dil = initialize_fcc(num_cells=num_cells_sim, rho_star=0.10)
pos_den, L_den = initialize_fcc(num_cells=num_cells_sim, rho_star=0.70)

#Pasos máximos de desplazamiento adecuados para cada densidad
delta_dil = 0.15 * L_dil
delta_den = 0.04 * L_den

#Activamos el modo interactivo de matplotlib para animar cuadro por cuadro
plt.ion()
fig3 = plt.figure(figsize=(12, 5.5))

#Panel izquierdo: Caja diluida (rho* = 0.10)
ax1 = fig3.add_subplot(1, 2, 1, projection='3d')
draw_periodic_box(ax1, L_dil)
scat_dil = ax1.scatter(pos_dil[:, 0], pos_dil[:, 1], pos_dil[:, 2],
                       s=90, color='dodgerblue', edgecolors='navy', alpha=0.85)
ax1.set_xlim(0, L_dil)
ax1.set_ylim(0, L_dil)
ax1.set_zlim(0, L_dil)
ax1.set_box_aspect([1, 1, 1])
ax1.set_xlabel('$x / \\sigma$')
ax1.set_ylabel('$y / \\sigma$')
ax1.set_zlabel('$z / \\sigma$')
ax1.set_title(f'Régimen Diluido ($\\rho^* = 0.10, L = {L_dil:.2f}\\sigma$)')

#Panel derecho: Caja densa (rho* = 0.70)
ax2 = fig3.add_subplot(1, 2, 2, projection='3d')
draw_periodic_box(ax2, L_den)
scat_den = ax2.scatter(pos_den[:, 0], pos_den[:, 1], pos_den[:, 2],
                       s=280, color='crimson', edgecolors='darkred', alpha=0.85)
ax2.set_xlim(0, L_den)
ax2.set_ylim(0, L_den)
ax2.set_zlim(0, L_den)
ax2.set_box_aspect([1, 1, 1])
ax2.set_xlabel('$x / \\sigma$')
ax2.set_ylabel('$y / \\sigma$')
ax2.set_zlabel('$z / \\sigma$')
ax2.set_title(f'Régimen Denso ($\\rho^* = 0.70, L = {L_den:.2f}\\sigma$)')

plt.tight_layout()
print("\nModelado 3D en vivo (cerrar para detener)...")

#Bucle de animación en tiempo real usando mc_step_nvt (ya definida en la Sección 2 de Simulación_MC.py)
for frame in range(total_frames):
    if not plt.fignum_exists(fig3.number):
        break
        
    for _ in range(cycles_per_frame):
        mc_step_nvt(pos_dil, L_dil, T_anim, delta_dil, model=modelo_anim, lam=lam_anim)
        mc_step_nvt(pos_den, L_den, T_anim, delta_den, model=modelo_anim, lam=lam_anim)
        
    scat_dil._offsets3d = (pos_dil[:, 0], pos_dil[:, 1], pos_dil[:, 2])
    scat_den._offsets3d = (pos_den[:, 0], pos_den[:, 1], pos_den[:, 2])
    
    fig3.suptitle(f'Evolución Monte Carlo NVT ({modelo_anim.upper()}, $T^*={T_anim}$) — Ciclo MC: {(frame + 1) * cycles_per_frame}',
                  fontsize=12, fontweight='bold')
    
    plt.draw()
    plt.pause(0.03)

plt.ioff()
if plt.fignum_exists(fig3.number):
    plt.show()