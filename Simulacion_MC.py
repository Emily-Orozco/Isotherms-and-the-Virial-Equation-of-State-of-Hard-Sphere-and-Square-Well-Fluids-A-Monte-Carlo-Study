import numpy as np

################################################ Presentación ###################################################################
print("\n\t\tCódigo que calcula isotermas y coeficientes viriales mediante Monte Carlo NVT\t\t\n")
print("\t\t\t\tTermodinámica\t\tDr. Ramón Castañeda Priego\n")

######################################## SECCIÓN 1: Potenciales y Coeficientes viriales #########################################

#Definimos el potencial de interacción para esferas duras (Hard Spheres)
def potential_hs(r, sigma=1.0):
    if r < sigma:      #Si las esferas se traslapan (distancia menor al diámetro sigma)
        return np.inf  #La energía de repulsión es infinita
    else:
        return 0.0     #Si no hay traslape, no hay interacción


#Definimos el potencial de interacción para pozo cuadrado atractivo (Square-Well)
def potential_sw(r, sigma=1.0, epsilon=1.0, lam=1.5):
    if r < sigma:            #Núcleo duro impenetrable
        return np.inf
    elif r < lam * sigma:    #Región del pozo atractivo (entre sigma y lambda*sigma)
        return -epsilon      #Energía negativa de atracción
    else:
        return 0.0           #Fuera del alcance del pozo no hay interacción


#Definimos la función de Mayer f(r) = exp(-beta * u(r)) - 1 para cualquier modelo
def mayer_function(r, T_star, model="hs", sigma=1.0, epsilon=1.0, lam=1.5):
    if model == "hs":
        V = potential_hs(r, sigma)               #Evaluamos potencial de esferas duras
    elif model == "sw":
        V = potential_sw(r, sigma, epsilon, lam) #Evaluamos potencial de pozo cuadrado
    else:
        raise ValueError("Modelo no reconocido. Usa 'hs' o 'sw'.")

    if np.isinf(V):
        return -1.0  #Cuando V = infinito, exp(-inf) = 0, por lo tanto f(r) = -1
    
    beta = 1.0 / T_star            #Temperatura inversa reducida (beta * epsilon = 1 / T*)
    return np.exp(-beta * V) - 1.0 #Definición directa de la función de Mayer


#Calculamos el segundo coeficiente del virial B2* mediante integración numérica 1D
def calculate_B2(T_star, model="hs", sigma=1.0, epsilon=1.0, lam=1.5, num_points=20000):
    r_max = lam * sigma if model == "sw" else sigma                  #Alcance máximo donde f(r) es distinta de cero
    r_values = np.linspace(1e-5, r_max + 0.5 * sigma, num_points)    #Malla radial evitando r = 0
    integrand = np.array([
        (r**2) * mayer_function(r, T_star, model, sigma, epsilon, lam)
        for r in r_values
    ])                                                               #Evaluamos el integrando r^2 * f(r) en cada punto
    integral = np.trapezoid(integrand, r_values)                     #Integramos con la regla del trapecio de numpy
    B2 = -2.0 * np.pi * integral                                     #Factor geométrico en coordenadas esféricas
    return B2


#Estimamos el tercer coeficiente del virial B3* por Monte Carlo Uniforme (cúmulos de Mayer)
def monte_carlo_B3(T_star, model="hs", num_samples=300000, sigma=1.0, epsilon=1.0, lam=1.5):
    integral_sum = 0.0                                     #Acumulador para la suma de los productos f12*f23*f31
    box_limit = lam * sigma if model == "sw" else sigma    #Límite de la caja cúbica [-box_limit, box_limit]^3
    V_box = (2.0 * box_limit)**3                           #Volumen de la región de muestreo

    for _ in range(num_samples):
        r1 = np.zeros(3)                                           #Por simetría traslacional fijamos la partícula 1 en el origen
        r2 = np.random.uniform(-box_limit, box_limit, size=3)      #Coordenadas aleatorias uniformes para partícula 2
        r3 = np.random.uniform(-box_limit, box_limit, size=3)      #Coordenadas aleatorias uniformes para partícula 3
        
        r12 = np.linalg.norm(r1 - r2)                              #Distancia entre partícula 1 y 2
        r23 = np.linalg.norm(r2 - r3)                              #Distancia entre partícula 2 y 3
        r31 = np.linalg.norm(r3 - r1)                              #Distancia entre partícula 3 y 1
        
        f12 = mayer_function(r12, T_star, model, sigma, epsilon, lam) #Función de Mayer par 1-2
        f23 = mayer_function(r23, T_star, model, sigma, epsilon, lam) #Función de Mayer par 2-3
        f31 = mayer_function(r31, T_star, model, sigma, epsilon, lam) #Función de Mayer par 3-1
        
        integral_sum += f12 * f23 * f31                            #Acumulamos el diagrama cerrado de 3 cuerpos

    B3_estimate = -(1.0 / 3.0) * (V_box**2) * (integral_sum / num_samples) #Fórmula de integración Monte Carlo para B3*
    return B3_estimate


#Calculamos los valores analíticos exactos de B2* y B3* para tener referencia teórica
def exact_virial_coeffs(T_star, model="hs", lam=1.5):
    if model == "hs":
        B2_exact = (2.0 * np.pi) / 3.0               #Valor analítico exacto de B2* para esferas duras
        B3_exact = (5.0 * (np.pi**2)) / 18.0         #Valor analítico exacto de B3* para esferas duras
        return B2_exact, B3_exact
        
    elif model == "sw":
        x = np.exp(1.0 / T_star) - 1.0                                      #Factor de Mayer dentro del pozo
        B2_exact = ((2.0 * np.pi) / 3.0) * (1.0 - (lam**3 - 1.0) * x)       #Expresión exacta de B2* para pozo cuadrado
        
        #Coeficientes geométricos exactos de Kihara para B3* (válidos para 1 < lambda <= 2)
        c1 = lam**6 - 18.0*(lam**4) + 32.0*(lam**3) - 15.0
        c2 = 2.0*(lam**6) - 36.0*(lam**4) + 32.0*(lam**3) + 18.0*(lam**2) - 16.0
        c3 = 6.0*(lam**6) - 18.0*(lam**4) + 18.0*(lam**2) - 6.0
        B3_exact = ((np.pi**2) / 18.0) * (5.0 - c1*x - c2*(x**2) - c3*(x**3))
        return B2_exact, B3_exact
        
    else:
        raise ValueError("Modelo no reconocido. Usa 'hs' o 'sw'.")


######################################## SECCIÓN 2: Red inicial y Monte Carlo NVT #############################################

#Inicializamos las N partículas en una red cristalina FCC para evitar traslapes iniciales
def initialize_fcc(num_cells, rho_star, sigma=1.0):
    N = 4 * (num_cells**3)                          #Cada celda unitaria FCC contiene 4 partículas
    L = (N / rho_star)**(1.0 / 3.0) * sigma         #Longitud de la caja cúbica según la densidad deseada
    a = L / num_cells                               #Parámetro de red (lado de cada celda unitaria)
    
    #Coordenadas base de los 4 átomos dentro de una celda unitaria FCC
    basis = np.array([
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5]
    ]) * a
    
    positions = []                                  #Lista vacía para guardar las coordenadas de todas las esferas
    for ix in range(num_cells):                     #Recorremos celdas en eje X
        for iy in range(num_cells):                 #Recorremos celdas en eje Y
            for iz in range(num_cells):             #Recorremos celdas en eje Z
                origin = np.array([ix, iy, iz]) * a #Esquina inferior izquierda de la celda actual
                for b in basis:
                    positions.append(origin + b)    #Colocamos cada átomo de la base en la celda
                    
    return np.array(positions), L                   #Devolvemos matriz de posiciones (N x 3) y lado L


#Calculamos la energía de interacción de una partícula con todas las demás usando imagen mínima
def particle_energy(idx, pos_trial, positions, L, model="hs", sigma=1.0, epsilon=1.0, lam=1.5):
    dr = positions - pos_trial          #Vectores distancia desde pos_trial hacia todas las partículas
    dr = dr - L * np.rint(dr / L)       #Convención de imagen mínima (condiciones periódicas de frontera)
    r2 = np.sum(dr**2, axis=1)          #Distancias al cuadrado para ahorrar raíces cuadradas
    
    r2[idx] = (10.0 * L)**2             #Ignoramos la distancia de la partícula consigo misma
    
    if np.any(r2 < sigma**2):           #Si alguna distancia es menor a sigma, hay traslape duro
        return np.inf                   #Devolvemos energía infinita para rechazar el movimiento
    
    if model == "hs":
        return 0.0                      #En esferas duras sin traslape, la energía es cero
    elif model == "sw":
        num_in_well = np.sum(r2 < (lam * sigma)**2) #Contamos cuántos vecinos están dentro del pozo atractivo
        return -epsilon * num_in_well               #Cada vecino en el pozo aporta -epsilon a la energía
    else:
        raise ValueError("Modelo no reconocido. Usa 'hs' o 'sw'.")


#Ejecutamos un ciclo completo de Monte Carlo NVT (N intentos de desplazamiento aleatorio)
def mc_step_nvt(positions, L, T_star, delta_max, model="hs", sigma=1.0, epsilon=1.0, lam=1.5):
    N = len(positions)       #Número total de partículas en la caja
    accepted = 0             #Contador de movimientos aceptados en este ciclo
    beta = 1.0 / T_star      #Factor térmico inverso
    
    for _ in range(N):
        idx = np.random.randint(0, N)                                 #Elegimos una partícula al azar
        old_pos = positions[idx].copy()                               #Guardamos su posición actual por si se rechaza
        
        displacement = np.random.uniform(-delta_max, delta_max, size=3) #Desplazamiento aleatorio en 3D
        trial_pos = (old_pos + displacement) % L                        #Nueva posición aplicando frontera periódica [0, L)
        
        E_new = particle_energy(idx, trial_pos, positions, L, model, sigma, epsilon, lam) #Energía en nueva posición
        
        if np.isinf(E_new):
            continue  #Si hubo traslape duro, rechazamos de inmediato y pasamos al siguiente intento
            
        if model == "hs":
            positions[idx] = trial_pos  #En esferas duras sin traslape dE = 0, siempre se acepta
            accepted += 1
        else:
            #En pozo cuadrado aplicamos el criterio de aceptación de Metropolis-Hastings
            E_old = particle_energy(idx, old_pos, positions, L, model, sigma, epsilon, lam)
            dE = E_new - E_old          #Cambio de energía del sistema
            if dE <= 0.0 or np.random.rand() < np.exp(-beta * dE):
                positions[idx] = trial_pos #Aceptamos el movimiento
                accepted += 1
                
    return accepted / N  #Retornamos la fracción de movimientos aceptados


#Fase de termalización para llevar el sistema de la red cristalina al equilibrio fluido
def equilibrate_system(positions, L, T_star, n_cycles=2000, model="hs", sigma=1.0, epsilon=1.0, lam=1.5):
    delta_max = 0.1 * L  #Desplazamiento máximo inicial (10% del tamaño de la caja)
    for cycle in range(n_cycles):
        acc = mc_step_nvt(positions, L, T_star, delta_max, model, sigma, epsilon, lam)
        #Cada 20 ciclos ajustamos delta_max para mantener la tasa de aceptación entre 30% y 40%
        if (cycle + 1) % 20 == 0:
            if acc > 0.40:
                delta_max = min(0.5 * L, delta_max * 1.05)     #Si acepta mucho, aumentamos el paso
            elif acc < 0.30:
                delta_max = max(1e-4 * sigma, delta_max * 0.95) #Si rechaza mucho, reducimos el paso
    return delta_max


######################################## SECCIÓN 3: Cálculo de g(r) y análisis de bloques #####################################

#Calculamos las distancias entre todos los pares únicos (i < j) para llenar el histograma radial
def sample_pair_distances(positions, L, bin_edges):
    N = len(positions)
    counts = np.zeros(len(bin_edges) - 1, dtype=np.float64) #Vector acumulador para los bines del histograma
    r_max = bin_edges[-1]                                   #Radio máximo de corte (L / 2)
    
    for i in range(N - 1):
        dr = positions[i + 1:] - positions[i]       #Vectores hacia todas las partículas posteriores j > i
        dr = dr - L * np.rint(dr / L)               #Imagen mínima periódica
        dist = np.linalg.norm(dr, axis=1)           #Distancias euclidianas entre pares
        
        valid_dist = dist[dist < r_max]             #Filtramos solo distancias dentro de la esfera inscrita r < L/2
        hist_i, _ = np.histogram(valid_dist, bins=bin_edges) #Clasificamos las distancias en sus bines
        counts += hist_i                            #Sumamos al conteo total de esta configuración
        
    return counts


#Ejecutamos la etapa de producción dividiendo en bloques para obtener g(r) y su incertidumbre
def compute_rdf_production_blocks(positions, L, T_star, delta_max, n_prod_cycles=6000,
                                  sample_every=10, n_blocks=6, dr=0.02, model="hs",
                                  sigma=1.0, epsilon=1.0, lam=1.5):
    N = len(positions)
    rho = N / (L**3)                                        #Densidad numérica del sistema
    
    r_max = 0.5 * L                                         #Distancia máxima válida sin repetir imágenes periódicas
    num_bins = int(r_max / dr)                              #Número de capas esféricas de espesor dr
    bin_edges = np.linspace(0.0, num_bins * dr, num_bins + 1) #Bordes de cada bin radial
    r_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])      #Centros de cada bin radial
    
    #Volumen de cada cascarón esférico: (4/3)*pi*(r_ext^3 - r_int^3)
    shell_volumes = (4.0 / 3.0) * np.pi * (bin_edges[1:]**3 - bin_edges[:-1]**3)
    #Conteo esperado en un gas ideal a la misma densidad para normalizar
    ideal_counts = 0.5 * N * rho * shell_volumes
    
    cycles_per_block = n_prod_cycles // n_blocks            #Ciclos MC asignados a cada bloque independiente
    g_blocks = []                                           #Lista para guardar la g(r) de cada bloque
    
    for _ in range(n_blocks):
        hist_block = np.zeros(num_bins, dtype=np.float64)   #Histograma exclusivo del bloque actual
        n_samples_block = 0                                 #Contador de configuraciones muestreadas en el bloque
        
        for cycle in range(cycles_per_block):
            mc_step_nvt(positions, L, T_star, delta_max, model, sigma, epsilon, lam)
            
            #Muestreamos cada 'sample_every' ciclos para evitar correlación entre configuraciones
            if (cycle + 1) % sample_every == 0:
                hist_block += sample_pair_distances(positions, L, bin_edges)
                n_samples_block += 1
                
        avg_counts_block = hist_block / n_samples_block     #Promedio de pares por muestra en este bloque
        g_block = avg_counts_block / ideal_counts           #Normalización para obtener g(r) del bloque
        g_blocks.append(g_block)
        
    g_blocks = np.array(g_blocks)                           #Convertimos lista de bloques a matriz numpy
    g_mean = np.mean(g_blocks, axis=0)                      #Promedio global de g(r) sobre toda la producción
    
    return r_centers, g_mean, g_blocks


######################################## SECCIÓN 4: Mínimos Cuadrados y Presión del Virial ####################################

#Extrapola g(r) hacia el límite por la derecha r -> r_contact+ mediante mínimos cuadrados
def extrapolate_contact_right(r_centers, g_r, r_contact, n_fit_points=5, poly_deg=1):
    mask = r_centers > r_contact                #Seleccionamos bines estrictamente a la derecha de la discontinuidad
    r_sub = r_centers[mask][:n_fit_points]      #Tomamos los primeros n_fit_points bines cercanos al contacto
    g_sub = g_r[mask][:n_fit_points]            #Valores de g(r) en esos bines
    
    x_fit = r_sub - r_contact                   #Desplazamos el origen a r_contact para evaluar directo en x = 0
    coeffs = np.polyfit(x_fit, g_sub, deg=poly_deg) #Ajuste polinomial por mínimos cuadrados
    g_contact_plus = coeffs[-1]                 #El término independiente coeffs[-1] es g(r_contact+)
    
    return max(0.0, g_contact_plus)             #Evitamos valores negativos no físicos por ruido estadístico


#Calcula el factor de compresibilidad Z y la presión reducida P* desde g(r) usando el teorema del virial
def compute_eos_virial_mc(r_centers, g_r, rho_star, T_star, model="hs",
                          sigma=1.0, lam=1.5, n_fit_points=5, poly_deg=1):
    #Extrapola el valor de contacto en el núcleo duro r = sigma+
    g_sigma_plus = extrapolate_contact_right(
        r_centers, g_r, r_contact=sigma, n_fit_points=n_fit_points, poly_deg=poly_deg
    )
    
    if model == "hs":
        Z = 1.0 + (2.0 * np.pi / 3.0) * rho_star * g_sigma_plus #Ecuación del virial para esferas duras
        P_star = Z * rho_star                                   #Presión reducida P* = P*sigma^3 / (k_B*T)
        return Z, P_star, g_sigma_plus, 0.0
        
    elif model == "sw":
        #Extrapola también el salto en el borde exterior del pozo r = (lambda*sigma)+
        g_lam_plus = extrapolate_contact_right(
            r_centers, g_r, r_contact=lam * sigma, n_fit_points=n_fit_points, poly_deg=poly_deg
        )
        attr_factor = (lam**3) * (np.exp(1.0 / T_star) - 1.0)   #Factor térmico de atracción del pozo
        Z = 1.0 + (2.0 * np.pi / 3.0) * rho_star * (g_sigma_plus - attr_factor * g_lam_plus)
        P_star = Z * rho_star * T_star                          #Presión reducida P* = P*sigma^3 / epsilon
        return Z, P_star, g_sigma_plus, g_lam_plus
        
    else:
        raise ValueError("Modelo no reconocido. Usa 'hs' o 'sw'.")


#Calcula Z, P* y sus incertidumbres estándar (+/- 1 sigma) evaluando cada bloque independiente
def compute_eos_with_error(r_centers, g_mean, g_blocks, rho_star, T_star, model="hs",
                           sigma=1.0, lam=1.5, n_fit_points=5, poly_deg=1):
    Z_mean, P_mean, g_sig, g_lam = compute_eos_virial_mc(
        r_centers, g_mean, rho_star, T_star, model=model,
        sigma=sigma, lam=lam, n_fit_points=n_fit_points, poly_deg=poly_deg
    )
    
    n_blocks = len(g_blocks)
    Z_block_vals = np.zeros(n_blocks)   #Vector para guardar la Z de cada bloque
    P_block_vals = np.zeros(n_blocks)   #Vector para guardar la P* de cada bloque
    
    for b in range(n_blocks):
        Zb, Pb, _, _ = compute_eos_virial_mc(
            r_centers, g_blocks[b], rho_star, T_star, model=model,
            sigma=sigma, lam=lam, n_fit_points=n_fit_points, poly_deg=poly_deg
        )
        Z_block_vals[b] = Zb
        P_block_vals[b] = Pb
        
    #Error estándar de la media entre bloques: desviación estándar / sqrt(número de bloques)
    Z_err = np.std(Z_block_vals, ddof=1) / np.sqrt(n_blocks)
    P_err = np.std(P_block_vals, ddof=1) / np.sqrt(n_blocks)
    
    return Z_mean, Z_err, P_mean, P_err, g_sig, g_lam


######################################## SECCIÓN 5: Barrido de densidades y ajuste ponderado ##################################

#Bucle externo: recorre las densidades rho* ejecutando una simulación MC NVT independiente por punto
def run_isotherm_sweep_errors(densities, T_star, num_cells=3, n_eq_cycles=2000,
                              n_prod_cycles=6000, sample_every=10, n_blocks=6,
                              dr=0.02, model="hs", sigma=1.0, epsilon=1.0, lam=1.5):
    Z_list, Z_err_list = [], []     #Listas para almacenar Z y su barra de error en cada densidad
    P_list, P_err_list = [], []     #Listas para almacenar P* y su barra de error en cada densidad
    sample_rdf = None               #Variable para guardar un ejemplo de g(r) a densidad intermedia
    
    print(f"\n--- Barrido de isoterma con bloques: modelo='{model.upper()}', T*={T_star} ---")
    for rho_star in densities:
        #Inicializamos red FCC para la densidad actual
        positions, L = initialize_fcc(num_cells, rho_star, sigma)
        
        #Termalizamos el sistema
        delta_opt = equilibrate_system(
            positions, L, T_star, n_cycles=n_eq_cycles,
            model=model, sigma=sigma, epsilon=epsilon, lam=lam
        )
        
        #Corremos producción y calculamos g(r) por bloques
        r_centers, g_mean, g_blocks = compute_rdf_production_blocks(
            positions, L, T_star, delta_opt, n_prod_cycles=n_prod_cycles,
            sample_every=sample_every, n_blocks=n_blocks, dr=dr,
            model=model, sigma=sigma, epsilon=epsilon, lam=lam
        )
        
        #Obtenemos presión y error estándar
        Z, Z_err, P_star, P_err, g_sig, _ = compute_eos_with_error(
            r_centers, g_mean, g_blocks, rho_star, T_star, model=model,
            sigma=sigma, lam=lam, n_fit_points=5, poly_deg=1
        )
        
        Z_list.append(Z)
        Z_err_list.append(Z_err)
        P_list.append(P_star)
        P_err_list.append(P_err)
        
        #Guardamos g(r) de rho* = 0.45 para graficarla como ejemplo estructural
        if np.isclose(rho_star, 0.45, atol=0.06):
            sample_rdf = (rho_star, r_centers, g_mean)
            
        print(f"rho* = {rho_star:.2f} | g(sigma+) = {g_sig:.3f} | Z_MC = {Z:.4f} +/- {Z_err:.4f} | P*_MC = {P_star:.4f} +/- {P_err:.4f}")
        
    return (np.array(Z_list), np.array(Z_err_list),
            np.array(P_list), np.array(P_err_list), sample_rdf)


#Extrae B2* y B3* desde los datos simulados Z_MC mediante mínimos cuadrados ponderados (w = 1/sigma_Y)
def extract_virial_weighted(densities, Z_mc, Z_err, rho_max_fit=0.35):
    mask = (densities > 0.0) & (densities <= rho_max_fit) #Filtramos solo el régimen diluido (rho* <= 0.35)
    rho_fit = densities[mask]
    Z_fit = Z_mc[mask]
    Z_err_fit = Z_err[mask]
    
    Y_virial = (Z_fit - 1.0) / rho_fit              #Variable linealizada: Y = (Z - 1)/rho* = B2* + B3* * rho*
    Y_err = np.maximum(Z_err_fit / rho_fit, 1e-6)   #Propagación de error: sigma_Y = sigma_Z / rho*
    weights = 1.0 / Y_err                           #Pesos inversamente proporcionales a la incertidumbre
    
    #Ajuste lineal ponderado con cov=True para obtener matriz de covarianza
    coeffs, cov_matrix = np.polyfit(rho_fit, Y_virial, deg=1, w=weights, cov=True)
    B3_extracted = coeffs[0]                        #Pendiente de la recta = B3*
    B2_extracted = coeffs[1]                        #Ordenada al origen = B2*
    B3_err = np.sqrt(cov_matrix[0, 0])              #Incertidumbre de B3* desde la diagonal de covarianza
    B2_err = np.sqrt(cov_matrix[1, 1])              #Incertidumbre de B2* desde la diagonal de covarianza
    
    return B2_extracted, B2_err, B3_extracted, B3_err, rho_fit, Y_virial, Y_err


######################################## SECCIÓN 6: Ejecución Principal y Guardado de Resultados ############################

if __name__ == "__main__":
    np.random.seed(42)  #Fijamos la semilla para que los números aleatorios sean reproducibles

    num_cells_sim = 3   #Número de celdas FCC por eje -> N = 4 * 3^3 = 108 partículas
    n_bloques = 6       #6 bloques de 1000 ciclos = 6000 ciclos de producción por densidad
    rho_corte = 0.35    #Densidad máxima incluida en el ajuste lineal del virial

    #Arreglo de densidades reducidas (mayor resolución en baja densidad para el ajuste lineal)
    densidades_sim = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.55, 0.65, 0.75])

    #------------------------------------ CASO A: Potencial de Esferas Duras (HS) ------------------------------------
    T_hs = 1.0                                                          #Temperatura de referencia (HS es atérmico)
    B2_hs_val = calculate_B2(T_hs, model="hs")                          #Calculamos B2* por integración 1D
    B3_hs_val = monte_carlo_B3(T_hs, model="hs", num_samples=300000)    #Calculamos B3* por Monte Carlo de cúmulos

    #Corremos el barrido completo de la isoterma de Esferas Duras
    Z_mc_hs, Z_err_hs, P_mc_hs, P_err_hs, rdf_hs = run_isotherm_sweep_errors(
        densidades_sim, T_star=T_hs, num_cells=num_cells_sim,
        n_eq_cycles=2000, n_prod_cycles=6000, sample_every=10,
        n_blocks=n_bloques, dr=0.02, model="hs"
    )

    #Extraemos B2* y B3* ajustando la zona diluida de Z_MC y obtenemos los valores analíticos exactos
    B2_fit_hs, dB2_hs, B3_fit_hs, dB3_hs, rho_dil_hs, Y_dil_hs, Y_err_hs = extract_virial_weighted(
        densidades_sim, Z_mc_hs, Z_err_hs, rho_max_fit=rho_corte
    )
    B2_ex_hs, B3_ex_hs = exact_virial_coeffs(T_hs, model="hs")

    #------------------------------------ CASO B: Potencial de Pozo Cuadrado (SW) ------------------------------------
    T_sw = 2.0                                                                      #Isoterma supercrítica elegida (T* > Tc* ~ 1.22)
    lam_sw = 1.5                                                                    #Alcance del pozo atractivo (1.5 * sigma)
    B2_sw_val = calculate_B2(T_sw, model="sw", lam=lam_sw)                          #Calculamos B2*(T*) por integración 1D
    B3_sw_val = monte_carlo_B3(T_sw, model="sw", num_samples=300000, lam=lam_sw)    #Calculamos B3*(T*) por Monte Carlo

    #Corremos el barrido completo de la isoterma de Pozo Cuadrado
    Z_mc_sw, Z_err_sw, P_mc_sw, P_err_sw, rdf_sw = run_isotherm_sweep_errors(
        densidades_sim, T_star=T_sw, num_cells=num_cells_sim,
        n_eq_cycles=2000, n_prod_cycles=6000, sample_every=10,
        n_blocks=n_bloques, dr=0.02, model="sw", lam=lam_sw
    )

    #Extraemos B2* y B3* desde Z_MC y obtenemos los valores analíticos exactos de Kihara
    B2_fit_sw, dB2_sw, B3_fit_sw, dB3_sw, rho_dil_sw, Y_dil_sw, Y_err_sw = extract_virial_weighted(
        densidades_sim, Z_mc_sw, Z_err_sw, rho_max_fit=rho_corte
    )
    B2_ex_sw, B3_ex_sw = exact_virial_coeffs(T_sw, model="sw", lam=lam_sw)

    #Guardamos todos los resultados numéricos en un archivo comprimido para la visualización
    np.savez(
        "datos_simulacion_mc.npz",
        num_cells_sim=num_cells_sim, rho_corte=rho_corte, densidades_sim=densidades_sim,
        T_hs=T_hs, B2_hs_val=B2_hs_val, B3_hs_val=B3_hs_val,
        Z_mc_hs=Z_mc_hs, Z_err_hs=Z_err_hs, P_mc_hs=P_mc_hs, P_err_hs=P_err_hs,
        rdf_hs_rho=rdf_hs[0], rdf_hs_r=rdf_hs[1], rdf_hs_g=rdf_hs[2],
        B2_fit_hs=B2_fit_hs, dB2_hs=dB2_hs, B3_fit_hs=B3_fit_hs, dB3_hs=dB3_hs,
        rho_dil_hs=rho_dil_hs, Y_dil_hs=Y_dil_hs, Y_err_hs=Y_err_hs,
        B2_ex_hs=B2_ex_hs, B3_ex_hs=B3_ex_hs,
        T_sw=T_sw, lam_sw=lam_sw, B2_sw_val=B2_sw_val, B3_sw_val=B3_sw_val,
        Z_mc_sw=Z_mc_sw, Z_err_sw=Z_err_sw, P_mc_sw=P_mc_sw, P_err_sw=P_err_sw,
        rdf_sw_rho=rdf_sw[0], rdf_sw_r=rdf_sw[1], rdf_sw_g=rdf_sw[2],
        B2_fit_sw=B2_fit_sw, dB2_sw=dB2_sw, B3_fit_sw=B3_fit_sw, dB3_sw=dB3_sw,
        rho_dil_sw=rho_dil_sw, Y_dil_sw=Y_dil_sw, Y_err_sw=Y_err_sw,
        B2_ex_sw=B2_ex_sw, B3_ex_sw=B3_ex_sw
    )
    print("\nResultados guardados en: 'datos_simulacion_mc.npz'.")