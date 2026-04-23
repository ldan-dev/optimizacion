¡Excelente! Ahora que tengo acceso a las instrucciones del examen y a los datos de la nube de puntos, puedo resolver los tres reactivos de manera detallada, aplicando la teoría y los métodos numéricos de tus materiales de clase.

Aquí tienes la resolución estructurada del **Parcial de Optimización**:

---

### Reactivo 1 (Básico): Criterios para el Tamaño de Paso (Line Search)

Basado en los fundamentos de optimización sin restricciones discutidos en clase, cuando un algoritmo determina una dirección de descenso, debe decidir la longitud del paso $\alpha_k$. Los cinco criterios o condiciones matemáticas para asegurar un paso válido son:

1.  **Condición de Descenso Suficiente (Armijo):** $f(x_k + \alpha_k p_k) \le f(x_k) + c_1 \alpha_k \nabla f(x_k)^T p_k$. Asegura que la función objetivo realmente disminuya de forma proporcional al tamaño del paso y a la pendiente inicial.
2.  **Condición de Curvatura:** $\nabla f(x_k + \alpha_k p_k)^T p_k \ge c_2 \nabla f(x_k)^T p_k$. Evita que el algoritmo tome pasos excesivamente cortos, obligando a que la pendiente en el nuevo punto sea significativamente mayor (más plana) que en el punto anterior.
3.  **Condiciones de Wolfe:** Es la unión de las dos condiciones anteriores. Garantiza que el algoritmo converge al mínimo al evitar rechazar pasos largos que sean buenos y pasos cortos que no aporten progreso.
4.  **Condiciones Fuertes de Wolfe:** Añade un valor absoluto a la condición de curvatura ($|\nabla f(x_k + \alpha_k p_k)^T p_k| \le c_2 |\nabla f(x_k)^T p_k|$). Obliga a que la derivada direccional en el nuevo punto esté muy cerca de cero. Es crucial para que las aproximaciones de la matriz Hessiana en los métodos Cuasi-Newton (como BFGS) sigan siendo definidas positivas.
5.  **Condiciones de Goldstein:** $f(x_k) + (1 - c)\alpha_k \nabla f(x_k)^T p_k \le f(x_k + \alpha_k p_k) \le f(x_k) + c\alpha_k \nabla f(x_k)^T p_k$. Establece simultáneamente un límite superior e inferior para el tamaño del paso aceptable.

**Método propuesto distinto al backtracking:**
Para funciones de forma cuadrática, en lugar de utilizar una búsqueda lineal iterativa (backtracking), se puede implementar el **cálculo analítico exacto del tamaño de paso**. Como se utiliza en el método de Gradiente Conjugado, el tamaño de paso ideal $\alpha_k$ que minimiza exactamente la función a lo largo de la dirección de búsqueda $p_k$ se calcula directamente con la fórmula: $\alpha_k = \frac{p_k^T g_k}{p_k^T A p_k}$. Esto es computacionalmente más eficiente ya que no requiere reevaluar la función múltiples veces en un bucle.

---

### Reactivo 2 (Intermedio): Dirección de Máximo Descenso

**1. Expansión de Taylor de primer orden:**
La aproximación de Taylor de primer orden de la función evaluada en un punto posterior a un paso $\alpha$ en la dirección $p$ (o $d$) es:
$f(x_k + \alpha p) \approx f(x_k) + \alpha p^T \nabla f(x_k)$ (más un error de $O(\epsilon^2)$).

**2. Minimización del error:**
*   **Para un error de orden $O(1)$:** Queremos encontrar la dirección de descenso $p$ (sujeto a que $||p||=1$) que minimice el término direccional $p^T \nabla f(x_k)$. Utilizando la definición del producto punto:
    $p^T \nabla f(x_k) = ||p|| \cdot ||\nabla f(x_k)|| \cos(\theta) = ||\nabla f(x_k)|| \cos(\theta)$.
    Para que este valor sea el mínimo posible (el más negativo), el coseno debe ser $-1$, lo que ocurre cuando $\theta = 180^\circ$. Por lo tanto, la dirección que minimiza es estrictamente opuesta al gradiente: $p = -\frac{\nabla f(x_k)}{||\nabla f(x_k)||}$.
*   **Para un error de orden $O(2)$:** Si incluimos la matriz Hessiana para modelos de segundo orden ($f(x_k + p) \approx f(x_k) + \nabla f(x_k)^T p + \frac{1}{2} p^T \nabla^2 f(x_k) p$), la dirección que minimiza analíticamente esa parábola multidimensional es la dirección de Newton: $p = -(\nabla^2 f(x_k))^{-1} \nabla f(x_k)$.

**3. Justificación Geométrica:**
Geométricamente, el vector gradiente $\nabla f(x_k)$ siempre es ortogonal a las curvas de nivel de la función y apunta hacia la dirección de crecimiento más empinado. Al tomar la dirección $p$ con un ángulo de $180^\circ$ respecto al gradiente ($-\nabla f(x_k)$), estamos cruzando las curvas de nivel ortogonalmente en el sentido de descenso más pronunciado hacia el "valle" de la función.

---

### Reactivo 3 (Avanzado): Calibración del Sensor LiDAR

Con base en los datos del archivo `point_cloud_with_background (2).csv` y las instrucciones, formulamos el problema de la siguiente manera:

#### 1. Segmentación (Umbralización)
Al analizar los datos del archivo CSV provisto, observamos que los puntos correspondientes al fondo (que están agrupados masivamente al final del archivo) tienen una intensidad exacta de `100.0`. En contraste, los puntos iniciales tienen valores de intensidad altos y variables, en el rango de `680.0` hasta `1000.0`.
*   **Selección del umbral y supuestos:** Asumimos que la distribución de intensidades es estrictamente bimodal. Debido a que la diferencia ("reflectividad") es numéricamente drástica, seleccionaría un umbral intermedio (por ejemplo, $I_{th} = 500$). Todo punto con $I > 500$ se clasifica como *target*, y los puntos con $I \le 500$ se descartan como ruido de fondo.
*   **Validación:** Validaría la segmentación proyectando gráficamente (en un entorno como Python) exclusivamente los puntos filtrados. Se debe confirmar visualmente que los puntos formen tres aglomeraciones densas en el espacio, aisladas unas de otras.

#### 2. Clusterización mediante k-means
*   **Por qué $k=3$ es adecuado:** Físicamente, la formulación del problema indica que hay "tres targets circulares sólidos" instalados.
*   **Qué representan los centroides $c_i$:** Representan las coordenadas 3D $(x,y,z)$ estimadas del centro geométrico de cada uno de los tres discos reflectivos, medidos en el sistema de referencia *local y descalibrado* del LiDAR.
*   **Limitaciones:** Si la segmentación dejó puntos "atípicos" (outliers con alta reflectividad), k-means desviará el centroide para intentar abarcarlos. Además, k-means asume clusters esféricos, y dependiendo del ángulo de escaneo, los discos podrían verse como elipses sesgadas.

#### 3. Calibración mediante rotaciones en 3D
*   **Formulación del problema de optimización:**
    Se busca encontrar el vector de variables continuas reales $x = [\phi, \theta, \psi]^T$ que minimice la diferencia entre los centroides observados rotados y la máscara de referencia $M$.
    **$\min_{\phi, \theta, \psi} J(\phi, \theta, \psi) = \sum_{i=1}^3 \left\| R(\phi, \theta, \psi) c_i - c_{ref_i} \right\|^2$**.
    (Nota: Se debe garantizar que cada centroide observado $c_i$ se asigne correctamente a su correspondiente $c_{ref_i}$. Esto puede manejarse como un problema de codificación de dominio permutado (Lexicográfico) probando las combinaciones posibles para el menor error).
*   **Proponer un método de minimización:**
    Dado que la función objetivo es no lineal continua e incluye productos trigonométricos complejos de tres ángulos, calcular e invertir la matriz Hessiana exacta sería costoso o inestable. Propongo utilizar un **Método Cuasi-Newton (BFGS)**. BFGS requerirá únicamente la función objetivo y su gradiente (o lo aproximará numéricamente) y construirá una aproximación de la Hessiana $O(n^2)$, resultando extremadamente eficiente y preciso para este tipo de regresión no lineal de calibración geométrica. Esto se puede implementar en Python usando la librería recomendada en clase `scipy.optimize`.
*   **Uso de la máscara M:**
    La máscara proporciona el "ground truth". Actúa como los vectores constantes que "jalan" la rotación hacia la posición ideal durante el cálculo de la función de pérdida $J$.
*   **Convexidad y Mínimos Locales:**
    Esta función objetivo **no es convexa**. Las matrices de rotación $R_x, R_y, R_z$ introducen senos y cosenos de las variables $\phi, \theta, \psi$, lo que significa que el paisaje topológico multidimensional de $J$ tendrá ondulaciones y múltiples **mínimos locales**. La calibración podría atorarse en una rotación errónea (por ejemplo, si la nube queda al revés). Un requisito estricto para la robustez del algoritmo BFGS en este caso será proveer una "condición inicial" ($x_0$) que sea una suposición razonablemente cercana a la realidad para asegurar la convergencia al mínimo global.