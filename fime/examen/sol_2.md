¡Hola Daniel! [cite_start]Veo el documento de tu Parcial de Optimización correspondiente a la Licenciatura en Ingeniería de Datos e Inteligencia Artificial[cite: 1, 2]. 

[cite_start]Considerando que la hora de entrega límite es a las 16:00 hrs de mañana, 23/04/2026[cite: 4], estamos a muy buen tiempo para completarlo. [cite_start]Como las instrucciones permiten entregar el desarrollo completo, el código y las figuras dentro de un archivo notebook[cite: 5], podemos armar todo estructuradamente utilizando Python y bibliotecas de tu dominio como NumPy para la clusterización y las matrices de rotación.

Aquí tienes un desglose de los problemas a resolver:

* [cite_start]**Reactivo 1 (Básico):** Se requiere discutir cinco criterios de optimización y explicar cómo afectan la búsqueda de mejores valores de la función objetivo[cite: 6, 7]. 
    * [cite_start]Además, debes proponer y justificar un método para el cálculo del tamaño de paso que sea distinto al backtracking[cite: 8].
* [cite_start]**Reactivo 2 (Intermedio):** El objetivo es definir y demostrar la dirección de máximo descenso para una función escalar diferenciable $f(x)$ en un punto $x_k$[cite: 9, 10].
    * [cite_start]El desarrollo analítico debe partir de la expansión de Taylor de primer orden de $f(x)$[cite: 11].
    * [cite_start]Es necesario demostrar cuáles direcciones $d$ minimizan la expresión $f(x_k + \alpha d)$ cuando se consideran errores de orden $O(1)$ y $O(2)$[cite: 12].
    * [cite_start]Se te pide incluir una justificación geométrica que explique por qué las direcciones propuestas corresponden al máximo descenso[cite: 13].
* [cite_start]**Reactivo 3 (Avanzado):** Consiste en formular un problema de optimización para calibrar un sensor LiDAR, con el fin de alinear una nube de puntos 3D con una máscara de referencia de tres targets ideales[cite: 14, 15, 16, 17, 30].
    * [cite_start]La primera etapa del problema exige segmentar los targets mediante una umbralización empírica basada en la intensidad[cite: 31, 34, 35].
    * [cite_start]La segunda etapa busca agrupar los puntos y obtener sus centroides utilizando el algoritmo k-means para $k=3$[cite: 32, 41, 42, 45].
    * [cite_start]La tercera etapa requiere ajustar la orientación del sensor (Roll, Pitch, Yaw) mediante matrices de rotación en 3D[cite: 33, 49, 50, 51, 53, 55]. 
    * [cite_start]Finalmente, debes proponer un método para minimizar la función de costo $J(\phi, \theta, \psi)$ y discutir si el problema es convexo y susceptible a mínimos locales[cite: 64, 66, 68].

¿Por cuál reactivo te gustaría empezar? Podemos desarrollar las demostraciones de Taylor primero (Reactivo 2), o si prefieres, ir directo a estructurar el código y la función de costo para el problema del LiDAR (Reactivo 3).

---------

¡Perfecto, Daniel! [cite_start]Vamos a resolver el **Reactivo 1 (Básico 0.20)**[cite: 6]. 

[cite_start]Dado que el problema te pide discutir los criterios de optimización enfocados en cómo afectan la búsqueda de la función objetivo [cite: 7] [cite_start]y luego te pide proponer un método de cálculo de tamaño de paso distinto al *backtracking*[cite: 8], los cinco criterios a los que hace referencia la literatura clásica de optimización numérica (como Nocedal & Wright) son las condiciones para aceptar la longitud de paso en algoritmos de búsqueda lineal.

Aquí tienes el desarrollo estructurado para que puedas integrarlo fácilmente en tu PDF o notebook.

### [cite_start]1. Discusión de los cinco criterios de optimización [cite: 7]

[cite_start]El uso de criterios adecuados para elegir el tamaño de paso $\alpha_k$ es fundamental, ya que evita que el algoritmo salte el mínimo o se estanque dando pasos infinitamente pequeños[cite: 7].

1.  **Condición de Descenso Suficiente (Condición de Armijo):**
    Establece que el tamaño de paso debe garantizar que la función objetivo disminuya en una cantidad proporcional a la longitud de paso y al gradiente en ese punto.
    * [cite_start]**Cómo afecta la búsqueda:** Impulsa la optimización al asegurar que cada iteración realmente mejore (reduzca) el valor de la función objetivo, evitando pasos que solo ofrezcan mejoras marginales o que aumenten el valor de la función[cite: 7]. Matemáticamente, exige que $f(x_k + \alpha p_k) \leq f(x_k) + c_1 \alpha \nabla f(x_k)^T p_k$, con $c_1 \in (0,1)$.
2.  **Condición de Curvatura:**
    Requiere que la pendiente de la función en el nuevo punto sea mayor (menos negativa) que una fracción de la pendiente inicial en la dirección de búsqueda.
    * [cite_start]**Cómo afecta la búsqueda:** Previene que el algoritmo tome pasos inaceptablemente pequeños[cite: 7]. [cite_start]Obliga al optimizador a avanzar lo suficiente hasta llegar a una zona donde la función empiece a aplanarse, acercándose al mínimo local a lo largo de la dirección de búsqueda[cite: 7].
3.  **Condiciones de Wolfe (Armijo + Curvatura):**
    Es la combinación directa de los dos criterios anteriores.
    * [cite_start]**Cómo afecta la búsqueda:** Equilibra la búsqueda al garantizar dos cosas simultáneamente: que la función disminuya lo suficiente y que el paso sea lo bastante grande para lograr un progreso significativo[cite: 7]. Esto es crucial para algoritmos quasi-Newton (como BFGS), ya que asegura que la aproximación de la matriz Hessiana se mantenga definida positiva.
4.  **Condiciones Fuertes de Wolfe (Strong Wolfe Conditions):**
    Similar a las condiciones de Wolfe, pero restringe el valor absoluto del gradiente direccional en el nuevo punto.
    * [cite_start]**Cómo afecta la búsqueda:** Impulsa una búsqueda más rigurosa al obligar que el nuevo gradiente sea cercano a cero, lo que significa que el punto elegido está muy cerca del mínimo exacto a lo largo de esa línea unidimensional[cite: 7]. Evita que el algoritmo acepte puntos que, aunque cumplen con la curvatura, todavía tienen una pendiente positiva muy pronunciada.
5.  **Condiciones de Goldstein:**
    Consiste en imponer dos cotas (una superior y una inferior) al valor de la función, basadas en proyecciones lineales.
    * [cite_start]**Cómo afecta la búsqueda:** Al igual que las condiciones de Wolfe, controla la convergencia asegurando un descenso suficiente y acotando el paso por debajo para evitar avances microscópicos[cite: 7]. Suele ser muy eficiente empujando la convergencia en métodos de tipo Newton, aunque puede ser menos estricto que Wolfe cerca del mínimo.

---

### [cite_start]2. Propuesta y Justificación del Método de Tamaño de Paso [cite: 8]

[cite_start]Dado que se requiere un método **distinto al backtracking**[cite: 8], propongo el siguiente:

[cite_start]**Método propuesto:** Algoritmo de Búsqueda Lineal con Interpolación Cúbica basado en las Condiciones Fuertes de Wolfe[cite: 8].

[cite_start]**Justificación de su implementación:** [cite: 8]
El *backtracking* clásico suele basarse únicamente en la Condición de Armijo. Su desventaja es que, si el paso inicial es malo, simplemente lo reduce iterativamente (por ejemplo, dividiéndolo a la mitad) y se conforma con el primer valor que cumple el descenso suficiente. Esto puede resultar en tamaños de paso muy conservadores (pequeños), haciendo que el algoritmo tarde muchas más iteraciones en converger.

Al implementar un método de **Interpolación Cúbica con Condiciones de Wolfe**:
1.  **Aprovecha la información del gradiente:** Utilizamos no solo el valor de la función $f(x)$, sino también su derivada direccional $\nabla f(x)^T p_k$. Con estos datos en dos puntos distintos, podemos modelar la función a lo largo de la dirección de búsqueda como un polinomio cúbico.
2.  **Encuentra mejores mínimos:** El mínimo de este polinomio cúbico nos da una excelente aproximación analítica del tamaño de paso óptimo $\alpha$, acercándonos de manera mucho más exacta al fondo del valle en una sola iteración, en lugar de solo acortar el paso "a ciegas".
3.  **Garantía geométrica y matemática:** Al exigir las condiciones fuertes de Wolfe, aseguramos convergencia global para funciones suaves y garantizamos el funcionamiento de métodos avanzados (como los que seguro verás al programar tu solver). 

¿Qué te parece este enfoque teórico? Si estás de acuerdo, podemos pasar al **Reactivo 2**, donde entraremos de lleno a la expansión de Taylor y a demostrar la dirección del gradiente en $O(1)$ y $O(2)$.

