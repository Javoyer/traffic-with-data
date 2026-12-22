# El tráfico con datos

[Read it in English](README.md)

Diez cuadernos que explican la física de un atasco con los datos de una competición de Kaggle. Empiezan por lo que mide un detector de carretera, construyen un modelo de una autopista entera y acaban donde la física ya no tiene respuesta.

[![Una cola animada: nace en un cuello de botella, crece hacia atrás y se deshace](figures/es/cap3-cola.gif)](notebooks/es/03_conservacion_y_ondas.ipynb)

Se puede leer todo aquí, en GitHub, sin instalar nada. **[Empieza por el capítulo 0](notebooks/es/00_indice.ipynb)** o ve directo a una pregunta:

| | Capítulo | La pregunta |
|---|---|---|
| 1 | [La carretera y sus datos](notebooks/es/01_carretera_y_datos.ipynb) | ¿Qué ve un detector y qué aspecto tiene una cola? |
| 2 | [El diagrama fundamental](notebooks/es/02_diagrama_fundamental.ipynb) | ¿Cuántos coches pasan cuando la carretera se llena? |
| 3 | [Conservación y ondas](notebooks/es/03_conservacion_y_ondas.ipynb) | ¿Por qué una cola crece hacia atrás? |
| 4 | [El gemelo](notebooks/es/04_gemelo.ipynb) | ¿Puede un modelo sencillo copiar una autopista entera? |
| 5 | [Rellenar lo borrado](notebooks/es/05_rellenar_lo_borrado.ipynb) | Falta una lectura: ¿qué habría marcado? |
| 6 | [Predecir la cola](notebooks/es/06_predecir_la_cola.ipynb) | Son las 17:00: ¿qué tramos estarán atascados a las 17:30? |
| 7 | [Los viajes](notebooks/es/07_viajes.ipynb) | ¿De dónde vienen los coches y a dónde van? |
| 8 | [Dónde se acaba la física](notebooks/es/08_donde_se_acaba_la_fisica.ipynb) | ¿Qué no puede saber ningún modelo? |
| 9 | [Lo mejor de los dos mundos](notebooks/es/09_dos_mundos.ipynb) | ¿Qué ve una red neuronal que la física no ve? |

Están escritos para quien empieza una carrera de física, informática o matemáticas. Hace falta cálculo de primer curso, algo de álgebra lineal y saber leer Python.

Si prefieres verlo, [La carretera de pizarra](https://javoyer.github.io/blackboard-highway/?lang=es) cuenta la misma física como una historia interactiva.

## La competición

Los datos son de la competición [2026 IEEE Big Data, Traffic Flow Bench](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench), de Kaggle: diez corredores de autopista de California, una lectura cada 5 minutos y parte de las lecturas borradas a propósito.

**El tráfico es sintético.** Lo hizo un simulador sobre el mapa de autopistas reales. No es una medida de ninguna carretera real.

El resultado fue **0.870, puesto 117 de 802 equipos**. Después del cierre, las subidas tardías llegaron a 0.881, hacia el puesto 69. No cuentan. El capítulo 9 explica qué faltaba.

## Ejecutar los cuadernos

Hacen falta [uv](https://docs.astral.sh/uv/), 12 GB de disco para los datos y unos 4 GB de memoria libre.

1. Clona este repositorio e instala lo que usa:

   ```bash
   git clone https://github.com/Javoyer/traffic-with-data
   cd traffic-with-data
   uv sync
   ```

2. Baja los datos de la [página de la competición](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench/data). Kaggle pide aceptar antes las reglas. Descomprime el archivo dentro de `data/`, de modo que exista `data/kaggle_public/config/corridors.json`. Si ya tienes los datos en otro sitio, pon en la variable de entorno `TFB_DATA` la ruta de la carpeta `kaggle_public`.

3. Baja el código de los organizadores, que usan los capítulos 5, 7 y 8:

   ```bash
   git clone https://github.com/jacky850/trafficflowbench-public vendor/trafficflowbench
   git -C vendor/trafficflowbench checkout f9e3fbc35c066419726987e470448f33d4c72fd9
   ```

4. Abre los cuadernos:

   ```bash
   uv run jupyter lab
   ```

Cada cuaderno tardó entre 13 segundos y minuto y medio en un ordenador de sobremesa, con 4 hilos como mucho.

## Qué hay en cada carpeta

| Carpeta | Qué tiene |
|---|---|
| `notebooks/es`, `notebooks/en` | Los diez cuadernos con sus salidas. Junto a cada uno hay un `.py` con el mismo contenido, más fácil de comparar en git ([jupytext](https://jupytext.readthedocs.io)) |
| `src` | El código que comparten los cuadernos: leer los datos, el modelo de celdas, el gemelo y el estilo de las figuras. Los comentarios están en inglés |
| `figures` | Las figuras, en los dos idiomas |
| `results` | Tablas pequeñas con las predicciones y los errores de este proyecto, para las partes que tardan mucho en calcularse |

Los códigos como `H17` o `D31` son los nombres de los experimentos en el registro del proyecto, que no es público.

## Créditos

- Los datos, las tareas y parte del código: los organizadores de [Traffic Flow Bench](https://github.com/jacky850/trafficflowbench-public).
- Marcar todos los tramos con probabilidad de 0.4 o más, y mirar más lecturas alrededor: [cuaderno público de anubisyy](https://www.kaggle.com/code/anubisyy/catboost-lgbm-nnls-pipeline-top-50-0-86517).
- Mezclar árboles con una U-Net: [cuaderno público de yeashusemwal](https://www.kaggle.com/code/yeashusemwal/trafficflowbench-trees-u-net-cnn-lb-0-87).
- Entrenar con ventanas como las que se preguntan: el [equipo del puesto 83](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench/writeups/residual-gbdt-ensemble-physics-post-processing-an).
- La red de ida y vuelta: el [equipo del puesto 24](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench/writeups/24th-place-solution-bidirectional-gru-ensembles-a).
- La física: los artículos de [REFERENCES.md](REFERENCES.md).
- Hecho con [Claude Code](https://claude.com/claude-code).

## Licencia

[MIT](LICENSE) para el texto, el código y las figuras. Los datos de la competición no están aquí, y la licencia no los cubre.
