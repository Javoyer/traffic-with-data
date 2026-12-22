# Traffic with data

[Léelo en español](README.es.md)

Ten notebooks that explain the physics of a traffic jam with the data of a Kaggle competition. They start with what a road detector measures, build a model of a whole motorway, and end at the point where physics has no answer.

[![An animated queue: it is born at a bottleneck, grows backwards and dissolves](figures/en/ch3-queue.gif)](notebooks/en/03_conservation_and_waves.ipynb)

You can read everything here on GitHub, with nothing to install. **[Start with chapter 0](notebooks/en/00_how_to_read.ipynb)**, or go straight to a question:

| | Chapter | The question |
|---|---|---|
| 1 | [The road and its data](notebooks/en/01_road_and_data.ipynb) | What does a detector see, and what does a queue look like? |
| 2 | [The fundamental diagram](notebooks/en/02_fundamental_diagram.ipynb) | How many cars pass when the road fills up? |
| 3 | [Conservation and waves](notebooks/en/03_conservation_and_waves.ipynb) | Why does a queue grow backwards? |
| 4 | [The twin](notebooks/en/04_the_twin.ipynb) | Can a simple model copy a whole motorway? |
| 5 | [Filling in what was erased](notebooks/en/05_filling_the_gaps.ipynb) | A reading is missing: what would it have shown? |
| 6 | [Predicting the queue](notebooks/en/06_predicting_the_queue.ipynb) | It is 17:00: which links will be jammed at 17:30? |
| 7 | [The trips](notebooks/en/07_trips.ipynb) | Where do the cars come from, and where are they going? |
| 8 | [Where physics ends](notebooks/en/08_where_physics_ends.ipynb) | What can no model know? |
| 9 | [The best of both worlds](notebooks/en/09_two_worlds.ipynb) | What does a neural network see that physics doesn't? |

They are written for students starting a degree in physics, computer science or mathematics. You need first-year calculus, some linear algebra, and enough Python to read it.

If you prefer to watch it, [Blackboard Highway](https://javoyer.github.io/blackboard-highway/) tells the same physics as an interactive story.

## The competition

The data come from the [2026 IEEE Big Data, Traffic Flow Bench](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench) competition on Kaggle: ten California motorway corridors, a reading every 5 minutes, and part of the readings erased on purpose.

**The traffic is synthetic.** A simulator made it, on the map of real motorways. It is not a measurement of any real road.

The result was **0.870, 117th out of 802 teams**. After the close, late submissions reached 0.881, around 69th. They don't count. Chapter 9 tells what was missing.

## Run the notebooks

You need [uv](https://docs.astral.sh/uv/), 12 GB of disk for the data and about 4 GB of free memory.

1. Clone this repository and install what it uses:

   ```bash
   git clone https://github.com/Javoyer/traffic-with-data
   cd traffic-with-data
   uv sync
   ```

2. Download the data from the [competition page](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench/data). Kaggle asks you to accept the rules first. Unzip the file inside `data/`, so that `data/kaggle_public/config/corridors.json` exists. If you already have the data somewhere else, set the environment variable `TFB_DATA` to the `kaggle_public` folder.

3. Download the organizers' code, which chapters 5, 7 and 8 use:

   ```bash
   git clone https://github.com/jacky850/trafficflowbench-public vendor/trafficflowbench
   git -C vendor/trafficflowbench checkout f9e3fbc35c066419726987e470448f33d4c72fd9
   ```

4. Open the notebooks:

   ```bash
   uv run jupyter lab
   ```

Each notebook took between 13 seconds and a minute and a half on a desktop computer, with at most 4 threads.

## What is in each folder

| Folder | What it has |
|---|---|
| `notebooks/en`, `notebooks/es` | The ten notebooks with their outputs. Next to each one there is a `.py` with the same content, easier to compare in git ([jupytext](https://jupytext.readthedocs.io)) |
| `src` | The code the notebooks share: reading the data, the cell model, the twin and the style of the figures |
| `figures` | The figures, in both languages |
| `results` | Small tables with this project's own predictions and errors, for the parts that take long to compute |

The names in the code are in Spanish:

| In the code | It means |
|---|---|
| `carretera`, `tramo`, `carriles` | road, link, lanes |
| `cola`, `cabeza`, `cuerpo` | queue, head, body |
| `cuello`, `descarga` | bottleneck, discharge |
| `gemelo`, `celdas` | the twin (the model of a whole corridor), cells |
| `perfil`, `costumbre` | the usual profile, habit |
| `borrado`, `hueco` | erased, gap |
| `ventana`, `pronostico` | window, forecast |
| `simular`, `guardar` | to simulate, to save |

Codes such as `H17` or `D31` are the names of the experiments in the project's own log, which is not public.

## Credits

- The data, the tasks and part of the code: the organizers of [Traffic Flow Bench](https://github.com/jacky850/trafficflowbench-public).
- Marking every link with probability 0.4 or more, and looking at more surrounding readings: [public notebook by anubisyy](https://www.kaggle.com/code/anubisyy/catboost-lgbm-nnls-pipeline-top-50-0-86517).
- Mixing trees with a U-Net: [public notebook by yeashusemwal](https://www.kaggle.com/code/yeashusemwal/trafficflowbench-trees-u-net-cnn-lb-0-87).
- Training on windows like the ones that are asked: the [83rd-place team](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench/writeups/residual-gbdt-ensemble-physics-post-processing-an).
- The two-way network: the [24th-place team](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench/writeups/24th-place-solution-bidirectional-gru-ensembles-a).
- The physics: the papers in [REFERENCES.md](REFERENCES.md).
- Made with [Claude Code](https://claude.com/claude-code).

## License

[MIT](LICENSE) for the text, the code and the figures. The competition's data are not here, and the license does not cover them.
