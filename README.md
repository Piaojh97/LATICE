# Information Cocoon Interaction Simulation (Open-Source Code)

Open-source code for the **AAAI 2027 AI for Social Impact** submission:

**An Automated LLM-Agent Testbed for Modeling and Intervening in Information Cocoons and Access Inequality**


## Directory Structure

```
information_cocoon_opensource/
├── README.md
├── run_interaction_simulation_1w.py   # Main entry: multi-round interaction + incremental training
├── agent/                             # User agents and persona loading
│   ├── load_personas.py
│   ├── user_agent.py
│   ├── user_agent_parallel.py
│   └── llm_rules/                     # Personalized rule registry
├── interaction/                       # Interaction simulators (serial / parallel / batch)
│   ├── interaction_simulator.py
│   ├── interaction_simulator_parallel.py
│   ├── interaction_simulator_batch0.py .. batch7 (including _all variants)
│   ├── incremental_training.py
│   ├── item_recommender.py
│   └── category_distribution_recommender.py
├── algorithm/                         # Recommendation algorithms
│   └── DIN.py                         # DIN (used by main pipeline)
└── recommendersys/                    # Recommender config and training
    ├── config.py
    ├── data_loader.py
    ├── recommender.py
    ├── train_din.py
    └── train_din_watch_time.py
```

## How to Run

Run from **this directory**, or ensure it is on `PYTHONPATH` or the project root, so that imports resolve correctly:

```bash
cd information_cocoon_opensource
python run_interaction_simulation_1w.py \
  --personas_path <personas.json> \
  --items_path <items.csv> \
  --initial_model_path <din_model_path> \
  --n_rounds 4 \
  --n_users 100
```

Data and model paths should point to the main project’s `data/` or your local paths. Dependencies (e.g. `requirements.txt`) are typically at the main project root.

## Common Arguments

| Argument | Description |
|----------|--------------|
| `--personas_path` | Path to user personas JSON |
| `--items_path` | Items CSV (must include `pid` and a category column, e.g. `level_1_id`) |
| `--initial_model_path` | Initial DIN model path (no `.pt` suffix) |
| `--n_users` | Number of users (omit to use all) |
| `--n_rounds` | Number of interaction rounds |
| `--target_watch_time` | Target watch time per round (minutes), default 300 |
| `--use_batch` | Use batch recommendation (default True) |
| `--batch_version` | Batch simulator version 0–7 |
| `--use_llm` | Use LLM for decisions |
| `--use_mem0` | Use mem0 for memory |
| `--output_dir` | Output directory for results |
| `--gpu` | GPU device ID |
| `--resume_from_round` / `--resume_from_dir` | Resume from a previous run |

For all options: `python run_interaction_simulation_1w.py --help`.
