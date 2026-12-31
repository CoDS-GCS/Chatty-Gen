# Chatty-Gen: Dialogue Benchmark Generation from Knowledge Graphs

Chatty-Gen generates dialogue benchmarks from a knowledge graph. You can use these benchmarks to train and evaluate a chatbot in a specific domain. Chatty-Gen splits the generation into stages and validates the output of each stage, so it also works with smaller open-source LLMs.

**Paper:** [Dialogue Benchmark Generation from Knowledge Graphs with Cost-Effective Retrieval-Augmented LLMs](https://doi.org/10.1145/3709681), SIGMOD 2025. [arXiv](https://arxiv.org/abs/2501.09928)

**Main result:** On DBpedia, Chatty-Gen generates a benchmark in 10 minutes, compared with 30 hours for Maestro. For 20 entities, it generates dialogues of comparable quality to the ConvQuestions benchmark in about 15 minutes for $0.27. The manual process costs approximately 100 euros.

[Installation](#installation) | [Run the experiments](#run-experiments) | [Citation](#citing-our-work)

![Chatty-Gen architecture](Architecture.png)

## Table of Contents

1. [System Requirements](#system-requirements)
2. [Installation](#installation)
3. [Run Experiments](#run-experiments)
4. [Citation](#citing-our-work)
5. [Contact](#contact)

## System Requirements
The paper and the Docker image use these versions:

- Operating System: Linux (the Docker image uses Ubuntu 22.04)
- Python Version: 3.10
- SPARQL Endpoint: Virtuoso 7.2.5.2
- Python Libraries: see [requirements.txt](requirements.txt)
- Optional Software: Docker and Docker Compose

## Installation 

### (without docker)
1. git clone the repo
2. `cd repo-directory`
3. `python3 -m venv .venv` create new python virtual environment
4. `sudo apt install python3-pip` make sure pip is installed
    `python3 -m pip install --upgrade pip`
5. `source .venv/bin/activate` - activate virtual environment
6. `pip3 install -r requirements.txt`

### (with docker)
1. make sure you have docker installed `docker --version`, install it if not found - [docker installation guide](https://docs.docker.com/engine/install/)
2. git clone the repo
3. `cd repo-directory`
4. `docker compose up --build`

## Run Experiments
To run the experiments you need to first configure the run-config yaml file

- example runconfig.yaml looks like below.
```yaml
kghost: 206.12.95.86 # knowledge graph sparql endpoint
kgport: 8894
redishost: localhost
outputdir: ./results/docker-test/dblp/singleshot/gpt-3.5-turbo # output directory path for generated benchmark data
kgname: dblp # the knowledge graph name
pipeline_type: original
dataset_size: 1
dialogue_size: 5
wandb_project: cov-kg-benchmark
approach: 
  - single-shot
  - subgraph-summarized
comman_model:
  model_type: "openai"
  model_name: "gpt-3.5-turbo"
  model_endpoint: ""
  model_apikey: "<OPENAI_API_KEY>"
use_label: true
tracing: true
logging: true
```

- update `benchmark/appconfig.py` with location of your runconfig.yaml file

### Run experiments without docker
- activate virtual environment `source .venv/bin/activate`
- install dependecies `pip install -r requirements.txt`
- make sure you have updated the `runconfig-yaml` and its path in `benchmark/appconfig.py`
- run `python3 benchmark/main.py`, will store the generated data at outputdir path in runconfig-yaml

### Run experiments with docker
- make sure you have updated the `runconfig-yaml` and its path in `benchmark/appconfig.py`
- run `docker compose up --build`

Citing Our Work
-
- - - -
```
@article{chattygen,
author = {Reham Omar, Omij Mangukiya, and Essam Mansour },
title = {Dialogue Benchmark Generation from Knowledge Graphs with Cost-Effective Retrieval-Augmented LLMs},
year = {2025},
doi = {10.1145/3709681},
journal = {Proceedings ACM Management Data(SIGMOD)},
}
```
Contact:
-
- - - -
For any queries, feel free to send an e-mail to `reham.omar@mail.concordia.ca` or `essam.mansour@concordia.ca`. We look forward to receiving your feedback.

## License

Copyright 2026 Concordia Data Systems (CoDS) Lab, Concordia University, and the authors. Licensed under the [Apache License 2.0](LICENSE).
