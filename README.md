# Breeding of neural networks from aggregate scores

The code recombines blocks of weights from related neural networks over several generations. A new site evaluates the networks and returns only the fraction of correct predictions. A mixed model estimates the effect of every block from the scores, and selection changes the frequencies of the blocks.

## Requirements

Python 3.12 or later and the packages in `requirements.txt`. All experiments run on a CPU.

```bash
pip install -r requirements.txt
```

## Example

The example downloads the datasets, trains one family of networks and breeds one network from the scores of 6,000 evaluations.

```bash
cd code
source env.sh
python download_data.py
python - <<'END'
from families import make_family
from merging import founders
from breeding import Genome, Site, breed
import torch

family = make_family("satimage", seed=100)
genome = Genome(founders(family), family["arch"], seed=100)
site = Site(genome, family["val"], T=6000, seed=100)
line = breed(site, seed=100)
X, y = family["test"]
accuracy = (genome.logits(line[None], X).argmax(2) == y).float().mean()
print(f"Accuracy of the bred network: {100 * accuracy:.1f}%")
END
```

## Experiments

The arguments `PART OF` divide the work among processes. For one process, use `0 1`.

| Command | Results |
|---|---|
| `python vision_transformer.py bloodmnist,organcmnist,dermamnist,pathmnist` | Features for the adapters |
| `python run_experiments.py EXPERIMENT PART OF` | Main comparisons (`tabular`, `images`, `adapter_tasks`), number of evaluations (`evaluations`), class proportions (`shift`), number of clients (`clients`), components (`ablation`) and common ancestor (`ancestor`) |
| `python reference_methods.py PART OF` | Further reference methods (`reference`) |
| `python ten_founders.py PART OF` | Comparison with ten founders (`ten_founders`) |
| `python class_offsets.py TASKS PART OF` | Class offsets (`offsets_tabular`, `offsets_images`, `offsets_adapter_tasks`) |
| `python equation_tests.py PART OF ../results/theory "range(700,703)" DATASETS` | Inheritance, accuracy of prediction and gain (`theory`) |
| `python effective_genes.py` | Effective number of genes |
| `python additive_share.py PART OF` | Additive share and parts of the gain (`additive`) |
| `python forecast_from_scores.py PART OF` | Forecasts from scores alone (`scores_only`) |
| `python program_gains.py PART OF` | Gains during breeding programs (`program_gains`) |
| `python program_forecast.py PART OF` | Forecasts during breeding programs (`program_forecast`) |
| `python equation_tests_images.py PART OF "(700,)"` | Inheritance for convolutional networks (`theory_images`) |
| `python further_experiments.py EXPERIMENT PART OF` | Reordering of internal units (`matching`), gain for convolutional networks (`response_images`) and inheritance for adapters (`adapters`) |
| `python example_program.py bloodmnist 100 20000` | One complete breeding program |

The names of the 16 datasets of the theory experiments are listed in `families.py` (`THEORY_DATASETS`).

Every command writes its results to the folder `results`. The files are in JSON format, except for `example_program.py`, which writes a NumPy archive.

## Files

| File | Content |
|---|---|
| `networks.py` | Dense and convolutional networks |
| `families.py`, `adapter_families.py`, `vision_transformer.py` | Datasets, common ancestor, clients and site |
| `download_data.py`, `convert_weights.py` | Download of the public datasets and of the published weights of PVTv2-B0 |
| `merging.py` | Merging rules and founders |
| `breeding.py` | Breeding method: `Genome` (genes and alleles), `Site` (scores and number of evaluations), `MixedModel` and `breed` (complete program) |
| `searches.py`, `evaluation.py` | Search methods, tuning parameters and comparison of all methods |
| `measurements.py`, `ancestor_crosses.py` | Functions that several experiments share |

In the results, `key` gives the dataset, the number that starts the random number generator (seed) and the condition. `R` lists the number of evaluations `T`, the method and the test accuracy `acc`. The breeding method has the name `proposed`.
