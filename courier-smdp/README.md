# courier-smdp

Code de recherche du projet. **Le modèle est figé dans `../docs/modelisation-figee.md`, qui fait foi.**
Règles : `../rules/code-rule.md` et `../rules/RL-rule.md`.

> **État actuel : squelette.** Les fichiers de `src/` contiennent seulement la description de leur
> rôle (docstring). Rien n'est encore implémenté.

## Installation

Python 3.10 à 3.13 (contrainte de numba).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Organisation

```
courier-smdp/
├── requirements.txt          dépendances (exécution + développement)
├── pyproject.toml            configuration de pytest et de ruff
├── src/
│   ├── env/                  LE MODÈLE
│   │   ├── params.py           paramètres du scénario (lus depuis un YAML)
│   │   ├── state.py            encodage état ↔ entier (livreurs triés)
│   │   ├── transition.py       UNIQUE fonction de transition (partagée)
│   │   ├── simulator.py        simulation de trajectoires (utilise transition.py)
│   │   └── exact_model.py      états atteignables + noyau creux (utilise transition.py)
│   ├── solvers/              LES RÉFÉRENCES EXACTES
│   │   ├── value_iteration.py  VI (i), VI (ii), VI relative (iii)
│   │   └── policy_evaluation.py  g(π) exact (renouvellement), distribution stationnaire
│   ├── agents/               LES POLITIQUES
│   │   ├── qlearning.py        Q-learning (i) et (ii) : seule la cible change
│   │   ├── diff_q.py           Differential Q-learning (iii)
│   │   └── baselines.py        livreur le plus proche, glouton, appariement myope
│   └── eval/                 L'ANALYSE
│       ├── metrics.py          coût/min, délai, refus, désaccord D, couverture
│       └── bootstrap.py        IC bootstrap à 95 %, comparaisons appariées
├── experiments/
│   ├── configs/default.yaml  configuration de référence
│   ├── run_exact.py          E1 (analyse exacte), E3 (ablation), E4 (baselines)
│   ├── run_learning.py       E2 (apprentissage)
│   └── make_figures.py       figures et tableaux du rapport depuis results/
├── tests/                    tests de validation (voir tests/README.md)
└── results/                  sorties générées, non versionnées
```

Les imports se font depuis `src/` (configuré pour pytest dans `pyproject.toml`) :

```python
from env.transition import step        # exemple
```

Pour lancer un script d'expérience : `PYTHONPATH=src python experiments/run_exact.py`
(Windows PowerShell : `$env:PYTHONPATH="src"; python experiments\run_exact.py`).

## Ordre d'implémentation conseillé

1. `env/params.py`, `env/state.py`, `env/transition.py`
2. `env/simulator.py` et `env/exact_model.py` (parcours en largeur → 𝒮_att par σ), puis T10 et T11
3. T1 (noyau exact = simulateur), T7 (blocage)
4. `solvers/` puis T2, T4, T6, T8, T9
5. `agents/` puis T3
6. `eval/`, puis les scripts de `experiments/`

## Expériences

| # | Expérience | Hypothèse | Script |
|---|---|---|---|
| E0 | Tests de validation T1 à T11 | prérequis | `pytest` |
| E1 | Analyse exacte : π\* des 3 critères, g(π), désaccord D, sur σ × ρ × H | H1 | `run_exact.py` |
| E2 | Apprentissage (i), (ii), (iii), 20 graines, 4 scénarios | H1, H2 | `run_learning.py` |
| E3 | Ablation de « différer » | H3 | `run_exact.py` |
| E4 | Baselines B1, B2, B3 | référence | `run_exact.py` |
| R1–R4 | γ oracle, c_rej, époques A/B, calibration de sensibilité | robustesse | `run_exact.py` |
