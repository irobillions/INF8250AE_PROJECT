# Tests

Tous doivent passer **avant** toute expérience. Les procédures et critères font foi dans
`docs/modelisation-figee.md`, section 6.

| # | Fichier | Ce qui est vérifié |
|---|---|---|
| T1 | `test_kernel_vs_simulator.py` | Fréquences Monte Carlo de (x′, Δ, C) = noyau exact, y compris le cas limite fin de livraison + arrivée avec file pleine |
| T2 | `test_equal_durations.py` | Proposition 2 : Δ i.i.d. aléatoire, c_rej = 0, γ = E[e^(−βΔ)] ⇒ ‖V₂ − k·V₁‖∞ ≈ 0 et mêmes actions ε-optimales |
| T3 | `test_learners_converge.py` | Convergence sur une mini-instance ; (iii) comparé à une constante additive près, ḡ ≈ g\*, résidu de Bellman faible |
| T4 | `test_small_beta_limit.py` | β → 0 : g(π\*_β) − g\* → 0 (pas d'exigence de 100 % d'accord des actions) |
| T5 | `test_certificate.py` | g(π) ≥ g\* − tolérance de T8, pour des politiques aléatoires, le blocage et une politique stochastique (à répéter dans `run_exact.py` pour chaque politique évaluée) |
| T6 | `test_proposition1.py` | Contre-exemple : 29,048 ; 26,703 ; 29 ; 35 |
| T7 | `test_blocking_policy.py` | Évaluation multichaîne : g = 2 + λ·c_rej |
| T8 | `test_certificate.py` | Certificat g_inf ≤ g\* ≤ g(π̂), écart relatif ≤ 10⁻⁶ |
| T9 | `test_phantom_invariance.py` | Invariance A/B de (ii) et (iii) (T9a, T9b, T9c) |
| T10 | `test_communicating.py` | 𝒮_att communicant (une seule composante fortement connexe) |
| T11 | `test_state_encoding.py` | Encodage bijectif, livreurs triés, actions dédupliquées |

**T1 (D29)** : trajectoires à actions légales uniformément aléatoires pour la validation globale,
tests ciblés pour les transitions rares et les cas limites, loi jointe (état suivant, durée, coût).
Le seuil de 4 écarts-types s'interprète en tenant compte des comparaisons multiples.

Ne jamais lancer les tests ni les expériences avec `python -O` ou `PYTHONOPTIMIZE` : les assertions
du modèle (action légale, 1 ≤ τ ≤ 14, bornes des indices) disparaîtraient du code compilé.

Tests unitaires hors numérotation :
- `test_params.py` : λ = 6ρ/11, calibration de ξ conforme au tableau de la section 1.5, validation
  de la configuration ;
- `test_greedy.py` : règle de sélection gloutonne D26 (min Q, puis plus d'affectations, puis plus
  petit indice canonique), actions légales seulement ;
- `test_transition.py` : arrondi et tableau 1.5 (τ maximal, moments de τ), cas limite de la
  section 1.2 (refus avant réaffectation), assertions (1 ≤ τ ≤ 14, action légale), comparaison à un
  oracle minute par minute sur tous les couples légaux ;
- `test_exact_model.py` : 𝒮_att fermé, probabilités qui somment à 1, couples ciblés calculés à la
  main (différer en x₀, cas limite de la section 1.2, trajet rare de 14 minutes), C̄, Δ̄, M_β
  (différent de la forme factorisée interdite), limite β → 0, variante B ;
- `test_simulator.py` : flux exogènes communs (D27) — lois des flux, flux identiques pour deux
  politiques à graine égale, commande refusée qui consomme son triplet, plus ancienne commande de la
  classe servie d'abord, cohérence de la file cachée.

Autres tests unitaires :

- `test_baselines.py` : B1 à B3 (maximalité, 9 états où B1 ≠ B3, aucune ne bat g\*) et calibration
  exacte de γ sous B1, confrontée à une simulation ;
- `test_metrics.py` : règle de tolérance D38, ε-optimalité, désaccord D, types de reports, écarts,
  couverture ;
- `test_learners.py` : calendrier de ε, points de mesure, loi de conservation de ḡ et réécriture
  exacte des trois apprenants en Python pur (ordre des mises à jour, α, L₀, règle D26).

T1 à T11 sont implémentés. T3 (`test_learners_converge.py`) est un test d'implémentation sur la plus
petite instance (D39). Les erreurs mesurées sont enregistrées par les tests (`record_property`) et
archivées par `experiments/run_validation.py` dans `results/validation/<horodatage>/` (D37).
