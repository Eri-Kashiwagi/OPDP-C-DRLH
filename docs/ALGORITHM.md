# Algorithm framework

## Solution representation

A solution contains active collective drone routes. Each route begins at the depot, visits paired pickup and delivery nodes, and ends at the depot. The route stores its collective size, node sequence, arrival times, payload evolution, energy consumption, and cost.

## Initial solution

`ALNS/InitialSol.py` constructs the common initial solution using pair merging priorities. Candidate routes are checked against pickup and delivery precedence, time windows, payload capacity, collective size, fleet availability, and battery energy feasibility. The initial collective limit is 2 in the reported experiments.

## Neighborhood search

The search uses six destroy operators:

1. random request removal;
2. Shaw related removal;
3. worst removal;
4. ratio based removal;
5. drone reduction based removal;
6. random route removal.

It uses six repair operators:

1. greedy repair;
2. regret repair;
3. slack time repair;
4. wait time repair;
5. energy repair;
6. energy regret repair.

Repair evaluates feasible pickup and delivery insertion positions and explicitly enumerates permitted collective sizes. A post repair compression step removes unnecessary drones while preserving feasibility. The legacy fleet neighborhood classes remain in the code because the main ALNS class imports them for record compatibility, but `enable_fleet_ops=False` keeps that neighborhood inactive.

## ALNS and RAND-ALNS

Conventional ALNS selects destroy and repair operators through adaptive roulette wheel weights updated from search outcomes. RAND-ALNS uses uniform random destroy and repair operator selection. Both retain the same initial solution, operators, feasibility checks, simulated annealing acceptance rule, and search budget used by DRLH.

## DRLH controller

`DR/DR_ALNS.py` wraps one ALNS iteration as one Gymnasium step. The seven dimensional observation contains:

1. whether the global best improved;
2. whether the current candidate was accepted;
3. whether the current solution improved;
4. whether the current solution is the global best;
5. normalized cost difference from the best solution;
6. normalized stagnation count;
7. remaining search budget.

The PPO action has four components:

1. destroy operator index;
2. repair operator index;
3. removal rate bin;
4. simulated annealing temperature bin.

OPDP-C constraints are not separate state entries. They affect candidate generation, repair success, feasibility, objective changes, state transitions, and reward feedback, thereby influencing the controller indirectly through interaction with the search.

## Main modules

- `Ins/Instance.py`: benchmark parsing and instance construction.
- `Ins/Graph.py`: graph and feasible arc construction.
- `ALNS/BaseFiles/Route.py`: route state and nonlinear energy calculations.
- `ALNS/BaseFiles/Solution.py`: solution representation and objective calculation.
- `ALNS/InitialSol.py`: initial solution construction.
- `ALNS/ALNS.py`: search loop, operator selection, acceptance, scoring, and step interface.
- `ALNS/OpsRemoval/`: destroy operators.
- `ALNS/OpsRepair/`: repair operators and collective size enumeration.
- `DR/DR_ALNS.py`: observation, action mapping, Gymnasium environment, and PPO utilities.
- `experiment.py`: training, evaluation, result recording, and optional Gurobi calls.
- `run.py`: user facing command line configuration.
