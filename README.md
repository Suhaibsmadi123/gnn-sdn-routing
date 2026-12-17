# GNN-SDN: Reliability-Aware Graph Neural Networks for Congestion-Aware Routing

Complete implementation of the 8-week research roadmap for:
**Reliability-Aware Graph Neural Networks for Congestion-Aware Routing on Unseen Software-Defined Network Topologies**

## Repository Structure

- `configs/`: [experiment.yaml](configs/experiment.yaml), [capacity.yaml](configs/capacity.yaml), [split.yaml](configs/split.yaml)
- `data/raw/graphml/`: 276 Internet Topology Zoo `.graphml` source files
- `data/cleaned/`: [topology_inventory.csv](data/cleaned/topology_inventory.csv), [corpus_summary.json](data/cleaned/corpus_summary.json), cleaned GraphML + JSON provenance manifests
- `data/telemetry/`: labeled time-aligned telemetry CSVs
- `data/graphs/`: serialized PyTorch Geometric graph examples & dataset summary
- `src/topology/`: GraphML loading, structural cleaning, deterministic switch/DPID mapping, and synthetic capacity assignment
- `src/routing/`: Hop-count Dijkstra, capacity-weighted shortest path, ECMP, reactive congestion heuristic, GNN routing, hysteresis, and operational/uncertainty fallback
- `src/controller/`: `SDNControlPlane` (safe reverse-hop rule installation, link-down recovery, decision timing) + `OpenFlow13Controller` (`os-ken`)
- `src/simulation/`: `GraphTopology` (`mininet.topo.Topo`), `iperf3`/trace generator, cross-platform `DiscreteFlowSimulator`, and `run_experiment`
- `src/dataset/`: counter-to-utilization arithmetic, gap-safe `t -> t + delta` future labeling, topology-disjoint split checks, training-only `GraphFeatureScaler`, and PyG `Data` conversion
- `src/models/`: `PersistencePredictor`, `PerEdgeMLPPredictor`, `SimpleGraphEncoderPredictor`, `EdgeAwareGNN`, `GNNEnsemble`, `ResidualUncertaintyCalibrator`, training, evaluation, and inference
- `src/analysis/`: paired statistical summaries, 95% confidence intervals, and all 10 required manuscript figures
- `scripts/`: `inspect_topologies.py`, `run_pipeline.py`, `setup_ubuntu.sh`
- `tests/`: unit and end-to-end integration tests
- `artifacts/` & `paper/`: trained checkpoints, experiment CSVs, 10 figures, and `paper/results_summary.md`

## Running Everything

```bash
# 1. Inspect and validate all 276 Topology Zoo GraphML topologies
python scripts/inspect_topologies.py

# 2. Run the full unit & integration test suite
python -m pytest -v

# 3. Run the complete Week 3-8 pipeline (telemetry -> PyG -> training -> paired evaluation -> 10 figures)
python scripts/run_pipeline.py
```

## Live Mininet + Open vSwitch Execution (Linux / Ubuntu)

Live OpenFlow 1.3 emulation uses `src/simulation/mininet_topo.py` (`GraphTopology`) and `src/controller/sdn_controller.py` (`OpenFlow13Controller`). Provision an Ubuntu host or WSL2 Ubuntu distro with `bash scripts/setup_ubuntu.sh`.
