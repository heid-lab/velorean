# VeLorean

Research code for **VeLorean**, a generative model of atomistic trajectories under
periodic boundary conditions. Given the current configuration, VeLorean samples the
configuration a physical lag $\Delta$ later with conditional flow matching in displacement
space. The model conditions on the current state, the previous displacement, the lag
and the thermostat target temperatures, and can also generate the next velocities.
One equivariant network (GotenNet) is trained for both propagation and positional
denoising. For a single solute in solvent, a solvation-shell curriculum balances the
training signal between solute and solvent.

## Installation

Python 3.10 or newer and PyTorch 2.2 or newer. Training and rollouts use one GPU.

```bash
git clone https://github.com/heid-lab/velorean.git
cd velorean
pip install -e .
```

## Layout

| Path | Contents |
| --- | --- |
| `src/velorean/` | the package: data loading, flow matching, models, training, evaluation |
| `scripts/` | command-line entry points: `train_single.py`, `evaluate_single.py`, `generate_quench.py` (long rollouts and quenches), `export_rollout.py`, `subsample_h5.py` |
| `systems/methanol/` | methanol in water: data split, training, evaluation, paper tables |
| `systems/copper/` | Cu-H$_2$O interfaces: training, 20,000-step rollouts, interfacial structure analysis |
| `systems/silica/` | melt-quenched silica: training of the 0.2 ps and 1 ps models, 60 ns quenches |

Every script prints its options with `--help`. All settings of a run are written to
`<run>/config.json`.

## Data

The MD trajectories, the copper reference histograms and the trained models are
available on Zenodo: [10.5281/zenodo.25010411](https://doi.org/10.5281/zenodo.25010411). The scripts expect them under `data/`:

```
data/methanol/methanol_water_300_nvt.h5
data/copper/nvt_{111,211,322,433}_s6.h5
data/copper/metadata/cu{111,211,322,433}_metadata.npz
data/copper/reference/i10_cu*_*.npz
data/silica/traj_{100,200,500,800,1000,2000,4000,6000}.h5
```

Trajectories are HDF5 files in the TorchSim layout (`data/positions`, `data/cell`,
`data/atomic_numbers`, optional `data/velocities`, `steps/positions`).

## Reproducing the paper

Run all commands from the repository root.

### Methanol in water

One methanol molecule in 443 water molecules (1335 atoms), 300 K NVT, frames 0.25 ps
apart. Two training setups, without and with the solvation-shell curriculum, three
seeds each:

```bash
python systems/methanol/prepare_data.py data/methanol/methanol_water_300_nvt.h5
for seed in 2 3 4; do
    bash systems/methanol/train.sh nocurr $seed
    bash systems/methanol/train.sh curr $seed
done
for run in runs/methanol/*_seed*; do
    python systems/methanol/evaluate.py $run      # held-out final 1 ns, eight 400-step rollouts at 0.5 ps
done
python systems/methanol/paper_tables.py --require-seeds 3 --expected-rollout-chains 8
```

### Cu-H$_2$O interfaces

The model is trained on the Cu(111) and Cu(211) interfaces and generates 20,000-step
(1.5 ns) trajectories at 75 fs on all four facets, including the unseen Cu(322) and
Cu(433):

```bash
bash systems/copper/train.sh
for facet in 111 211 322 433; do
    bash systems/copper/rollout.sh $facet
done
```

The interfacial water densities are computed by the analysis in
`systems/copper/analysis/cu-h2o-fm-main` (its own environment, set up with `uv sync`):

```bash
bash systems/copper/analysis/cu-h2o-fm-main/create_densities_plot.sh \
    runs/copper/model/rollouts/cu322_20000steps.h5 322
```

### Melt-quenched silica

Two models are trained on quenches from 4000 K to 300 K that last 0.1 to 4 ns, on steps of
0.1-1 ps and 1-10 ps, and run at 0.2 ps and 1 ps over a 60 ns quench:

```bash
bash systems/silica/train.sh 0.2ps
bash systems/silica/train.sh 1ps
bash systems/silica/quench.sh 0.2ps
bash systems/silica/quench.sh 1ps
```

## License

MIT, see [LICENSE](LICENSE).
