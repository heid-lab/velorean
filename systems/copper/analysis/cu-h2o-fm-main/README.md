# Analysis Cu-H<sub>2</sub>O interface trajectories

Scripts in `analysis` can be used to run analysis of different parts of the
Cu-H<sub>2</sub>O interface structure: water densities against the height
above the surface (`densities.py`, plotted by `create_densities_plot.py`) and
2D O-O pair correlation functions of the contact layer (`goo_2d.py`). They read
velorean rollouts, either `rollout_*.npz` files or HDF5 trajectories written by
`scripts/generate_quench.py`.

No installation is necessary as this is a collection of scripts.
Requirements are listed in `pyproject.toml`. Easiest way to set up is in a new
environment by simply running `uv sync` in the package root directory.
