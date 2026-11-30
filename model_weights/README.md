Place the downloaded EMReady model weights in this directory before running inference.

The pretrained model weights can be downloaded from:

- `http://huanglab.phys.hust.edu.cn/EMReady2`

Expected filenames:

- `model_weights/model_recycle_20261130.pt`
- `model_weights/model_ligand_v0.pt`
- `model_weights/model_main_chain_v0.pt`

The `emready` main command uses the recycle model `model_recycle_20261130.pt`
(1.0 Å grid, 4 recycle iterations by default) when `--model_path` / `-bmp` is
not provided. The input map is resampled to 1.0 Å and the result is
interpolated back to the original grid.

The `emready.ligand` command uses `model_ligand_v0.pt` by default.
The `emready.main_chain` command uses `model_main_chain_v0.pt` by default.
