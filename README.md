# SF Bay Area Traffic Forecasting

AISE 4010 - Lab Section 3, Group 2. Predict the next hour of freeway occupancy from the previous 168 hours using baselines, MLP, CNN, SimpleRNN, LSTM, TCN and Transformer models. Models share weights across sensors and are compared using MAE and RMSE.

**Members:** Jahangir Abdullayev, Bryan William Heddle, Matthew Donald Linders and Nimer Renno.

## Data

[Dataset 19: SF Bay Area Traffic](https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/traffic/traffic.txt.gz): 17,544 hourly observations across 862 sensors. The notebook downloads `traffic.txt.gz` into the working directory if absent and reuses it afterward; internet access is required for the first download.

## Setup and run

Use Python with TensorFlow support and JupyterLab, VS Code notebooks or Google Colab. A GPU runtime is recommended for the Transformer search.

```bash
python -m pip install jupyterlab numpy pandas matplotlib scikit-learn statsmodels tensorflow
jupyter lab
```

Open **[AISE4010_Project_Group02.ipynb](AISE4010_Project_Group02.ipynb)** with the repository root as the working directory. This is the authoritative notebook; other notebooks contain earlier experiments.

- **Full experiment:** restart the kernel and run top-to-bottom, retaining outputs.
- **Stage 3 shortcut:** run `0`, `0.1`, `0.2`, `1.1`, `1.2`, `1.3`, `1.4`, `1.5`, `1.6`, `1.7`, then Stage 3 downward. Skip `1.2.1`, `1.8-1.12` and Stage 2. This trains only the five earlier winners but still runs Transformer HPO.
- **Runtime:** allow several hours for the full experiment; the shortcut can still take approximately 1-2 hours. Timing depends strongly on hardware and early stopping.

The chronological split is 60% training, 20% validation and 20% test, with 80 training sensors and 25 held-out sensors. HPO uses validation only; section 3.4 locks TCN/MLP and caches their final test evaluation under `artifacts/stage3_finalists/`. Existing locked weights and test results are reused.

## Jetson deployment

Follow **section 3.6** to export and verify the locked MLP. Copy `jetson_mlp.py` and `mlp_edge.npz` to the Jetson, then run:

```bash
python3 jetson_mlp.py --runs 300
```

Jetson requires only Python and NumPy. The bundle includes historical sample windows; live sensor/video integration is outside this demo.
