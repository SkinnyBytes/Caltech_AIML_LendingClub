# LendingClub Data Analysis Project

This project analyzes LendingClub loan data using Python, pandas, scikit-learn, and deep learning (Keras/TensorFlow). It is organized as follows:

## Project Structure
- `01_LendingClub_EDA.ipynb`: Exploratory Data Analysis (EDA) of the dataset, including data loading, summary statistics, cardinality tests, and visualizations.
- `02_LendingClub_FeatureEngineering.ipynb`: Data cleaning, transformation, and feature engineering, including preprocessing pipelines and correlation analysis.
- `03_LendingClub_DNN.ipynb`: Deep neural network experiments for classification, model training, evaluation, and comparison.
- `src/lending_club/`: Python package containing reusable modules for data loading, preprocessing, EDA, modeling, metrics, and plotting.
- `requirements.txt`: List of required Python packages.
- `loan_data (2).csv`, `input.csv`, `output.csv`: Example data files.

## Quickstart
1. Create and activate a virtual environment (Windows PowerShell):
   ```powershell
   cd "E:\OneDrive - Medtronic PLC_backup\Trainings\Caltech AIML\2025_Caltech_AIML_Keras and Tensor Flow\Caltech_AIML_LendingClub"
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r Caltech_AIML_LendingClub/requirements.txt
   ```
3. Open the notebooks in order and run each cell sequentially: `01_LendingClub_EDA.ipynb` → `02_LendingClub_FeatureEngineering.ipynb` → `03_LendingClub_DNN.ipynb`.
4. Data loading utilities auto-discover common filenames in the repo root. To load a custom file, pass the path to the loader.

## Main Modules
- `data_loading.py`: Functions to load LendingClub datasets.
- `preprocessing.py`: Preprocessing pipeline, including encoding and scaling.
- `eda.py`: EDA utilities and visualizations.
- `modeling.py`: Model building functions (e.g., DNN classifier).
- `metrics.py`: Evaluation metrics and reporting.
- `plotting.py`: Plotting helpers for visualizations.

## Notebooks Overview
- **EDA Notebook**: Loads data, displays summary statistics, tests cardinality, and visualizes distributions.
- **Feature Engineering Notebook**: Cleans data, handles missing values, encodes categorical features, and analyzes feature correlations.
- **DNN Notebook**: Builds and trains deep neural networks, evaluates performance, and compares experiments.

## Tips
- If you encounter a `FileNotFoundError`, specify the dataset path explicitly when calling data loading functions.
- For scikit-learn compatibility, use `OneHotEncoder(sparse_output=False)` instead of `sparse=False`.
 - TensorFlow versions vary by OS/Python/CPU. If installing `tensorflow` from `requirements.txt` fails, you can:
   - Skip it for the EDA/Feature Engineering notebooks; it is only needed for the DNN notebook.
   - Install a compatible version manually (e.g., `pip install tensorflow==2.16.1`) depending on your environment.
   - On some Windows setups, installing a newer Python (3.10–3.11) helps.

## License
This project is for educational purposes.
