# YAIB MIMIC Demo Reproduction Notes

## 0. Basic Information

Date: 2026-06-26

Operator: xywang

Server:

```bash
hostname
node129
```

Current directory:

```bash
pwd
/data1/xywang/projects/ehr_prediction/code/YAIB
```

Project path:

```text
/home/xywang/projects/ehr_prediction/code/YAIB
```

Current goal:

```text
Run the YAIB built-in MIMIC demo for ICU mortality prediction to verify that the environment, command line interface, demo data path, training pipeline, and logging path work correctly.
```

Important note:

```text
This is not a full MIMIC-IV reproduction experiment. It only uses the demo cohort provided by YAIB. The full MIMIC-IV experiment will be conducted after official data access is available.
```

---

## 1. Code Version

Current branch:

```bash
git branch
development
* reproduce/mimic-demo
```

Current commit:

```bash
git rev-parse HEAD
34d0011031163f51461eb508eb2d28f5b08c459a
```

Repository status:

```bash
git status
On branch reproduce/mimic-demo
```

Notes:

```text
The demo was run on the reproduce/mimic-demo branch.
```

---

## 2. Server Status Before Running

CPU cores:

```bash
nproc
256
```

Server load:

```bash
uptime
```

Memory:

```bash
free -h
 total        used        free      shared  buff/cache   available
Mem:          377Gi       210Gi        85Gi       293Mi        81Gi       164Gi
Swap:         8.0Gi       2.0Gi       6.0Gi
```

Disk:

```bash
df -h ~
Filesystem      Size  Used Avail Use% Mounted on
/dev/sdc1        15T  7.5T  6.4T  55% /data1
```

Interpretation:

```text
The server has 256 CPU cores. The available memory was sufficient for running the YAIB demo. The home directory is located on a partition with limited remaining space, so only small demo logs are stored here. Full MIMIC-IV data should not be stored in the home directory.
```

---

## 3. Environment Setup

Package/environment manager:

```text
uv
```

Check uv version:

```bash
uv --version
uv 0.11.24 (x86_64-unknown-linux-gnu)
```

Check YAIB command line interface:

```bash
uv run icu-benchmarks train -h
```

Notes:

```text
The YAIB environment was installed using uv rather than conda. The command `uv sync` was used to install dependencies according to the YAIB project configuration.
```

---

## 4. Demo Experiment 1: MIMIC Demo + XGBClassifier Without Tuning

### 4.1 Experiment Purpose

```text
The purpose of this experiment is to verify whether the YAIB demo training pipeline can run successfully on the server. This run does not use hyperparameter tuning and is only used as a first sanity check.
```

### 4.2 Dataset

Dataset path:

```text
demo_data/mortality24/mimic_demo
```

Dataset name:

```text
mimic_demo
```

Task:

```text
Mortality24
```

Task type:

```text
BinaryClassification
```

Model:

```text
XGBClassifier
```

Seed:

```text
2222
```

### 4.3 Thread Limitation

Before running the experiment, CPU thread usage was limited:

```bash
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
```

Reason:

```text
The server is shared by multiple users, so CPU threads were limited to reduce interference with other users.
```

### 4.4 Running Command

```bash
uv run icu-benchmarks train \
    -d demo_data/mortality24/mimic_demo \
    -n mimic_demo \
    -t BinaryClassification \
    -tn Mortality24 \
    -m XGBClassifier \
    --seed 2222 \
    -l ../../logs/yaib_logs/ \
    2>&1 | tee ../../logs/yaib_logs/mimic_demo_xgb_notune_$(date +%Y%m%d_%H%M%S).log
```

### 4.5 Log File

Log file:

```text
../../logs/yaib_logs/mimic_demo_xgb_notune_YYYYMMDD_HHMMSS.log
```

Command used to identify the latest log:

```bash
LATEST=$(ls -t ../../logs/yaib_logs/mimic_demo_xgb_notune_*.log | head -1)
echo $LATEST
```

### 4.6 Error Check

Command:

```bash
grep -Ei "error|traceback|failed|exception" "$LATEST"
```

Result:

```text
- Error message:
2026-06-26 19:21:47 - ERROR - root : Failed to plot hyperparameter importances: Cannot evaluate parameter importances with only a single trial.
2026-06-26 19:21:59 - ERROR - root : Failed to plot hyperparameter importances: Cannot evaluate parameter importances with only a single trial.
2026-06-26 19:21:59 - ERROR - root : Failed to plot hyperparameter importances: Cannot evaluate parameter importances with only a single trial.
2026-06-26 19:21:59 - ERROR - root : Failed to plot hyperparameter importances: Cannot evaluate parameter importances with only a single trial.
2026-06-26 19:21:59 - ERROR - root : Failed to plot hyperparameter importances: Cannot evaluate parameter importances with only a single trial.
2026-06-26 19:22:00 - ERROR - root : Failed to plot hyperparameter importances: Cannot evaluate parameter importances with only a single trial.
2026-06-26 19:22:00 - ERROR - root : Failed to plot hyperparameter importances: Cannot evaluate parameter importances with only a single trial.
2026-06-26 19:22:00 - ERROR - root : Failed to plot hyperparameter importances: Cannot evaluate parameter importances with only a single trial.
2026-06-26 19:22:19 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:19 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:19 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:19 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:19 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:19 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:19 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:19 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:38 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:38 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:38 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:38 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:38 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:38 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:38 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:38 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
Traceback (most recent call last):
    rmtree(tempdir, onerror=onerror)
    return onerror(func, path, exc_info)
OSError: [Errno 39] Directory not empty: '/tmp/pymp-4btrgy71'
2026-06-26 19:22:57 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:57 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:57 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:57 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:57 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:57 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:57 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:22:57 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:22:57 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:57 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:22:57 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:22:57 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:22:57 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:22:57 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:22:57 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:22:57 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:16 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:16 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:16 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:16 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:16 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:16 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:16 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:16 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:16 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:16 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:16 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:16 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:16 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:16 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:16 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:16 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:34 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:34 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:34 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:34 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:34 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:34 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:34 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:34 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:34 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:34 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:34 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:34 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:34 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:34 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:34 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:34 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:52 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:52 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:52 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:52 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:52 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:52 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:52 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:52 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:23:52 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:52 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:52 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:52 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:52 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:52 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:52 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:23:52 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:10 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:10 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:10 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:10 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:10 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:10 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:10 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:10 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:10 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:10 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:10 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:10 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:10 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:10 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:10 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:10 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:28 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:28 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:28 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:28 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:28 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:28 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:28 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:28 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:28 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:28 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:28 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:28 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:28 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:28 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:28 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:28 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:46 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:46 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:46 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:46 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:46 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:46 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:46 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:46 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:46 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:46 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:24:46 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:46 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:46 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:46 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:46 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:24:46 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:04 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:04 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:04 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:04 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:04 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:04 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:04 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:04 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:04 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:04 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:04 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:04 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:04 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:04 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:04 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:04 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:21 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:21 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:21 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:21 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:21 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:21 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:21 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:21 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:21 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:21 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:21 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:21 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:21 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:21 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:21 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:21 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:39 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:39 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:39 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:39 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:39 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:39 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:39 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:39 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:39 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:39 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:39 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:39 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:39 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:39 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:39 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:39 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:57 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:57 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:57 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:57 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:57 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:57 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:57 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:57 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:25:57 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:57 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:57 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:57 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:57 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:57 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:57 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:25:57 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:14 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:14 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:14 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:14 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:14 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:14 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:14 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:14 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:14 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:14 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:14 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:14 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:14 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:14 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:14 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:14 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:32 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:32 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:32 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:32 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:32 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:32 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:32 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:32 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:32 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:32 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:32 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:32 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:32 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:32 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:32 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:32 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:49 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:49 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:49 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:49 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:49 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:49 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:49 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:49 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:26:49 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:49 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:49 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:49 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:49 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:49 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:49 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:26:50 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:07 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:07 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:07 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:07 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:07 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:07 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:07 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:07 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:07 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:07 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:07 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:07 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:07 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:07 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:07 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:07 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:24 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:24 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:24 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:24 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:24 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:24 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:24 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:24 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:24 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:24 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:24 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:24 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:24 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:24 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:24 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:24 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:42 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:42 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:42 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:42 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:42 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:42 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:42 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:42 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:42 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:42 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:42 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:42 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:42 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:42 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:42 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:42 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
Traceback (most recent call last):
    rmtree(tempdir, onerror=onerror)
    return onerror(func, path, exc_info)
OSError: [Errno 39] Directory not empty: '/tmp/pymp-8k5hp53p'
2026-06-26 19:27:59 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:59 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:59 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:59 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:59 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:59 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:59 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:59 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:27:59 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:59 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:59 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:59 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:59 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:59 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:59 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:27:59 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:17 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:17 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:17 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:17 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:17 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:17 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:17 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:17 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:17 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:17 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:17 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:17 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:17 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:17 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:17 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:17 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:34 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:34 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:34 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:34 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:34 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:34 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:34 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:34 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:34 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:34 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:34 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:34 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:34 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:34 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:34 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:34 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:51 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:51 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:51 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:51 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:51 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:51 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:51 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:51 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:28:52 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:52 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:52 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:52 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:52 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:52 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:52 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:28:52 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:09 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:29:09 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:29:09 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:29:09 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:29:09 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:29:09 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:29:09 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:29:09 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:29:09 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:09 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:09 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:09 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:09 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:09 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:09 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:09 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:26 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:29:26 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:29:26 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:29:26 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:29:26 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:29:26 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:29:26 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:29:26 - ERROR - root : Failed to save shap values: 'XGBClassifier' object has no attribute 'test_shap_values'
2026-06-26 19:29:26 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:26 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:26 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:26 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:26 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:26 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:26 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:26 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:26 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:26 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:26 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:26 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:26 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:26 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:26 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
2026-06-26 19:29:26 - ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
```

### 4.7 Metric Check

Command:

```bash
grep -Ei "auc|auroc|auprc|accuracy|f1|precision|recall|score|metric|test|valid|val" "$LATEST"
```

Observed metrics:

```text
Final accumulated results:

- AUROC / AUC: 0.6328 ± 0.0323
- AUPRC / PR: 0.3983 ± 0.0302
- Loss: 0.6803 ± 0.0351
- 95% CI of AUROC / AUC: [0.5647, 0.7008]
- 95% CI of AUPRC / PR: [0.3347, 0.4619]
- Execution time: 458.97 seconds

Accuracy, F1, Precision, and Recall were not reported in the log.
```

### 4.8 Output Files

Command:

```bash
find ../../logs/yaib_logs/ -maxdepth 3 -type f | head -50
```

Generated files:

```text
Fill in important generated files here.
```

---

## 5. Result Summary

Current conclusion:

```text
The YAIB MIMIC demo with XGBClassifier without hyperparameter tuning finished successfully / did not finish successfully.
```

Evidence:

```text
1. The command completed without / with traceback.
2. The log file was generated.
3. The output directory contains experiment results.
4. Evaluation metrics were / were not printed in the log.
```

Important limitation:

```text
This result only proves that the YAIB demo pipeline can run. It does not represent performance on the full MIMIC-IV dataset.
```

---

## 6. Final Conclusion

This YAIB MIMIC demo run was successful for verifying the basic training and evaluation pipeline.

The command completed and printed final accumulated results. The final AUROC/AUC was 0.6328, and the final AUPRC/PR was 0.3983. The total execution time was about 459 seconds.

There were repeated SHAP-related error messages during the run, indicating that SHAP values were not successfully saved or aggregated for XGBClassifier. However, these errors did not interrupt the main evaluation process. Therefore, this run can be treated as a successful demo reproduction, with the limitation that SHAP explanation outputs failed.

---

## 7. What I Learned

1. YAIB can be installed and executed using uv.
2. The `icu-benchmarks train` command is the main entry point for running benchmark experiments.
3. The demo dataset path is `demo_data/mortality24/mimic_demo`.
4. `Mortality24` is a binary classification task.
5. Logs and outputs should be recorded carefully for reproducibility.

---

## 8. Next Steps

1. Run the official tuned XGBClassifier demo with `--tune`.
2. Run the LGBMClassifier demo.
3. Compare the output directory structure between XGBClassifier and LGBMClassifier.
4. Read the YAIB training command parameters carefully.
5. Study how YAIB represents the `Mortality24` task.
6. Wait for full MIMIC-IV access.
7. After full access is available, use the official preprocessing/cohort generation pipeline before running the full ICU mortality experiment.
