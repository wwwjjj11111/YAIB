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
2. Run the LGBMClassifier demo. — DONE (Experiment 5, 2026-08-30: AUC 0.6593 with --cpu)
3. Compare the output directory structure between XGBClassifier and LGBMClassifier. — DONE (both produce repetition_{0..4}/fold_{0..4} + aggregated_test_metrics.json)
4. Read the YAIB training command parameters carefully. — DONE (see Experiments 2-5)
5. Study how YAIB represents the `Mortality24` task.
6. Wait for full MIMIC-IV access.
7. After full access is available, use the official preprocessing/cohort generation pipeline before running the full ICU mortality experiment.
8. (New) Investigate the SHAP aggregation failure ("cannot concat empty list") affecting XGB and LGBM.
9. (New) Try the official tuned run with `--tune --cpu` to see Optuna-selected hyperparameters.
10. (New) For full-data runs: consider how to avoid the 7-rank duplicate CV execution (e.g. CUDA_VISIBLE_DEVICES to force devices=1, or a code fix in train_common).

---

## 9. Demo Experiment 2: Debug Smoke Test (LGBMClassifier with --debug)

Date: 2026-08-30

### 9.1 Experiment Purpose

```text
Smoke test: verify the YAIB training pipeline runs end-to-end using LGBMClassifier and the --debug flag, which limits the run to 1% of the data for a quick sanity check.
```

### 9.2 Running Command

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4

uv run icu-benchmarks train \
    -d demo_data/mortality24/mimic_demo \
    -n mimic_demo \
    -t BinaryClassification \
    -tn Mortality24 \
    -m LGBMClassifier \
    --seed 2222 \
    -l ../../logs/yaib_logs/ \
    --debug \
    2>&1 | tee ../../logs/yaib_logs/mimic_demo_lgbm_debug_$(date +%Y%m%d_%H%M%S).log
```

### 9.3 Log File

```text
../../logs/yaib_logs/mimic_demo_lgbm_debug_YYYYMMDD_HHMMSS.log
```

### 9.4 Result

Result:

```text
FAILED with a Python traceback during data preprocessing.
```

Traceback (core part):

```text
File ".../icu_benchmarks/data/split_process_data.py", line 581, in make_single_split_polars
    if labels.value_counts().min().item(0, 1) < cv_folds:
TypeError: '<' not supported between instances of 'NoneType' and 'int'
```

Relevant log lines before the crash:

```text
2026-08-30 16:39:07 - INFO - root : Using only 1% of the stay_id's for debugging. Note that this might lead to errors for small datasets.
```

### 9.5 Root Cause

```text
The --debug flag subsamples only 1% of the stay_ids. The mimic_demo cohort contains only 99 stays, so 1% of 99 is effectively 0 (or 1) stays. The label column becomes empty (or nearly empty), so labels.value_counts().min() returns None, and the comparison None < cv_folds (5) raises a TypeError.

This is an upstream YAIB bug: the class-count check in make_single_split_polars does not handle an empty label series. It is not caused by local modifications (split_process_data.py is unmodified in the working tree).
```

### 9.6 Conclusion

```text
The --debug flag is incompatible with the tiny demo cohort (99 stays). For smoke testing the demo, run without --debug: the full demo is already small and runs in minutes. The debug mode is intended for large full-size datasets (e.g. full MIMIC-IV), not for demo data.
```

### 9.7 Lesson Learned

```text
When piping the run through `2>&1 | tee ...`, the bash exit code is the exit code of tee (0), not of the python process. The pipeline crashed but the shell reported success. Always check the log for tracebacks, or capture the real exit code with ${PIPESTATUS[0]}.
```

---

## 10. Demo Experiment 3: LGBMClassifier Without Tuning (default min_child_samples)

Date: 2026-08-30

### 10.1 Experiment Purpose

```text
Run the LGBMClassifier demo without hyperparameter tuning, using the default hyperparameters from configs/prediction_models/LGBMClassifier.gin. This is a pipeline sanity check and a baseline for the official command (which overrides min_child_samples).
```

### 10.2 Running Command

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4

uv run icu-benchmarks train \
    -d demo_data/mortality24/mimic_demo \
    -n mimic_demo \
    -t BinaryClassification \
    -tn Mortality24 \
    -m LGBMClassifier \
    --seed 2222 \
    -l ../../logs/yaib_logs/ \
    2>&1 | tee ../../logs/yaib_logs/mimic_demo_lgbm_notune_$(date +%Y%m%d_%H%M%S).log
```

### 10.3 Log File

```text
../../logs/yaib_logs/mimic_demo_lgbm_notune_20260830_165354.log
```

### 10.4 Exit Code

```bash
echo ${PIPESTATUS[0]}
0
```

### 10.5 Hyperparameters Actually Used

```text
The --tune flag was NOT set, but YAIB still runs an Optuna study with 1 trial and samples hyperparameters randomly from the search bounds in LGBMClassifier.gin:

LGBMClassifier.colsample_bytree = 0.8172241203606618  (bound (0.33, 1.0))
LGBMClassifier.max_depth       = 4                     (bound (3, 7))
LGBMClassifier.num_leaves      = 110                   (bound (8, 128, log))
LGBMClassifier.subsample       = 0.8171307408530554    (bound (0.33, 1.0))
LGBMClassifier.min_child_samples = 1000                (fixed scalar in gin, NOT a bound)

Note: without --tune, hyperparameters are randomly sampled from the bounds, so results depend on the random seed even for "no tuning" runs.
```

### 10.6 Result

```text
Pipeline completed successfully (exit code 0, all 25 folds trained), BUT the model is degenerate:

Accumulated results:
  avg loss = 0.5175, avg AUC = 0.5, avg PR = 0.2121
  execution time = 353.42 s

Every fold has AUC = 0.5 (random guessing). LightGBM log shows:
  "There are no meaningful features which satisfy the provided configuration."
  "Number of data points in the train set: 64, number of used features: 0"
```

### 10.7 Root Cause

```text
LGBMClassifier.min_child_samples = 1000 is a fixed scalar in the gin config, but the demo training set has only ~64 stays. LightGBM requires at least 1000 samples in a leaf, so no split is possible, the model predicts a constant, and AUC collapses to 0.5.

This is exactly why the official README command overrides this parameter with -hp LGBMClassifier.min_child_samples=10.
```

### 10.8 Output Files

```text
logs/yaib_logs/mimic_demo/Mortality24/LGBMClassifier/2026-08-30T16-53-59/
├── aggregated_test_metrics.json      (25 folds, all AUC=0.5)
├── accumulated_test_metrics.json
├── hyperparameter_tuning_logs.db     (Optuna study, 1 trial)
└── repetition_{0..4}/fold_{0..4}/    (per-fold outputs)
```

### 10.9 Error Check

```text
Non-fatal error, identical to the previous XGB run:
  ERROR - root : Error aggregating or writing SHAP values: cannot concat empty list
The main training and evaluation pipeline was not interrupted.
```

---

## 11. Demo Experiment 4: LGBMClassifier with min_child_samples=10 (official command)

Date: 2026-08-30

### 11.1 Experiment Purpose

```text
Run the official README quickstart command for LGBMClassifier with -hp LGBMClassifier.min_child_samples=10, without hyperparameter tuning. Expected to fix the degenerate AUC=0.5 from Experiment 3.
```

### 11.2 Running Command

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4

uv run icu-benchmarks train \
    -d demo_data/mortality24/mimic_demo \
    -n mimic_demo \
    -t BinaryClassification \
    -tn Mortality24 \
    -m LGBMClassifier \
    -hp LGBMClassifier.min_child_samples=10 \
    --seed 2222 \
    -l ../../logs/yaib_logs/ \
    2>&1 | tee ../../logs/yaib_logs/mimic_demo_lgbm_notune_mcs10_$(date +%Y%m%d_%H%M%S).log
```

### 11.3 Log File

```text
../../logs/yaib_logs/mimic_demo_lgbm_notune_mcs10_20260830_171237.log
```

### 11.4 Result

```text
FAILED. Exit code 137. The run crashed after ~33 minutes with a PyTorch distributed (NCCL) timeout:

  what(): [PG ID 0 PG GUID 0(default_pg) Rank 3] Process group watchdog thread terminated with exception:
  [Rank 3] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=198, OpType=ALLREDUCE, NumelIn=1,
  NumelOut=1, Timeout(ms)=1800000) ran for 1800015 milliseconds before timing out.

  [rank: 1] Child process with PID 456454 terminated with code -6. Forcefully terminating all other processes...
```

### 11.5 Root Cause

```text
1. train_common (icu_benchmarks/models/train.py) sets `devices = max(torch.cuda.device_count(), 1)`. On this server torch sees 7 GPUs, so PyTorch Lightning initializes DDP with 7 processes even for a CPU-only LightGBM model.

2. Lightning's subprocess launcher re-executes main() in every rank, so each of the 7 ranks creates its own run directory and re-runs the ENTIRE 5x5 nested CV loop independently. Evidence: 7 separate run dirs were created for the same fold, e.g. 2026-08-30T17-12-51, 17-12-51.364990, 17-12-51.381949, ... (one per rank). This also happened in Experiment 3 (dirs 16-54-08, 16-54-08.971272, ...).

3. Real training (min_child_samples=10) makes fold durations vary, ranks drift apart, and the NCCL ALLREDUCE collective stalls until the 30-minute watchdog timeout kills the process group. Lightning then force-terminates everything (exit 137).

Note: Experiment 3 survived only because degenerate folds were uniformly fast (~10s), so the ranks stayed in sync.
```

### 11.6 Workaround

```text
Use the --cpu flag for tree/ML models: LGBM/XGB are CPU-only anyway, and accelerator="cpu" avoids multi-process DDP and NCCL. Alternative: CUDA_VISIBLE_DEVICES=0 to force a single device. This is also more polite on the shared 7-GPU server.
```

### 11.7 Follow-up

```text
Rerun with --cpu, see Experiment 5.
```

---

## 12. Demo Experiment 5: LGBMClassifier min_child_samples=10 with --cpu

Date: 2026-08-30

### 12.1 Experiment Purpose

```text
Rerun the official command with the --cpu flag to avoid the 7-GPU DDP / NCCL timeout from Experiment 4. Before running, GPU and CPU occupancy of the shared server was checked: user yhli was training on GPU 3 and GPU 4, GPUs 0/1/5/6 were idle, CPU load was ~12/256 cores. The --cpu variant uses no GPU at all, so it cannot conflict with other users' GPU jobs.
```

### 12.2 Running Command

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4

uv run icu-benchmarks train \
    -d demo_data/mortality24/mimic_demo \
    -n mimic_demo \
    -t BinaryClassification \
    -tn Mortality24 \
    -m LGBMClassifier \
    -hp LGBMClassifier.min_child_samples=10 \
    --seed 2222 \
    -l ../../logs/yaib_logs/ \
    --cpu \
    2>&1 | tee ../../logs/yaib_logs/mimic_demo_lgbm_mcs10_cpu_$(date +%Y%m%d_%H%M%S).log
```

### 12.3 Server Check Before Running

```text
GPU: GPU 3 (2487 MiB, 26%) and GPU 4 (2479 MiB, 6%) used by user yhli (pi_dec_diffusion_maniskill2 training).
     GPUs 0/1/2/5/6 idle. CPU: load average 12.09 on 256 cores (~5%). RAM: 326 GB available.
```

### 12.4 Observations

```text
1. --cpu works for the accelerator: log shows "GPU available: True (cuda), used: False". No GPU process is created, so there is zero interference with yhli's GPU jobs.

2. However, Lightning still initializes a distributed process group with 7 members (MEMBER: 1/7 ... 7/7) on the CPU backend, and every rank still re-executes main() and creates its own run directory. The 7x duplication of the CV loop persists even with --cpu; it only changes the distributed backend from NCCL (GPU) to gloo (CPU), which removes the GPU-contention timeout risk.

3. CPU cost is bounded: 7 ranks x OMP_NUM_THREADS=4 = at most 28 threads on a 256-core machine. No conflict with other users.
```

### 12.5 Result

```text
SUCCESS. Exit code 0. All 25 folds completed. Duration: 11 min 37 s (697 s).

Accumulated results:
  avg loss = 0.5035, avg AUC = 0.6593, avg PR = 0.4185
  std AUC = 0.0292, 95% CI AUC = (0.5978, 0.7208)
  std PR  = 0.0297, 95% CI PR  = (0.3559, 0.4810)

Per-fold AUC range: 0.2600 - 0.9688 (high variance, expected for a 99-stay demo cohort).

Model verification: LightGBM used 170-174 features (Experiment 3 used 0), no "no meaningful features" warnings.
This indirectly confirms that -hp LGBMClassifier.min_child_samples=10 took effect.

Comparison with Experiment 1 (XGBClassifier, no tune): AUC 0.6328, PR 0.3983, 459 s.
LGBM (mcs=10) is slightly better on this demo cohort: AUC 0.6593, PR 0.4185.
```

### 12.6 Notes on the -hp Binding

```text
CLI bindings passed via -hp (e.g. LGBMClassifier.min_child_samples=10) are applied by gin's
parse_config_files_and_bindings but are NOT echoed anywhere in the log. The "Binding Hyperparameters"
log lines only show the parameters sampled by the Optuna-based hyperparameter module. The only way to
verify a -hp binding is indirect: model behavior (e.g. number of used features) or the results.
```

---

## 13. Cross-Experiment Summary (Mortality24 Demo)

| Experiment | Model / Setting | Result | Time | Notes |
| --- | --- | --- | --- | --- |
| 1 (2026-06-26) | XGBClassifier, no tune | AUC 0.6328, PR 0.3983 | 459 s | 7-rank DDP, SHAP errors (non-fatal) |
| 2 (2026-08-30) | LGBM, --debug | CRASH | ~10 s | --debug uses 1% of stays; incompatible with 99-stay demo (upstream bug) |
| 3 (2026-08-30) | LGBM, default hyperparams | AUC 0.5 (degenerate) | 353 s | min_child_samples=1000 > 64 train samples -> no splits |
| 4 (2026-08-30) | LGBM, mcs=10 | CRASH (exit 137) | 33 min | 7-GPU DDP NCCL timeout on shared server |
| 5 (2026-08-30) | LGBM, mcs=10, --cpu | **AUC 0.6593, PR 0.4185** | 697 s | CPU-only, no GPU conflict, gloo backend |

Key takeaways:

```text
1. On this 7-GPU shared server, ALWAYS check GPU/CPU occupancy before running (see experiment 4).
2. For tree models (LGBM/XGB), use --cpu: they are CPU-only anyway, and it avoids the fragile
   7-process DDP / NCCL setup entirely.
3. Even with --cpu, YAIB still spawns 7 processes that each re-run the full CV loop (7x duplicated work,
   each rank writes its own run directory). This is a YAIB design quirk to keep in mind for full-data runs,
   where the duplication would waste significant resources.
4. The demo cohort is tiny (99 stays): expect high metric variance (AUC 0.26-0.97 across folds).
5. SHAP aggregation fails for both XGB and LGBM ("cannot concat empty list") - non-fatal, but SHAP
   outputs are missing from the logs.
```
