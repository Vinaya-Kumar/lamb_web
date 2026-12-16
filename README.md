# DeepSpeed ZeRO-1/2/3: GPT-2 medium on 20231101.es


## 1. One-time setup (both nodes)

### 1.1 Create the DeepSpeed venv
Open a **fresh shell**, with no Alpa venv or conda active.
```bash
cd ~/deepspeed_gpt2
bash setup_env.sh                       # installs torch 2.4.1+cu118, deepspeed 0.14.4,
                                        # transformers 4.45.2, tokenizers 0.20.x, datasets 2.21.0
source ~/venvs/deepspeed/bin/activate
python -c "import torch, numpy, tokenizers; print(torch.__version__, torch.cuda.is_available(), numpy.__version__, tokenizers.__version__)"
# expect: 2.4.1+cu118 True 1.24.x 0.20.x
```
- If pip times out on PyPI, rerun the failing `pip install` with `--default-timeout=120 --retries 10`. You don't need to recreate the venv.
- If you installed with an older copy of the kit (`tokenizers 0.19`), upgrade it. Otherwise loading the tokenizer fails with *"data did not match any variant of untagged enum ModelWrapper"*:
  ```bash
  pip install "transformers==4.45.2" "tokenizers>=0.20,<0.21"
  ```

### 1.2 ssh (node1)
The launcher uses `pdsh` to start processes over ssh on **both** IPs, **including node1 itself**, and it cannot answer prompts. Test it:
```bash
ssh -o BatchMode=yes 192.168.1.22 hostname
ssh -o BatchMode=yes 192.168.1.23 hostname
```
Both must print a hostname with no prompt. If not:

| Error | Fix (on node1) |
|---|---|
| `Host key verification failed` | `ssh -o StrictHostKeyChecking=accept-new <IP> hostname` |
| `Permission denied` on 192.168.1.22 | `cat ~/.ssh/*.pub >> ~/.ssh/authorized_keys; chmod 600 ~/.ssh/authorized_keys` |
| `Permission denied` on 192.168.1.23 | Add node1's public key to node2's `~/.ssh/authorized_keys` |

Check that `pdsh` is installed: `which pdsh`, or `sudo apt-get install -y pdsh`.

### 1.3 Copy the code to node2
```bash
rsync -a --delete ~/deepspeed_gpt2/ 192.168.1.23:~/deepspeed_gpt2/
md5sum ~/deepspeed_gpt2/train_ds.py; ssh 192.168.1.23 md5sum ~/deepspeed_gpt2/train_ds.py   # must match
```
Repeat this every time you change any file. If the two nodes run different versions of `train_ds.py`, the run breaks or gives wrong results.

### 1.4 Tokenize the dataset (node1, once), then copy to node2
```bash
source ~/venvs/deepspeed/bin/activate && cd ~/deepspeed_gpt2
export LAMB=/mnt/cephfs/east/v5cb_0000413243/309afbc6-6f04-4eca-b56d-1d29a1c4b3da_lamb/LaMB_v5cb
python prepare_data.py \
  --dataset_path   $LAMB/tmp_datasets/datasets/wikimedia___wikipedia/20231101.es-31a8eb8e26a3d2e8 \
  --tokenizer_path $LAMB/tokenizers/es \
  --block_size 64 --train_percentage 2 --num_proc 1 --rounding round \
  --out ~/deepspeed_gpt2_data/eswiki_20231101_es_64
rsync -a ~/deepspeed_gpt2_data/ 192.168.1.23:~/deepspeed_gpt2_data/
ls ~/deepspeed_gpt2_data/eswiki_20231101_es_64/meta.json; ssh 192.168.1.23 ls ~/deepspeed_gpt2_data/eswiki_20231101_es_64/meta.json
```
The script must end with `Saved 1,505,822 sequences x 64 tokens`. It writes nothing to CephFS.

#### Alternative: reuse Alpa's cached blocks instead of re-tokenizing
Alpa's runs already tokenized and grouped the same 2% split. The results are the `cache-*.arrow` files next to the raw shards on CephFS. `data_from_alpa_cache.py` finds the right one and makes the same local copy, without re-tokenizing:
```bash
python data_from_alpa_cache.py --list      # inspect: shows tokenized / grouped caches, their block size and row counts
python data_from_alpa_cache.py             # defaults: your CephFS cache + tokenizer, block 64, out = ~/deepspeed_gpt2_data/eswiki_20231101_es_64
rsync -a ~/deepspeed_gpt2_data/ 192.168.1.23:~/deepspeed_gpt2_data/
```
How it picks the file:
- It keeps only "grouped" caches with 64-token rows. Caches from other block sizes (e.g. 1024) and tokenized-only caches are ignored. Caches written by several workers (`cache-<id>_0000i_of_0000N.arrow`) are joined back together.
- Alpa caches the **validation** split too, and it's almost the same size as the training split. The script identifies the **train** split by checking that its first block equals the first 64 tokens of article 0. The training split starts there; the validation split starts later.
- It refuses if no file or more than one file matches, or if the token ids don't fit the tokenizer's vocab. Use `--use <path from --list>` to force a specific file, or fall back to `prepare_data.py`.

The output (`input_ids` as int32, plus `meta.json` with `"source": "alpa_cache"`) is identical in format to `prepare_data.py`'s, so the training steps are unchanged. Expect `Saved 1,505,822 sequences x 64 tokens`. If the count differs, the cache came from a run with different settings, so use `prepare_data.py`.

---

## 2. Before **every** run

1. **The GPUs must be free on both nodes.** Alpa/Ray workers (`MeshHostWorker`) hold about 20 GB per GPU and cause out-of-memory errors:
   ```bash
   nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
   ssh 192.168.1.23 nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
   ```
   Both must print nothing. If Ray is running, stop it with the full path, because `sudo` resets `PATH`:
   ```bash
   sudo /home/ubuntu/my_new_venv/bin/ray stop --force
   ssh 192.168.1.23 "sudo /home/ubuntu/my_new_venv/bin/ray stop --force"
   ```
   **Don't kill an Alpa job you need.** First check what it is: `ps -o pid,user,etime,args -p <pid>`.
2. **No leftover DeepSpeed processes.** Ctrl-C stops the launcher but not the processes it started over ssh:
   ```bash
   pkill -f train_ds.py; pkill -f deepspeed.launcher
   ssh 192.168.1.23 'pkill -f train_ds.py; pkill -f deepspeed.launcher'
   ```
3. **The scheduler (LaMB) won't place a job on these nodes** during the run.

---

## 3. Smoke test (about 5 min per stage)

```bash
source ~/venvs/deepspeed/bin/activate && cd ~/deepspeed_gpt2
MODEL_CONFIG=/mnt/cephfs/east/v5cb_0000413243/309afbc6-6f04-4eca-b56d-1d29a1c4b3da_lamb/LaMB_v5cb/checkpoints/job-003/nodrop_config.json \
OUT_ROOT=~/ds_smoke EXTRA_ARGS="--max_steps 30 --log_interval 10" bash run_all_zero.sh
```
Check these in the output:
- The `cmd = pdsh …` line contains `--data_dir …_es_64` and `--model_config /mnt/cephfs/…/nodrop_config.json`. **The path must start with `/mnt/cephfs`.**
- `=== ZeRO-1 | GPT-2 L=24 h=1024 V=50257 (354.8M params) | world=4 | seq=64 | micro=32 accum=1 global=128`
- `step 10/30 … s/step … TFLOPS/GPU … ETA`, and the loss falls from about 10.

At startup, two lines saying `OVERFLOW! … Skipping step` are normal (fp16 loss-scale calibration).

---

## 4. Full one-epoch runs in `screen` (node1)

Use **full paths** inside screen. A new screen session starts a fresh shell, so variables like `$LAMB` from your old terminal are empty there. An empty `$LAMB` turns the config path into `/checkpoints/...` and every stage fails.

```bash
screen -S ds_full
```
Inside the session:
```bash
source ~/venvs/deepspeed/bin/activate
cd ~/deepspeed_gpt2
MODEL_CONFIG=/mnt/cephfs/east/v5cb_0000413243/309afbc6-6f04-4eca-b56d-1d29a1c4b3da_lamb/LaMB_v5cb/checkpoints/job-003/nodrop_config.json \
bash run_all_zero.sh 2>&1 | tee ~/ds_full_run.log
```
Detach with **Ctrl-A, then D**. The three stages run one after another, each writing to `~/deepspeed_gpt2_runs/zeroN/`.

| Task | Command |
|---|---|
| List sessions | `screen -ls` |
| Reattach | `screen -r ds_full` |
| Follow progress | `tail -f ~/deepspeed_gpt2_runs/zero1/train.log \| grep -E "step\|SUMMARY"` |
| Latest timing | `tail -3 ~/deepspeed_gpt2_runs/zero1/steps.csv` |
| Run one stage only | add `STAGES="2"` before `bash run_all_zero.sh` |
| Stop everything | Ctrl-C in the session, then the `pkill` commands in section 2 |

**Expected duration:** ~8–11 s/step × 11,764 steps ≈ **26–37 h per stage** for ZeRO-1. ZeRO-2 should be similar; ZeRO-3 will be slower. The runs are network-bound: each step synchronizes ~0.7 GB of fp16 gradients between the nodes.

### 100-step runs (to compare against a 100-step Alpa run)
```bash
MODEL_CONFIG=/mnt/cephfs/east/v5cb_0000413243/309afbc6-6f04-4eca-b56d-1d29a1c4b3da_lamb/LaMB_v5cb/checkpoints/job-003/nodrop_config.json \
OUT_ROOT=~/ds_100steps EXTRA_ARGS="--max_steps 100 --log_interval 10" bash run_all_zero.sh 2>&1 | tee ~/ds_100steps.log
```

---

## 5. Results

The table and CSV are produced automatically at the end of `run_all_zero.sh`. To regenerate them:
```bash
python collect_results.py --out_root ~/deepspeed_gpt2_runs     # or ~/ds_100steps
```
This prints a markdown table and writes `zero_results.csv`. Each `zeroN/` folder contains:

| File | Contents |
|---|---|
| `summary.json` | final metrics, per-rank peak memory, all settings used |
| `steps.csv` | per-interval step time, loss, LR, tokens/s, TFLOPS/GPU, loss scale |
| `train.log` | full log from both nodes |
| `ds_config.json` / `model_config.json` | the exact DeepSpeed and model config used |
| `launcher.json` | wall time of the whole `deepspeed` command |

### Metric definitions
| Field | Meaning | Use as |
|---|---|---|
| `train_makespan_s` | first step start → last step end (barrier-synchronized on both nodes) | **Makespan** of the training loop |
| `job_makespan_s` | Python start → end of training, max over ranks | adds model/data/engine setup |
| `launcher_wall_s` | the whole `deepspeed` command | whole-job makespan |
| `avg_tflops_per_gpu` | total FLOPs / `train_makespan_s` / 4 / 1e12 | **Average TFLOPS** |
| `steady_state_tflops_per_gpu` | same, excluding the first log interval | compare with Alpa's logged TFLOP/s |
| `fp16_skipped_steps` | updates skipped for fp16 overflow (still counted in FLOPs) | sanity check, normally 2–3 |

### Comparing with Alpa
| Alpa | DeepSpeed |
|---|---|
| Wall time of the whole command (`ALPA_MAKESPAN_S`) | `launcher_wall_s` |
| Average logged `TFLOP/s` excluding the first interval (which includes compilation) | `steady_state_tflops_per_gpu` |
| "Initial compilation completed" time | no equivalent; report separately |

Compare runs that did the **same number of steps** (100 vs 100, or a full epoch vs a full epoch). Alpa's makespan also includes dataset tokenization, compilation/profiling and a final model save. DeepSpeed's doesn't: its tokenization was done once by `prepare_data.py`, and it saves no checkpoints.

---


## 6. Files

| File | Runs on | Purpose |
|---|---|---|
| `setup_env.sh` | both | creates `~/venvs/deepspeed` |
| `prepare_data.py` | node1, once | tokenizes and packs the first 2% into 64-token blocks |
| `data_from_alpa_cache.py` | node1, once | alternative to `prepare_data.py`: reuses Alpa's cached 64-token blocks |
| `train_ds.py` | both (started by the launcher) | the training loop and metrics |
| `run_all_zero.sh` | node1 | runs ZeRO-1 → 2 → 3, then collects results |
| `hostfile` | node1 | `192.168.1.22 slots=2` / `192.168.1.23 slots=2` |
| `collect_results.py` | node1 | builds the results table and CSV |
| `run_torchrun_node.sh` | both | fallback without pdsh: `bash run_torchrun_node.sh <0\|1> <stage>` on each node |

Variables you can override when calling `run_all_zero.sh`: `STAGES` (default `"1 2 3"`), `GBS` (128), `MBS` (32), `MODEL_CONFIG`, `TOKENIZER_PATH`, `DATA_DIR`, `OUT_ROOT` (`~/deepspeed_gpt2_runs`), `MASTER_ADDR` (192.168.1.22), `MASTER_PORT` (29600), `EXTRA_ARGS` (extra `train_ds.py` flags, e.g. `--max_steps 100`). NCCL settings `NCCL_SOCKET_IFNAME=enp9s0` and `NCCL_IB_DISABLE=1` are set inside the script.
