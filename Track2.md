# **Track 2: "Multiverse of Monsoon"**

**Domain:** Earth-System Modelling, Spatiotemporal Deep Learning & Climate Simulation

**Environment:** Provided Indian climate dataset (`india_climate_train.nc`, 2005–2021 daily, `32 × 36` grid) \+ an offline inference server (`serve.py`)

**Team Kit:** [yug-monsoon-kit](https://github.com/OfficialAbhinavSingh/yug-monsoon-kit) (data, API contract, validator and starter server on its [Releases page](https://github.com/OfficialAbhinavSingh/yug-monsoon-kit/releases/tag/v1.0.0))

**Inspired by:** ISRO's Bharatiya Antariksh Hackathon PS-5 (*AI-Powered Digital Twin of India's Climate*)

# **1\. Mission Brief**

Weather apps answer *"Will it rain tomorrow?"* A **Climate Digital Twin** answers: **"How does India's atmosphere evolve, and what happens in an alternate universe if we change the starting conditions?"**

Build a fast, physics-aware Digital Twin of India's weather that can:

1. **Simulate (Timeline Prime):** from the last 3 days of India's state (temperature, rain, wind, pressure, moisture), roll the weather forward day by day without exploding or blurring into a flat average.  
2. **Branch (Multiverse):** accept a localized shock, such as a hotter Bay of Bengal or a weaker monsoon wind, and show how it ripples across India.

**No starter model or baseline weights are provided.** The kit gives you the data, the API contract, a validator and a starter `serve.py` that only handles the API (its placeholder model repeats the last day and scores zero by design).Beyond the Model: Passing the automated benchmark only gets you to the desk review. There you demo your full system: your engine, an interactive map dashboard, and a scientific or social-impact extension of your choice (e.g. crop stress under a stalled monsoon, solar/wind generation, heatwave or flood risk, ensemble uncertainty, or a policy co-pilot).

# **2\. What We Look For**

* **Stable rollouts:** 10 steps or more with no NaN/Inf, rain never negative, no collapse into blurry averages.  
* **Real weather skill:** beat "repeat yesterday" and "climatology", including heavy rain.  
* **Causal shocks:** a shock stays near where it was applied at first, then spreads outward. A zero shock changes nothing.  
* **Real impact:** a dashboard and impact module driven live by your own simulation.

# **3\. Submission**

**Public GitHub repo** with:

* training code and `serve.py` at the repo root  
* model weights **inside the repo** (Git LFS is fine, keep it under 2 GB; nothing is downloaded at evaluation, so a Hugging Face link alone is not enough)  
* dashboard code, separate from the server code  
* a README on how to train and run

**2-page brief (PDF):** page 1 is model design, how you prevent drift and blur, and failure modes. Page 2 is your visualization and the impact use case.

## **Offline run**

Organizers run your repo offline in a sandbox. No internet, no public URL needed:

`python serve.py --port 8000`

* Listen on `0.0.0.0`. Limits: **6 GB RAM, 4 CPU cores, no GPU**. The repo is read-only (write only to `/tmp`).  
* Libraries available: torch (CPU), numpy, scipy, pandas, xarray, scikit-learn, lightgbm, onnxruntime, fastapi, flask, uvicorn. Anything else must be in your repo.

## **API (plain nested JSON lists, raw physical units)**

* `POST /health` returns `{"status": "ready", "model_name": "..."}` once your model is loaded.  
* `POST /simulate`:

```
{ "init_states": "[3, 6, 32, 36]", "doy_sincos": [0.42, -0.91], "steps": 10, "perturbation": "[6, 32, 36] or null" }
```

returns

```
{ "rollout": "[steps, 6, 32, 36]", "inference_ms": 142.5 }
```

* **Channels, in order:** `t2m` (K), `tp` (mm/day), `u10` (m/s), `v10` (m/s), `msl` (Pa), `tcwv` (kg/m²).  
* **Units:** always physical. `stats.json` is only for use inside your model. The perturbation is a physical delta added to `init_states[-1]`.  
* **`doy_sincos`** is for the last input day. Calendar years are never sent.  
* **Timing:** the grader waits up to 120 s for `/health`, then sends each request once. Each 10-step answer must come back in **under 5 s**.  
* Full details: [API\_CONTRACT.md](https://github.com/OfficialAbhinavSingh/yug-monsoon-kit/blob/main/docs/R1_CONTRACT.md)

# **4\. Provided Assets & Quick Start**

From the [team kit](https://github.com/OfficialAbhinavSingh/yug-monsoon-kit):

* `india_climate_train.nc` \+ `stats.json`: 2005–2021 daily data, 6 dynamic channels and 2 static channels (`land_sea_mask`, `orography_m`, bundle them with your model).  
* `API_CONTRACT.md`, a **schema validator** (`python -m monsoon_r1.schema_validator http://localhost:8000`), and a starter `serve.py`.

**Quick start:**

1. Install the kit and download the data from the Releases page.  
2. Copy the starter `serve.py` into your repo root and replace `simulate()` with your model.  
3. Run `python serve.py --port 8000` and check it with the validator.  
4. Add weights, dashboard and brief, then submit before the deadline. The repo is frozen after that.

# **5\. Evaluation**

## **Stage 1: automatic (100 points)**

The grader sends **8 hidden requests**: 5 real weather windows from 2023–24 (monsoon onset, heavy rain, heatwave, cyclone, winter disturbance) and 3 shocks (warm Bay of Bengal, weaker Arabian Sea wind, and a zero shock that must change nothing).

| Part | Points | What it checks |
| :---- | :---- | :---- |
| Forecast skill | 45 | Error (30) and heavy-rain hits (15), at days 1, 4 and 8, against the better of "repeat yesterday" and climatology |
| Dynamics | 25 | No blur (10), shocks stay local then spread outward and stay stable (15) |
| Repo check | 15 | No weather APIs, no hardcoded dates or data archives, real training code, weights included |
| Brief | 15 | Read by a person |

**To qualify:** valid outputs on all 8 requests, beat "repeat yesterday" at day 4, and react sensibly to at least one shock. The **Top 10** qualifying teams by score go through.

## **Stage 2: desk review and Round 3 finals**

Top 10 do a live demo: judges apply a new shock on the spot, review your impact extension, and ask about your model's design and limits. The **Top 2** go to the finals. This stage is judged by people.

# **6\. Ground Rules**

* **Offline only.** No external weather APIs or internet at inference. Everything must come from your model and the provided inputs.  
* **No lookup tricks.** Hardcoded dates, lookup tables or shipped archives of past weather fail the shock tests and the repo scan, and lead to disqualification.  
* **Real coupling.** Your dashboard must run on live output from your own `/simulate`, not pre-rendered results.  
* **Frozen at the deadline.** Changes after the deadline are ignored.  
* **Original work.** Repo, training, weights and dashboard are built during the hackathon. Open-source libraries are fine.