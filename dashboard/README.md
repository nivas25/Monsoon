# Climate Digital Twin dashboard

Vite + React + MapLibre. The 3D India map paints a 10-day rollout from the local model (`python serve.py --port 8000`).

## Run

```bash
# repo root — loads V1 + DirectRegimeNet, then listens on port 8000
python serve.py --port 8000

# dashboard
cd dashboard
npm install
npm run dev
```

Open http://127.0.0.1:5173. `VITE_API_URL` defaults to `http://localhost:8000` and the client calls `127.0.0.1`. The dev server also proxies `/api` to that port, so a server started before CORS was enabled still works.

## Assumptions

- The 3-day initial state is a July composite (5 July, doy 186), not a NetCDF window. The rollout itself is the model response.
- `doy_sincos` uses θ = 2π · doy / 365, which is the API contract.
- Grid row 0 is the south edge (6.5°N). The canvas flips it so north is up.
- Temperature is drawn in °C and pressure in hPa.
- Bay of Bengal and Arabian Sea shocks use the official boxes from `monsoon_r1.scoring.make_shock`.
- Newsletter is a paid desktop font. The page requests it first, then Newsreader, then Rethink Sans.
- If the model cannot be reached, the map says so and shows a stand-in field. An HTTP or shape error does not silently swap in that stand-in.
