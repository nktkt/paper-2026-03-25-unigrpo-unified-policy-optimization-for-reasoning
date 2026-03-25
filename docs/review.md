# Code Review

## Tests: 48/48 passed (0 failures)
- text_grpo: 8 tests (advantages, loss, clipping, masking, batch)
- flow_grpo: 11 tests (importance ratio, RatioNorm, velocity MSE, step loss)
- flow_matching: 14 tests (ODE, SDE, sigma schedule, sampling, hybrid, FM loss)
- models: 6 tests (text forward/generate, flow forward/gradient)
- mdp: 5 tests (states, transitions, trajectories)
- unigrpo: 3 tests (train step, text loss, model sync)

## Bugs Fixed: 0 (all tests passed on first run)

## Verified Correctness
- [x] Group advantages sum to zero (Eq. 1)
- [x] PPO clipping bounds ratio (Eq. 2)
- [x] SDE step adds noise proportional to σ√Δt (Eq. 3)
- [x] Same-policy importance ratio = 0 (Eq. 4)
- [x] RatioNorm corrects for drift (Eq. 5)
- [x] FlowGRPO averages over SDE timesteps (Eq. 6)
- [x] Joint loss = text + λ·flow (Eq. 7)
- [x] Velocity MSE = ||v_θ - v_ref||² (Eq. 8)
- [x] Hybrid sampling: SDE fraction correct
- [x] No CFG during training (config flag)
