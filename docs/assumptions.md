# Assumptions and Limitations

## Assumptions
1. **Simple models as stand-ins.** Real system uses Bagel (7B+ params). We use tiny MLPs/Transformers.
2. **σ schedule follows cosine.** Paper doesn't specify exact σ_tk; we use cosine schedule.
3. **FlowGRPO-Fast window = first 30% of timesteps.** Paper says "continuous time window" without exact %.
4. **λ=1** as stated in the paper for equal text/image weighting.
5. **Group size G=4** default for testing (paper likely uses larger).
6. **Velocity field v_θ is parameterized by a small U-Net or MLP** for testing.

## Known Limitations
1. No real image generation capability without pretrained flow model
2. No Bagel backbone - text generation uses simple Transformer
3. Reward model is a placeholder - real system uses InternVL-finetuned
4. Cannot reproduce paper's TA/GenEval scores
5. No multi-round interleaved generation (paper's future work)
6. RatioNorm formula assumes Gaussian transitions which hold exactly only for flow-SDE
