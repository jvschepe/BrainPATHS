# Higher-order prediction

A complementary question is whether knowledge of the penultimate state improves prediction of the next state beyond the current state and time.

The experimental checkout workflow compares a participant-specific first-order model, a first-order model allowing count-based partial pooling across participants, and a second-order model with history-specific regularisation. Temporal smoothing and regularisation are tuned in inner trial folds; outer folds evaluate log loss on identical eligible transition opportunities. Held-out trials are excluded from training counts, including pooled counts.

A positive difference (first-order minus second-order log loss) indicates improved prediction on the held-out trials. The current workflow does not provide calibrated inferential p-values or demonstrate generalisation to unseen participants or independent HMM fits. A misspecified first-order model can make history predictive even without genuine higher-order dependence. Duration effects and dependencies across trials may require additional modelling and blocked validation.

```bash
python motif_analysis/run_predictive_experiment.py --help
```

This is experimental software, not a confirmatory test of physiological memory. See [validation](../validation/index.md).
