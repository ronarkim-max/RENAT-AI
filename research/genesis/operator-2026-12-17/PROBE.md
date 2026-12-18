# Continuous timing pilot · prereg before simulation
No side sensor or lag dictionary. Three reset trials with two unit impulses per trial,
second at 1+8t, t in [0,1], reserved horizon 10 each. One scalar observation.
Predict 32-point response curve after each trial. Training pool 4096 mixed
recovery and switching devices. Independent 512 each same, damped oscillation,
visual overlap. Synthetic. Seeds 3/17/41. Compare learned state-conditioned
timing vs retrained open loop, fixed thirds, policy-state swap, memory reset,
and empirical Gaussian conditioning with same learned measurements or fixed
thirds. Mean device RMSE primary. Require every seed better than open loop
and swap on same before attributing adaptive gain, plus beats fixed Gaussian
on both unseen panels for generalization. No locked tests, no promotion.
Report active time separately from reserved time. Save best and worst traces.
