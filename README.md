# Beyond Pitch Control: Measuring Defensive Fragility in Football

*Zayan Niaz · PySport Analytics Cup II*  
[Three-minute project presentation](https://www.youtube.com/watch?v=WMUACr21Su8)

## Motivation

Two defenses might control the same space yet differ in their dependence on individual players. Pressing can improve control while exposing other areas or isolating the presser.

I develop a defensive criticality framework to identify points of failure, quantify defensive redundancy, and examine their evolution. As an application, I analyze pressing to see if gaining spatial control necessarily make a defense more robust?

## Methodology

### Competing-risks pitch control

Building on Spearman [1, 2] and Shaw [3], I formulate pitch control as a competing-risks process. Estimated interception times incorporate position, directional velocity, reaction time and maximum speed; a logistic distribution represents arrival uncertainty.

Let $A_i(x,s)$ be player $i$'s probability of reaching target $x$ by time $s$, $T_b(x)$ the ball's arrival time, and $r_i$ the player's control rate. At time $u$ after ball arrival, the cause-specific hazard is

$$
h_i(x,u)=r_i A_i(x,T_b(x)+u).
$$

No-control survival and individual control by horizon $U$ are

$$
S(x,u)=\exp\left[-\sum_j\int_0^u h_j(x,v)\,dv\right],
\qquad
p_i(x)=\int_0^U S(x,u)h_i(x,u)\,du.
$$

Cumulative hazards have an analytical softplus form. Allocating interval survival losses by cumulative hazard increments conserves probability including residual $S(x,U)$. I use 0.7 s reaction time, 5 m/s player speed, 0.45 s arrival-time standard deviation, 15 m/s ball speed, uniform 4.3/s rates, a 2.5 m grid and 0.01 s integration over 10 s. Batched NumPy calculations reuse hazards for removals.

### Defensive criticality and redundancy

Summing defenders' probabilities gives $P_D(x)$. Removing each outfield defender from the competing-risks process while retaining the goalkeeper and remaining hazards defines individual criticality:

$$
C_i(x)=P_D(x)-P_D^{(-i)}(x).
$$

Teammates absorb $B_i(x)=p_i(x)-C_i(x)$ of the player's contribution; replacement capacity is $B_i/p_i$ when defined (ratio of weighted averages for regional summaries).

Local fragility is the maximum individual removal loss at each location:

$$
F(x)=\max_{i\in D_{\mathrm{outfield}}} C_i(x).
$$

With spatially weighted averages (bars),

$$
W_{\mathrm{local}}=\bar P_D-\bar F,
\qquad
W_{\mathrm{global}}=\bar P_D-\max_i\bar C_i.
$$

Local worst-case control permits different removal identities across locations; global worst-case control removes one fixed defender throughout the region. Dependency concentration, $\max_i\bar C_i/\bar F$ (when defined), measures how concentrated those vulnerabilities are.

## Application: pressing and defensive robustness

Using SkillCorner tracking, dynamic events and phases [4], I evaluate 649 pressing chains from 10 of 20 supplied matches with verifiable participation and eligible tracking. Each chain is sampled at 2 Hz from −2 to +3 seconds relative to logical onset, retaining the original pressing team.

Fixed Gaussian weights (15 m bandwidth around the onset ball) emphasize a consistent region. Current ball positions still inform travel times. Across 7,139 evaluations, probability conservation errors were below $10^{-15}$, with no integration-horizon warnings. A six-snapshot refinement to 0.005 s changed pointwise criticality by at most $3.2\times10^{-5}$.

At +3 seconds, 347 chains gain defensive control; 278 (80.1%) also gain fragility. **72 of 347 (20.7%) gain control but lose local worst-case control**, while 35 (10.1%) lose global worst-case control.

In roughly one in five control-gaining chains, increased exposure to local defender removal outweighs additional control. Conventional pitch control alone would overlook this decline in robustness.

The local trade-off occurs across all ten matches. Requiring both control gains and robustness losses to exceed one percentage point leaves 32 of 321 gainers (10.0%). It persists with dynamic ball weights (61/400 gainers, 15.3%) and continuous phase-confirmed defensive contexts (45/173, 26.0%).

![Change in defensive control and mean local fragility across 649 pressing chains](figures/control_robustness_tradeoff.png)

*Figure 1. Above the diagonal, the change in fragility exceeds that in control; highlighted chains gain control but lose local robustness.*

### Tactical case: Brisbane Roar vs Adelaide United

In a retrospectively selected sequence around the 75th minute, Brisbane's O'Shea, Shour and Struick converge toward the ball and engage Clough. Struick subsequently presses Alagich individually, with teammates further behind. At +3 s, he is 2.3 m from the ball; the next closest teammate is 10.8 m away.

From onset to +3 seconds, Brisbane's weighted defensive control increases by 7.59 percentage points, but local fragility increases by 12.19 points. Local worst-case control consequently falls by 4.61 points.

Struick's individual control rises from 5.84% to 11.11%, but his criticality increases even more, from 3.34 to 10.22 percentage points. His replacement capacity falls from 42.8% to 8.0%. Rising criticality for Van der Saag, Jelacic and Berenguer also suggests reduced redundancy elsewhere.

The sequence illustrates growing dependence on the active presser alongside vulnerabilities emerging away from the ball as teammates converge toward it.

![Evolution of local defensive fragility around pressing onset](figures/defensive_fragility.gif)

*Figure 2. Evolution of Brisbane's local defensive fragility from −2 to +3 seconds (10 Hz tracking, half-speed playback).*

## Limitations and implications

The results are descriptive, not causal. Logical onset may differ from physical effort; windows may end before chains conclude, and extrapolated tracking introduces uncertainty. Counterfactual removals hold other players' behavior fixed. Numerical validation does not establish empirical calibration.

Beyond pressing, the framework can investigate spacing, individual support and tactical responsibility. Its provider-independent numerical engine could integrate with open-source football analytics tools.

## Using the repository

From the repository root:

```bash
python -m pip install -r requirements.txt
```

- **Explore the analysis:** [pressing-analysis notebook](notebooks/pressing_analysis.ipynb). Run with `python -m jupyter notebook notebooks/pressing_analysis.ipynb`. Derived results require no raw data or recomputation.
- **Use the framework:** run `python examples/synthetic_demo.py` for a synthetic example.
- **Reproduce the study:** see [usage](docs/usage.md), [methodology](docs/methodology.md) and the [data and reproducibility guide](docs/data_reproducibility.md) for reproduction commands. Official data is not distributed here.

This project is licensed under the MIT License — see [LICENSE.md](LICENSE.md) for details.

## References

1. Spearman, W., Basye, A., Dick, G., Hotovy, R., & Pop, P. (2017). [Physics-Based Modeling of Pass Probabilities in Soccer](https://static.hudl.com/craft/downloads/SSAC17-Physics-Based-Modeling-of-Pass-Probabilities-in-Soccer.pdf). MIT Sloan Sports Analytics Conference.
2. Spearman, W. (2018). [Beyond Expected Goals](https://static.hudl.com/craft/downloads/SSAC2018_Beyond_Expected_Goals.pdf). MIT Sloan Sports Analytics Conference.
3. Shaw, L. (2020). [Advanced football analytics: building and applying a pitch control model in Python](https://www.youtube.com/watch?v=5X1cSehLg6s). Friends of Tracking. [LaurieOnTracking source code](https://github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking).
4. SkillCorner and PySport. [Analytics Cup II](https://pysport.org/analytics-cup/editions/analytics-cup2), competition-provided A-League tracking, dynamic events and phases of play.
