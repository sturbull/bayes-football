{% set matches = backtest.tables[0].rows[-1]["values"] %}
### M2: Partial pooling

<p class="entry-date">Forecasting since 16 December 2026</p>

M2 is M1 with one change. M1 fixes how far apart the clubs' ratings can plausibly be, a spread chosen before launch. M2 learns the spread from this season's results, once for attack and once for defence. When the results show clubs far apart, each club's ratings follow its own results more closely; when clubs look alike, the ratings are pulled harder towards average. This is called partial pooling, and [How it works](../how-it-works/index.html#partial-pooling) explains it.

In the backtest the two models are close. On the matches of all five seasons, M1 gave the result that happened a {{ chance(matches["m1"]) }} chance on average and M2 {{ chance(matches["m2"]) }}. M1 was ahead by less than a tenth of a percentage point, but match forecasts decide, so M1 stays the main forecast. M2's final-table forecasts beat M1's in four of the five seasons, including the held-out 2025-26. M2 runs alongside M1 on the forecast page and in the live scores above.

**Before launch: the prior on the spread.** M2 still needs a prior on how big the spread might be. The prior predictive check ruled out the widest of three candidates, which expected 4.6 goals a match and 119-point champions. The backtest chose between the other two. On the matches of {{ prior_seasons }}, the narrower prior gave the result that happened a {{ chance(prior_choice["m2"]["0.25"]) }} chance on average and the wider one {{ chance(prior_choice["m2"]["0.5"]) }}. The wider one was ahead by about a hundredth of a percentage point, so M2 uses it, though either would forecast almost the same.

**Before launch: smaller sampler steps.** M2's sampler takes smaller steps than M1's. At the usual step size, 2 of the backtest's 90 M2 fits had a divergence, a sign the sampler may have missed part of the posterior, and the diagnostics gate rejects any fit with one. Both came where a spread was small and many matches had been played. With smaller steps, none of the 90 fits had a divergence.

### M1: Poisson ratings

<p class="entry-date">Forecasting since 15 December 2026</p>

M1 gives every club two ratings, attack and defence, learnt from this season's results. A club's expected goals in a match come from its attack, its opponent's defence and home advantage, and the goals scored vary around that expectation as a Poisson distribution. M1 keeps its uncertainty about the ratings: it holds 10,000 plausible sets of them, and each simulated season uses one. [How it works](../how-it-works/index.html) explains the model in full.

M0 knows only the points already won. M1 also knows who has been scoring and conceding, and how strong the opponents were. In the backtest, its match forecasts beat M0's in every season and closed about half the gap to the closing odds. Its final-table forecasts beat M0's in three of the five seasons.

**Before launch: how far apart clubs can be.** M1's prior sets how far a club's ratings can plausibly sit from average. The prior predictive check ruled out neither of two spreads, 0.25 and 0.5, so the backtest chose between them. On the matches of {{ prior_seasons }}, the narrower spread gave the result that happened a {{ chance(prior_choice["m1"]["0.25"]) }} chance on average and the wider one {{ chance(prior_choice["m1"]["0.5"]) }}. M1 uses 0.25.

### M0: Every club equal

<p class="entry-date">Forecasting since 15 December 2026</p>

M0 treats every club as equally strong. Every remaining match is played out with the same home and away scoring rates, the league's averages so far this season, so only the points already won separate the clubs. M0 is the baseline: a model that can't beat it has learnt nothing useful from the results. It stays on the forecast page alongside M1.
