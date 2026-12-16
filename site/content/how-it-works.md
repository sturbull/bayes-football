## What the forecast is

Each of the 24 Championship clubs plays 46 league matches. Partway through the season nobody knows the final table, but some finishes are far more likely than others. The forecast gives every club a chance of finishing in each of the 24 positions.

It gets those chances by playing out the rest of the season 10,000 times. Each simulated season starts from the real table, plays every remaining fixture, and sorts the clubs using the EFL's tiebreak rules. If a club finishes top in 2,500 of the 10,000 final tables, the forecast gives it a 25% chance of winning the league. The heatmap on the [forecast page](../index.html) shows all 576 of these chances at once, one row per club.

How a simulated match goes depends on how good the two clubs are, and that's the uncertain part. After 20 games, a club that has scored 30 goals might be a strong attacking side, or an average one on a lucky run. The model doesn't settle on one answer. It keeps a range of plausible ratings for every club, and each simulated season uses one set of ratings drawn from that range. Uncertainty about the clubs becomes spread in the final table.

::: maths
Write $S = 10{,}000$ for the number of simulated seasons, and $r_{cs}$ for club $c$'s final position in simulated season $s$. The forecast chance that club $c$ finishes in position $k$ is the share of seasons in which it does:

$$
P(r_c = k) \approx \frac{1}{S} \sum_{s=1}^{S} \mathbf{1}[r_{cs} = k]
$$

$\mathbf{1}[\cdot]$ counts 1 when the condition holds and 0 when it doesn't. With 10,000 seasons, a chance near 50% is accurate to within about one percentage point either way.
:::

Three models feed the site:

- **M1** rates every club's attack and defence from this season's results. Most of this page is about how it does that.
- **M2** rates clubs the same way, but learns from the results how far apart the clubs are. The [last section](#partial-pooling) covers it.
- **M0** treats every club as equal, playing each match at the league's average home and away scoring rates. It's the baseline: whatever M1 gets right that M0 doesn't comes from the ratings.

The switch above the heatmap moves between them.

## Learning one number

Start with a smaller question than the whole table: how many goals a game does one club score? Call that its scoring rate. Nobody observes it directly. A club scores three one week and none the next, and the rate is the average it would settle at over many games.

Bayesian inference learns a number like this from three ingredients:

- The **prior** says what's plausible before seeing the club's results. A Championship club probably scores somewhere near the league average of 1.3 goals a game, and a rate of 3 would be extraordinary.
- The **data** are the goals the club actually scores.
- The **posterior** combines the two. It's still a range of plausible rates rather than one number, and it narrows as games pile up.

Sheffield United's 2025-26 season shows why the prior matters. They scored 4 goals in their first 10 league games, 0.4 a game. Taken at face value, that's a side that will struggle to score all season. Over all 46 games they scored 66, or 1.43 a game, a little above the league average.

After those first 10 games, the posterior puts their rate at about 0.89 goals a game. That's well below average, because 10 games of evidence count for something, but a long way above 0.4, because the prior says rates that low are rare. It was much closer to where their season ended up than the raw rate was.

<figure class="interactive" id="bayes-update">
<noscript><p>This example needs JavaScript.</p></noscript>
</figure>

Drag **Games seen** to follow the season. Early on, the posterior stays near the prior. As games pile up, the data take over: after all 46, the estimate is 1.41 goals a game, close to their actual rate. The other two sliders change the prior. More weight means the early estimates move less; less weight means the posterior chases every good or bad run.

The default prior is the one M1 uses, translated into this one-club setting. Its best guess is the 2025-26 league average, 1.30 goals a game, and it carries the weight of about 12 games of evidence. The next section explains where that comes from.

The example is simpler than M1 in one way: it ignores who the club played and where, which M1 accounts for. It shares one of M1's simplifications, though. Both assume a club's scoring rate stays the same all season. Sheffield United scored 62 goals in their last 36 games, 1.72 a game, so a single rate fits their season only loosely.

::: maths
Write $\lambda$ for the scoring rate. The prior is a gamma distribution with shape $\alpha$ and rate $\beta$, whose mean is $\alpha / \beta$:

$$
\lambda \sim \operatorname{Gamma}(\alpha, \beta)
$$

The goals in game $i$ are Poisson with rate $\lambda$, written $y_i \sim \operatorname{Poisson}(\lambda)$. Bayes' rule says the posterior is proportional to the prior times the likelihood. For $n$ games with $G = \sum_i y_i$ goals:

$$
\begin{aligned}
p(\lambda \mid y) &\propto p(\lambda) \prod_{i=1}^{n} p(y_i \mid \lambda) \\
&\propto \lambda^{\alpha - 1} e^{-\beta \lambda} \prod_{i=1}^{n} \lambda^{y_i} e^{-\lambda} \\
&= \lambda^{\alpha + G - 1} e^{-(\beta + n) \lambda}
\end{aligned}
$$

That's another gamma, $\operatorname{Gamma}(\alpha + G, \beta + n)$. When the posterior is in the same family as the prior, the prior is called *conjugate*, and no sampling is needed.

The posterior mean is a weighted average of the prior's guess and the observed rate:

$$
\frac{\alpha + G}{\beta + n} = \frac{\beta}{\beta + n} \cdot \frac{\alpha}{\beta} + \frac{n}{\beta + n} \cdot \frac{G}{n}
$$

The prior's weight is $\beta$ against the data's $n$, which is why $\beta$ reads as the number of games the prior is worth. For Sheffield United after 10 games, $\alpha = 15.5$ and $\beta = 11.9$ give $(15.5 + 4)/(11.9 + 10) = 0.89$.

The "data alone" curve is the posterior from a flat prior, which is the likelihood scaled to have area 1: $\operatorname{Gamma}(G + 1, n)$.
:::

## Priors

M1 describes every match with a handful of numbers, called parameters:

- a **league scoring level**: how many goals an average club scores away from home;
- a **home advantage**: how much more a side scores at home;
- an **attack rating** and a **defence rating** for each of the 24 clubs, measured against the league average, so an average club rates zero on both.

The ratings work by multiplying. A club with an attack rating of +0.2 scores about 22% more than an average club would against the same opponent, and −0.2 means about 18% fewer. Each parameter gets a prior, and between them the priors say that before a ball is kicked, M1 expects:

- the league scoring level to be somewhere between about 0.45 and 2.3 goals a game, with 1 as the best guess;
- home sides to score about 22% more than away sides, though anything from 12% fewer to 70% more is plausible;
- each club's attack, and separately its defence, to be within a factor of 1.5 of average, so that a club scores between about two-thirds and one and a half times what an average club would.

Each range covers the middle 90% of the prior. The first is deliberately loose: all 552 matches in a season carry evidence about the league's scoring level, so the data pins it down within a few rounds. That leaves the attack and defence priors to hold back any single club's ratings early in the season. Written as a prior on one club's scoring rate, the attack prior is the one in the Sheffield United example, worth about 12 games of evidence.

### Checking the priors before the data

Priors are hard to judge one at a time, because what matters is the football they describe together. A prior predictive check tests that. It draws a full set of parameters from the priors, plays out a whole 46-game season with them, and repeats this 4,000 times. If those seasons look nothing like real Championship seasons, the priors are wrong before any data arrive.

| | Real seasons | Very vague priors | M1's priors | M1, wider ratings |
|---|---|---|---|---|
| Matches where a side scores 5+ | 1.3%–2.9% | 68% (15%–99%) | 2.9% (0%–33%) | 10% (0.9%–46%) |
| Matches with 10+ goals | 0% | 64% (12%–99%) | 0% (0%–8.7%) | 1.5% (0%–22%) |
| Home goals per away goal | 1.16–1.41 | 1.01 (0.00–14.5) | 1.22 (0.86–1.73) | 1.22 (0.87–1.72) |
| Champions' points | 90–101 | 128 (90–138) | 94 (78–112) | 112 (91–130) |
| Bottom club's points | 18–44 | 8 (0–29) | 33 (19–43) | 19 (6–32) |

<p class="table-note">Real seasons: the lowest and highest of 2021-22 to 2025-26. Priors: the median of 4,000 simulated seasons, with the middle 90% in brackets.</p>

Very vague priors, often described as letting the data speak for themselves, describe a game nobody would recognise. In a typical season simulated from them, almost two-thirds of matches have ten or more goals, a score no Championship match reached in the five real seasons. A prior that puts most of its weight on impossible football is wrong before any data arrive. M1's priors produce seasons that look like Championship football, with about 2.4 goals a match and a champion on about 94 points. Their ranges are wider than the real seasons', which is intended. A prior should rule out the absurd and leave the rest to the data.

The last column shows the one choice the check couldn't settle: how far from average a club's ratings can plausibly be. Doubling the spread from 0.25 to 0.5 gives more lopsided leagues, with champions on 112 points, but neither setting was ruled out. The backtest decided instead (more on it in the last section). It refitted M1 at several points in each of the 2021-22 to 2024-25 seasons and scored its forecasts of the matches that followed. The narrower spread forecast better, mostly before matchday 20, when the prior matters most.

::: maths
M1's priors are all normal distributions on the log scale, where a rating adds to the log of the scoring rate and so multiplies the rate itself:

$$
\begin{aligned}
\text{intercept} &\sim \mathcal{N}(0,\ 0.5^2) \\
\text{home} &\sim \mathcal{N}(0.2,\ 0.2^2) \\
\text{attack}_c,\ \text{defence}_c &\sim \mathcal{N}(0,\ 0.25^2)
\end{aligned}
$$

with the ratings constrained to sum to zero across the 24 clubs. A normal prior with mean $\mu$ and standard deviation $\sigma$ on a log rate puts 90% of its weight between $e^{\mu - 1.645\sigma}$ and $e^{\mu + 1.645\sigma}$ on the rate. For a rating that's $e^{\pm 0.41}$, a factor of 1.51 either way.

With the league's rate $\bar\lambda$ known, one club's scoring rate is $\lambda = \bar\lambda e^{a}$ with $a \sim \mathcal{N}(0, 0.25^2)$. That's a lognormal distribution with coefficient of variation $\sqrt{e^{0.25^2} - 1} = 0.254$. The gamma with the same mean and coefficient of variation has

$$
\alpha = \frac{1}{e^{0.25^2} - 1} = 15.5, \qquad \beta = \frac{\alpha}{\bar\lambda} = 11.9
$$

for 2025-26's $\bar\lambda = 1.30$. That's the prior in the Sheffield United example.

The very vague priors in the table give every parameter a standard deviation of 5. One rating in ten drawn from $\mathcal{N}(0, 5^2)$ is beyond $\pm 8$, a factor of $e^{8} \approx 3{,}000$ on the scoring rate. A match between a club with attack $+8$ and one with defence $-8$ has a log rate around 16, or about nine million goals. (The check caps a side's rate at a million goals a match to keep the simulation finite.)
:::

## The likelihood

The priors say what's plausible before the season. The likelihood connects the ratings to the results: for any set of ratings, it gives the chance of every possible score in every match.

M1 models a match in two steps. First, each side gets a scoring rate for the match, the number of goals it would average if the match were played many times. Each rate starts from the league scoring level, then:

- the home side's rate is multiplied up by the home advantage;
- each side's rate goes up with its own attack rating;
- and down with the opponent's defence rating.

Suppose the league scoring level is 1.1 goals a game and home advantage is +0.2, and a strong home side (attack +0.3, defence +0.2) hosts a weak one (attack −0.2, defence −0.1). The home side's rate comes out at 2.0 goals and the away side's at 0.74.

Second, the actual goals are drawn from a Poisson distribution with that rate. The Poisson distribution describes counts of events that happen independently at a steady average rate, like goals scattered through 90 minutes. At a rate of 2.0, the home side scores no goals 14% of the time, one or two goals 27% of the time each, three 18% and four or more 14%.

M1 treats the two sides' goals as independent once their rates are set, so the chance of a scoreline is the product of the two sides' chances. In the example the most likely results are 1-0 and 2-0, at 13% each, then 2-1 and 1-1 at about 10% each. Adding up every scoreline gives the home side a 67% chance of winning, 20% of a draw and 13% of losing.

The same calculation also works backwards, scoring a set of ratings against a result that has already happened. If the home side won 2-1, these ratings gave that score a 9.5% chance, and ratings that made it more likely fit the result better. That's the likelihood: the chance of the observed results under a given set of ratings, used as a measure of fit. For the season so far it's the product of the chances of every played match's score.

From there, Bayes' rule works as it did for Sheffield United: the posterior is the prior times the likelihood. The difference is scale. Instead of one scoring rate there are 50 numbers: the league scoring level, home advantage, and an attack and a defence rating for each of the 24 clubs. Every result informs both clubs' ratings at once, and the opponent matters. Scoring twice against a strong defence says more about an attack than scoring twice against a leaky one.

M0 uses the same Poisson step without any ratings. Every home side scores at the league's average home rate so far this season, and every away side at the average away rate. Every match gets the same probabilities, so in M0's simulated seasons only the points already won separate the clubs. M0 also uses a single best estimate of each rate rather than a range.

Whether real goals behave the way the Poisson step assumes is one of the checks in the last section.

::: maths
Write $\mu$ for the league scoring level (the intercept), $\eta$ for home advantage, and $a_c$ and $d_c$ for club $c$'s attack and defence. For a match with home club $i$ and away club $j$, the scoring rates $\lambda^H$ and $\lambda^A$ are

$$
\begin{aligned}
\log \lambda^H &= \mu + \eta + a_i - d_j \\
\log \lambda^A &= \mu + a_j - d_i
\end{aligned}
$$

and the goals are $y^H \sim \operatorname{Poisson}(\lambda^H)$ and $y^A \sim \operatorname{Poisson}(\lambda^A)$, independent given the rates. The Poisson chance of $k$ goals at rate $\lambda$ is $\lambda^k e^{-\lambda} / k!$. In the example, $\log \lambda^H = \log 1.1 + 0.2 + 0.3 + 0.1 = 0.695$, so $\lambda^H = 2.0$.

Collecting all the parameters in $\theta$, the likelihood of the played matches $m$ is

$$
p(y \mid \theta) = \prod_{m} \operatorname{Pois}(y_m^H \mid \lambda_m^H) \operatorname{Pois}(y_m^A \mid \lambda_m^A)
$$

and the posterior is $p(\theta \mid y) \propto p(\theta) \, p(y \mid \theta)$, as in the one-number example. The ratings sum to zero across the clubs, so 48 of the 50 numbers are free.

M0 sets $\lambda^H$ and $\lambda^A$ to the average home and away goals per match so far, the same for every fixture.
:::

## When there's no formula

For one club's scoring rate, the posterior came out as a formula: another gamma distribution, with its average and range read straight off it. M1's posterior has no such shortcut. For any one set of its 50 numbers, prior times likelihood is quick to work out, and it says how plausible that set is compared with any other. What it doesn't give is the overall picture: which ratings are plausible for each club, how wide those ranges are, and how the numbers move together.

Checking every combination is out of the question. Trying just ten values for each of the 48 free numbers would mean 10<sup>48</sup> combinations, far beyond what any computer could get through.

Markov chain Monte Carlo (MCMC) gets around this by sampling. It moves through the possible values one step at a time, in a way that visits each region in proportion to its posterior probability. The values it visits are called draws. After enough steps, plausible ratings turn up often among the draws and implausible ones rarely, so any summary of the posterior can be read off the draws: a club's average attack rating, its 90% range, or the chance that its attack is better than average.

The simplest version is the Metropolis algorithm. From the current value, it proposes a random nearby value. If the proposal is more plausible, the chain moves there. If it's less plausible, the chain moves there only some of the time, with a chance equal to how plausible it is relative to the current value: a proposal half as plausible is taken half the time. Otherwise the chain stays put, and the current value counts again as the next draw. The occasional move to a less plausible value lets the chain explore the whole posterior instead of climbing to the peak and staying there.

The demo runs the Metropolis algorithm on the Sheffield United example after 10 games, where the exact posterior is known.

<figure class="interactive" id="sampler">
<noscript><p>This example needs JavaScript.</p></noscript>
</figure>

**One step** shows a single proposal and whether the chain took it. **Play** runs the chain. It starts at 2.4 goals a game, deliberately far from the plausible range, and the first 200 iterations are warm-up: time for the chain to find its way there, after which those draws are thrown away. From then on the histogram of kept draws settles onto the exact posterior.

The step size matters. With small steps nearly every proposal is accepted, but the chain crawls, and 200 iterations aren't enough to finish the descent. With large steps most proposals land somewhere implausible and are rejected, so the chain sits still for long stretches. Either way, each draw is close to the one before it, and 5,000 correlated draws carry less information than 5,000 independent ones. The *effective sample size* (ESS) in the readout is how many independent draws they're worth.

M1 is fitted by [Stan](https://mc-stan.org), which uses a better sampler called Hamiltonian Monte Carlo. Instead of proposing blindly, it uses the slope of the posterior to plan long moves that stay in plausible territory, rather like a ball rolling across a landscape whose valleys are the plausible values. That makes 48 numbers manageable where the Metropolis algorithm would crawl. Stan also uses warm-up to tune its step size. Each M1 fit runs four chains, each with 1,000 warm-up iterations and 2,500 kept draws, for 10,000 draws in all: one for each simulated season.

### Checking the sampler worked

A sampler can fail without any error message. A chain can get stuck in one region, or move too slowly to cover the whole posterior in the time it's given, as the small steps in the demo do. Every M1 fit has to pass three checks before its draws are used:

- **R-hat below 1.01** for every parameter. The four chains start from different random values. If they have all explored the same posterior, the spread of draws within each chain matches the spread across all four, and R-hat is close to 1. A chain stuck somewhere else, or still on its way, pushes it up.
- **Effective sample size above 400** for every parameter, separately for the middle of its range and for its extremes. That's enough for an average or a 90% range read off the draws to be accurate.
- **No divergences.** A divergence is Hamiltonian Monte Carlo's warning that it hit a region too sharply curved to follow accurately, which can mean parts of the posterior went unexplored.

If a fit fails any check, it writes nothing, and the site keeps the previous forecast until a fit passes. As a separate check on Stan, M1 was also fitted with a second sampler, PyMC, written independently, and the two agreed on every parameter's average and spread.

::: maths
The Metropolis algorithm samples from a posterior $p(\theta \mid y)$ that is known only up to a constant. From the current value $\theta$ it proposes $\theta^* = \theta + \epsilon$, with $\epsilon \sim \mathcal{N}(0, s^2)$ for a step size $s$, and moves there with probability

$$
\min\left(1,\ \frac{p(\theta^*)\, p(y \mid \theta^*)}{p(\theta)\, p(y \mid \theta)}\right)
$$

The posterior's normalising constant appears above and below the line and cancels, which is why prior times likelihood is all the algorithm needs. In the demo the target is the gamma posterior after 10 games, $\operatorname{Gamma}(15.5 + 4,\ 11.9 + 10)$, with mean 0.89.

For $M$ chains of $N$ draws, write $W$ for the average variance within a chain and $B/N$ for the variance of the chains' means. R-hat compares the two:

$$
\hat{R} = \sqrt{\frac{\frac{N-1}{N} W + \frac{B}{N}}{W}}
$$

Stan's version splits each chain in half and works with ranks rather than raw values, which catches chains that drift or have heavy tails.

If successive draws have autocorrelation $\rho_t$ at lag $t$, $N$ draws are worth

$$
\text{ESS} = \frac{N}{1 + 2 \sum_{t=1}^{\infty} \rho_t}
$$

independent draws. The sum is cut off once the autocorrelations become noise.
:::

## From draws to a final table

Each draw from M1's posterior is one complete, plausible set of the 50 numbers: a league scoring level, a home advantage, and an attack and a defence rating for every club. The 10,000 draws become the 10,000 simulated seasons, one draw each.

A simulated season goes like this:

1. Take the next draw.
2. For every fixture still to play, work out the two sides' scoring rates from that draw, as in the likelihood section, and draw a score for each side from its Poisson distribution.
3. Add the simulated results to the real ones, so every point already won still counts.
4. Rank the clubs by points, after any deductions the EFL has imposed, then goal difference, then goals scored. Clubs still level are separated by the EFL's next rules: results in the matches between them, then wins, then away goals. The rules after that, disciplinary records and a play-off match, can't be forecast, so a random draw stands in for them.
5. Record where every club finished.

The heatmap's chances are the shares of seasons in which each club finished in each position. A zone's chance adds up its positions: the top two are promoted automatically, 3rd to 8th go into the play-offs, and 22nd to 24th are relegated. From 2026-27 the Championship play-offs take six clubs instead of four, with 3rd and 4th going straight to the semi-finals and 5th to 8th playing eliminators first. The forecast doesn't play out the play-off matches themselves, so it gives each club's chance of reaching them, not of going up through them.

### Why one draw per season

A simulated season could instead use one best estimate of the ratings for every match, such as the average of the draws. That would capture the luck in each match but leave out the other uncertainty, about how good the clubs are. Taking one draw for a whole season keeps a club's rating the same across all its remaining fixtures. If a draw rates Sheffield United better than they've looked so far, they're better in every remaining match of that simulated season, and their points pile up accordingly. Across 10,000 draws, those consistent good and bad versions of each club spread the final table wider than match luck alone would.

At the end of December 2025, roughly halfway through the season, Sheffield United had 29 points, in 17th place. M1's forecast at that point put their final total between 47 and 70 points (the middle 90% of simulated seasons) and gave them an 8% chance of relegation. Running the same simulation with the average ratings in every season narrows that to 49 to 68 points and a 6% chance. The ranges for the other clubs narrowed by about as much: on average, from 23 points wide to 20. Sheffield United finished on 60.

The spread from rating uncertainty shrinks as the season goes on. Each result narrows the posterior, and fewer fixtures remain for it to affect. By the last few weeks, almost all the uncertainty left is the luck in the remaining matches.

M0 is the single-estimate approach at its simplest. It uses the same two league-average scoring rates in every simulated season, with no ratings and no spread.

::: maths
Write $\theta^{(s)}$ for posterior draw $s$ and $\tilde{y}$ for the scores of the remaining fixtures. Simulated season $s$ draws

$$
\tilde{y}^{(s)} \sim p(\tilde{y} \mid \theta^{(s)})
$$

so across all $S$ seasons the scores come from the *posterior predictive distribution*

$$
p(\tilde{y} \mid y) = \int p(\tilde{y} \mid \theta)\, p(\theta \mid y)\, d\theta
$$

which averages the match model over the posterior instead of fixing $\theta$. Each final table is a function of $y$ and $\tilde{y}^{(s)}$, so the position chances inherit both kinds of uncertainty.

The single-estimate forecast uses $p(\tilde{y} \mid \hat{\theta})$ with $\hat{\theta}$ the posterior mean. For a club's final points $T$, the law of total variance splits the spread into two parts:

$$
\operatorname{Var}(T) = \underbrace{\operatorname{E}\left[\operatorname{Var}(T \mid \theta)\right]}_{\text{match luck}} + \underbrace{\operatorname{Var}\left(\operatorname{E}[T \mid \theta]\right)}_{\text{rating uncertainty}}
$$

Fixing $\theta = \hat{\theta}$ removes the second part.
:::

## Checking the model

A sampler that passes its checks has found M1's posterior. That says nothing about whether M1 describes football well. Two further checks test that: whether M1 can reproduce the seasons it was fitted to, and whether it forecasts results it hasn't seen.

### Replaying past seasons

A posterior predictive check fits M1 to a whole completed season, then replays that season's 552 fixtures 2,000 times, each time with a different posterior draw. If M1 describes the season well, the real results should look like a typical replay. Pooled over the five seasons from 2021-22 to 2025-26, that's 2,760 real matches against 2,000 replays of them:

| | Real | M1's replays |
|---|---|---|
| Home wins | 1,202 | 1,198 (1,150–1,250) |
| Draws | 719 | 708 (668–746) |
| Goalless draws | 205 | 240 (214–267) |
| 1-1 | 356 | 323 (294–351) |
| 2-1 | 276 | 219 (196–243) |
| 1-2 | 214 | 180 (160–202) |
| Matches where a side scores 4+ | 228 | 270 (241–300) |

<p class="table-note">Replays: the median of 2,000, with the middle 90% in brackets.</p>

M1 gets the balance of home wins, draws and away wins right. The scorelines show what it misses. Real Championship matches have fewer goalless draws and fewer heavy scores than M1's replays, and more 1-1s, 2-1s and 1-2s. Goals vary a little less from match to match than the Poisson distribution allows, so real scores bunch around one or two goals a side. This doesn't move the forecast much, because a 2-1 and a 3-1 are worth the same points, but these are the patterns a later version of the model would try to capture.

Each club's points and goals for and against were also close to its replays: only 2 of the 360 club totals across the five seasons fell outside their middle 90%, fewer than chance alone would give. That's partly because the check is lenient. M1 was fitted to the same results it's replaying, so it catches a model of the wrong shape, not one that forecasts badly.

### Forecasting what hasn't happened yet

The backtest is the stricter check. At matchdays 5, 10, 15 and so on up to 45 of each season from 2021-22 to 2025-26, it refits M1 to the results up to that point only, then forecasts the matches of the next five matchdays and the final table. Each forecast is scored against what actually happened.

The score is the *ranked probability score* (RPS). It runs from 0, for all the probability on what happened, upwards, and it counts probability placed near the real outcome as less wrong than probability placed far from it: forecasting a draw when the home side won is better than forecasting an away win. Lower is better.

Matches have a demanding benchmark: closing odds, the bookmakers' final prices before kick-off, averaged across bookmakers with their margin removed. They reflect everything the betting market knows, including injuries, team news and transfers, none of which M1 sees. No such prices exist in the data for the final table, so table forecasts are compared with M0 only.

| | M0 | M1 | Closing odds |
|---|---|---|---|
| Matches, <span class="nowrap">2021-22</span> to <span class="nowrap">2024-25</span> | 0.229 | 0.221 | 0.214 |
| Matches, <span class="nowrap">2025-26</span> | 0.232 | 0.223 | 0.215 |
| Final table, <span class="nowrap">2021-22</span> to <span class="nowrap">2024-25</span> | 0.088 | 0.085 | |
| Final table, <span class="nowrap">2025-26</span> | 0.106 | 0.110 | |

<p class="table-note">Average RPS over every forecast in the backtest. Lower is better. Match and table scores are on different scales, so compare within a row.</p>

The 2025-26 season was held out: M1's prior spread was chosen on the first four seasons' match forecasts, so 2025-26 tests M1 on results that played no part in building it.

On matches, M1 closes about half the gap between M0 and the bookmakers, and it does so in the held-out season as well. On the final table the picture is less clear. Over the first four seasons combined M1 beat M0 by about 3%, but it was slightly worse in 2023-24 and worse again in 2025-26. Almost all of the 2025-26 loss came from forecasts made in the first half of the season. M1 rated Coventry and Ipswich, the eventual top two, more highly than M0 did, but lost more on clubs whose seasons changed course: Millwall, fifth at the turn of the year, finished third on 83 points; Stoke had 34 points at the turn of the year and took only 21 more; and Sheffield United climbed from 17th to 13th. M1 assumes a club's strength stays the same all season. When early results are a poor guide to the rest of the season, a model that trusts them does worse than one that treats every club as equal.

That's why M0 stays on the site. M1's table forecasts have beaten it in three of the five backtest seasons, by small margins, and the switch on the forecast page shows both as 2026-27 unfolds.

::: maths
For a forecast over $K$ ordered outcomes, with cumulative forecast probabilities $F_k$ and cumulative outcome indicators $O_k$ (0 below the real outcome, 1 from it onwards), the ranked probability score is

$$
\text{RPS} = \frac{1}{K - 1} \sum_{k=1}^{K-1} (F_k - O_k)^2
$$

with $K = 3$ for a match (home win, draw, away win) and $K = 24$ for a club's final position. Each club's table score is computed separately and averaged.

The spread of goals around M1's expected goals is measured by

$$
D = \frac{1}{M} \sum_{m=1}^{M} \frac{(y_m - \lambda_m)^2}{\lambda_m}
$$

over the $M$ matches, which is about 1 when goals are Poisson. For home goals pooled over the five seasons, the real value was 0.93, lower than in 97% of the replays.

A posterior predictive check compares a statistic of the real data with the same statistic of replicated data $y^{\text{rep}} \sim p(y^{\text{rep}} \mid \theta^{(s)})$, one replicate per draw. It reports where the real value falls among the replicates; a value in the outer 5% at either end is flagged. With dozens of statistics, about one in ten lands there by chance even for a perfect model, so a pattern of flags matters more than any one.
:::

## Partial pooling

M1's prior holds every club's ratings near average until results build up, and the spread of 0.25 sets how hard it holds. That number was chosen before the season by the backtest, and it's the same every season. But some seasons have a runaway leader and a stranded bottom club, and others are bunched together. A fixed spread holds a club back too much in the first kind of season and too little in the second.

M2 learns the spread from the season itself, once for attack and once for defence. The spread becomes a parameter like the ratings, with its own prior and its own posterior. All 24 clubs' results inform it together, so even early in a season there's evidence about how far apart the clubs are. If the results show clubs far apart, the spread grows and each club's ratings follow its own results more closely. If clubs look alike, the spread shrinks and the ratings are pulled harder towards average.

That middle ground has a name. Treating every club as the same, as M0 does, is *complete pooling*: one rate for everyone. Rating each club from its own results alone is *no pooling*. Learning how much the clubs differ and pulling each towards the average by that much is *partial pooling*, and a model built this way is called *hierarchical*: the club ratings sit under a spread that's estimated too.

Fitted to each completed season, M2 finds spreads that vary from season to season and between attack and defence:

| | Attack spread | Defence spread |
|---|---|---|
| <span class="nowrap">2021-22</span> | 0.19 | 0.20 |
| <span class="nowrap">2022-23</span> | 0.17 | 0.10 |
| <span class="nowrap">2023-24</span> | 0.21 | 0.11 |
| <span class="nowrap">2024-25</span> | 0.13 | 0.27 |
| <span class="nowrap">2025-26</span> | 0.21 | 0.07 |

<p class="table-note">The median of M2's posterior for each spread, fitted to the whole season.</p>

Most are below M1's fixed 0.25, and in 2024-25 the clubs differed more in defence than in attack. M1 can't see either.

In the backtest, the two models forecast matches almost equally well. M1 was slightly better over the five seasons, M2 better in two of them, and the gap is a few hundredths of a percentage point in the chance each gave to what happened. On the final table, M2 beat M1 in four of the five seasons, including the held-out 2025-26. M1 stays the main forecast because the backtest's deciding score is match forecasts, set before M2 was built, and M2 runs alongside it on the forecast page and in the model log.

::: maths
M2 keeps M1's likelihood, intercept and home advantage, and replaces the fixed rating scale with two parameters:

$$
\begin{aligned}
\sigma_a,\ \sigma_d &\sim \text{Half-Normal}(0,\ 0.5^2) \\
\text{attack}_c &\sim \mathcal{N}(0,\ \sigma_a^2) \\
\text{defence}_c &\sim \mathcal{N}(0,\ \sigma_d^2)
\end{aligned}
$$

with the ratings again summing to zero. The half-normal is a normal distribution centred on zero with the negative half removed, since a spread can't be negative. With scale 0.5, half its weight is below 0.34. The prior predictive check ruled out a scale of 1, which expected 4.6 goals a match and champions on 119 points, and the backtest chose 0.5 over 0.25 by a narrow margin.

When $\sigma_a$ is small, every attack rating is squeezed close to zero, and when it's large they can spread out. The posterior has the shape of a funnel, narrow at the bottom, which the sampler struggles to explore. M2 samples standardised ratings $z_c \sim \mathcal{N}(0, 1)$ instead and sets $\text{attack}_c = \sigma_a z_c$. The model is unchanged, but the sampler no longer has to walk into the funnel. M2's sampler also takes smaller steps than M1's (a target acceptance rate of 0.95 rather than 0.8): at the usual step size, 2 of its 90 backtest fits had a divergence.
:::
