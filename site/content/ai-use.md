## Why I use AI here

This project is for learning as much as for forecasting. I'm using it to:

- try the latest AI tools, skills and models on a real project, with real data and a deadline every matchday;
- develop workflows for building quickly without skipping testing and review;
- learn languages and approaches I'm less familiar with, such as Stan, dbt and JavaScript, by working through them with an assistant that explains each choice.

## How it's used

I work with Claude Code, Anthropic's coding agent. It wrote most of the code, tests and documentation, and drafted the text on this site, working to my direction.

The project was built in phases. Each phase started with a check-in: the AI explained the concepts involved and set out the open questions with options, and I made the decisions. These included the data sources, the models and their priors, how forecasts are scored, the look of the site and what it says. Each phase ended with a walkthrough of what had been built, and nothing was merged until I'd reviewed it. Longer pages, such as How it works, were drafted one section at a time, and I reviewed each section before the next was written.

I'm responsible for everything published here, including any mistake the AI made that I didn't catch.

## What it doesn't do

The forecasts don't come from AI. They come from statistical models fitted to this season's results with Stan, and every number on the site can be traced to the code and data in the [repository](https://github.com/sturbull/bayes-football). The site doesn't call any AI service.

## How the work is checked

AI makes mistakes, so the project checks its work in ways that don't depend on it:

- automated tests on synthetic data, and type checks and linting on every change;
- tests on the data pipeline every time it runs;
- a diagnostics gate that stops a model fit from being published if the sampler hasn't done its job;
- a backtest that scores every model against five past seasons;
- tests that check the scenario tool's JavaScript against the Python simulator it was ported from.

## Data

The only data in the project is public football data. The one API key is stored as a GitHub secret, which can't be read back once saved, and in a local file the AI is told not to read.
