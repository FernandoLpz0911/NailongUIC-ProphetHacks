# Prophet Hacks 2026 trading agent

A trading agent for prediction markets, built by a team of four at Prophet Hacks 2026. It asks a language
model how likely each event is, blends that with the market price, and decides how much to bet. It was made
to run on its own for the 14 day evaluation (May 17 to May 31, 2026), making decisions every 15 minutes.

We wrote [`agent/`](agent/) and [`retrieval/`](retrieval/). [`packages/`](packages/) is the organizers' SDK,
which runs the loop and submits the trades.

<!-- TODO(Fernando): add the final competition result, and one line on which parts were yours. -->

![Command-line help for the trading agent](docs/screenshot.png)

## How it works

1. The model looks through the open markets and picks which ones to research.
2. [`retrieval_search.py`](agent/stages/retrieval_search.py) searches the web with Tavily, or DuckDuckGo if
   that fails.
3. [`calibrated_forecast.py`](agent/stages/calibrated_forecast.py) asks the model several times and
   combines the answers. Then it blends the result with the market price, staying within 0.30 of it.
4. [`risk_action.py`](agent/stages/risk_action.py) picks a side and a size using a fraction of the Kelly
   formula. It also sells positions that hit the profit or loss limit.

The limits in [`constants/constants.csv`](constants/constants.csv) come from the competition rules, such as
$1,000 per market and 30 open positions. The dollar limits count what is already held, and new buys never add
up to more than the cash on hand.

`KILL_SWITCH_USD` was meant to stop the model calls once they cost too much. The check is there, but nothing
records the cost of a call, so it never triggers. Set a spending limit with your model provider instead.

## Run it

```bash
python -m pip install -r requirements.txt
cp .env.template .env            # add PA_SERVER_API_KEY and OPENROUTER_API_KEY

bash scripts/run.sh --dry        # checks the setup without trading
bash scripts/run.sh              # starts trading
```

On Windows use `scripts\run.bat`. If it stops, start it again with the same `--slug` and it picks up where it
left off. `python -m agent.run --help` lists the options, and [`agent/settings.py`](agent/settings.py) has the
settings you can change in `.env`.

## Tests

```bash
python -m pytest agent/tests/
```

## License

[MIT](LICENSE). The SDK in `packages/` has its own MIT license.
