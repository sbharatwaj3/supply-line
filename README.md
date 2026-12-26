# Supply Line

**Install** (run this inside this folder):

```sh
./install.sh
```

On Windows, double-click `install.cmd` instead, or type `.\install.cmd`.

**Play** (from any folder):

```sh
supplyline
```

You need Python 3.11 or newer. `./install.sh` runs `pipx install .` for you. If you do not have
pipx, it makes a private Python folder instead.

## What is it?

You run a delivery company in a made-up country. You buy goods, keep them in warehouses, and send
trucks to fill store shelves. Rival companies want the same shoppers.

Every big choice can be made **by hand** or by a **solver**, a program that searches for the best
answer. The game always shows how far your choice is from the best one. That is how it teaches
operations research: you guess, you look, you learn.

Everything runs in the terminal, on your computer, with no internet.

## How to play

1. Start `supplyline`, choose **Campaign**, then mission 1.
2. Follow the green lesson box. It walks you through every tool, one at a time.
3. Press `d` to play a day or `w` to play a week.
4. Read the log at the bottom. It says what happened and **why**.
5. Press `2` once a week. Fix the row with a `!` first.
6. Stuck? Press `r`. The consultant lists your most expensive problems and how to fix them.

**Ways to play**

| Mode | What it is |
| --- | --- |
| Campaign | 12 missions, from one small warehouse to a whole country. Each has 3 goals worth a star. |
| Sandbox | Pick a seed number, cities, rivals and money. The same seed always makes the same map. |
| Daily challenge | One new region per date, the same for everyone. |
| Real data | Load your own CSV of store demand and run the tools on it. |

**Your rivals**

| Company | Style |
| --- | --- |
| Slowpoke Freight | Cheap and slow |
| Zipline Express | Fast and expensive |
| Simplex & Sons | Uses the same solvers as you, every quarter |
| Metoo Logistics | Copies you, a little cheaper |

## Controls

The bar at the bottom always shows the keys for the screen you are on. You can click them too.

| Key | What it does |
| --- | --- |
| `space` | Watch hour by hour, or pause |
| `d` `w` `e` | Play a day, a week, or to the end of the quarter |
| `esc` | Stop a long skip |
| `1` to `9`, `0` | Map, Numbers, Sites, Stock, Forecast, Routes, Staff, Docks, Money, Rivals |
| `c` `p` `l` `r` `v` | Contracts, Prices, Log, Report, Replay |
| `o` | On a tool screen: ask the solver |
| `m` | On Stock, Routes and Staff: choose who decides (you, a simple rule, or the solver) |
| `s` / `q` | Save in a slot / save and go to the menu |
| `F2` `F3` `F4` | Next lesson, hide lessons, change colours |
| `ctrl+p` | Search every command |
| `?` | Help, with every special word explained |

A window of 120 by 36 is nicest. 80 by 24 works.

## The tools, in plain words

Every solver shows its **cost** (the objective), how far it could still be from perfect (the
**optimality gap**), how long it took, and **why** it chose that answer.

**Sites (3): where should warehouses go?**
More warehouses mean shorter drives but more rent. The solver tries every mix and picks the
cheapest. *Its real name:* capacitated facility location, a mixed-integer program. Press `u` to plan
for several possible futures at once (*stochastic programming*).

**Stock (4): when to order, and how much?**
Order too much and goods sit or spoil. Order too little and shelves go empty. The U-shaped curve
shows the cost of each order size, with your spot and the best spot marked. *Real names:* EOQ,
(s, S) and base-stock rules, safety stock, and the newsvendor rule for fresh food. Press `i` to
share stock between stores and the warehouse (*multi-echelon inventory*).

**Forecast (5): what will people buy?**
Four methods guess weeks that already happened, without peeking. The smallest miss wins. *Real
names:* moving average, exponential smoothing, Holt-Winters and gradient boosting, scored by MAPE
and bias in a backtest.

**Routes (6): which truck visits which town?**
Trucks have limited space, and stores have opening hours. Compare the quick rule (go to the nearest
town), 2-opt (untangle crossed routes) and OR-Tools. *Real name:* vehicle routing with capacity and
time windows.

**Staff (7): who works when?**
Every shift needs enough people, and people need rest. The solver writes a weekly plan that follows
every rule. *Real name:* workforce scheduling with CP-SAT.

**Docks (8): do trucks wait in line?**
The formula guesses the wait for each number of doors. The game shows what really happened next to
it. *Real name:* the M/M/c queue.

**Prices (p): cheap or dear?**
A low price sells more, a high price earns more on each case. The curve shows the sweet spot.

**Report (r): what am I wasting?**
A consultant runs all the tools on your company and sorts the wastes by cost.

## Your own data

Choose **Real data** in the menu and type the path of a CSV file:

```csv
date,store,product,demand,x,y
2026-01-05,Store 01,Widgets,42,10.5,80.1
```

`date`, `store` and `demand` are required, with at least 35 days. `x` and `y` (kilometres) also
unlock the site and route tools. The menu can make a sample file for you.

## Where things are kept

Saves, settings, scores and exported reports live in `~/.supplyline`. On the Money screen, `x`
exports a quarter as a CSV file and as a web page with charts.

To remove the game: `pipx uninstall supplyline`. Without pipx, delete `~/.local/share/supplyline`
and `~/.local/bin/supplyline`. Delete `~/.supplyline` too if you want your saves gone.

## For tinkerers

```sh
python3 -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
pytest -n 4 -m "not perf"   # game tests, about two minutes
pytest -m perf              # speed tests, run on their own
ruff check . && mypy        # style and types
supplyline --check          # test an install without a screen
```

| Folder | What is inside |
| --- | --- |
| `src/supplyline/world` | Map, products and demand, all made from a seed |
| `src/supplyline/economy` | The money book (double-entry, in whole cents) |
| `src/supplyline/sim` | The hour-by-hour simulation (SimPy) |
| `src/supplyline/solvers` | The OR tools; they know nothing about the game |
| `src/supplyline/game` | Rules, missions, rivals, contracts, advice, reports |
| `src/supplyline/saves` | Save files (SQLite) and upgrades of old saves |
| `src/supplyline/ui` | The screens (Textual) |

All companies, cities, products and names are made up. MIT license.
