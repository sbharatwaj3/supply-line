"""Plain-English words used on screen: the glossary and the tutorial."""

from __future__ import annotations

from dataclasses import dataclass

GLOSSARY: dict[str, str] = {
    "Fill rate": "out of everything shoppers asked for, the part you had on the shelf",
    "OTIF": "on time and in full: truck stops that arrived when promised with all the goods",
    "Inventory turns": "how many times a year you sell through all your stock; higher is leaner",
    "Lead time": "days between ordering from a supplier and having the goods",
    "Safety stock": "extra goods kept for bad luck, like late trucks or a rush of shoppers",
    "Reorder level": "when stock falls to this number, a new order goes out",
    "Order-up-to level": "each order fills stock back up to this number",
    "EOQ": "economic order quantity: the order size with the lowest total cost",
    "Newsvendor": "a rule for goods that spoil: weigh a missed sale against a wasted case",
    "Base stock": "order a little every day to stay at one target level",
    "Service level": "the chance of not running out while you wait for an order",
    "Optimality gap": "how far an answer could still be from the perfect one; 0% is proven best",
    "Solver": "a program that searches for the best answer to a maths puzzle",
    "Facility location": "choosing which cities should get a warehouse",
    "Capacity": "the most a building or truck can hold",
    "MAPE": "average forecast miss in percent; lower is better",
    "Bias": "whether a forecast tends to guess too high (+) or too low (-)",
    "Backtest": "testing a forecast on past days it was not allowed to see",
    "Vehicle routing": "choosing which truck visits which stores, and in what order",
    "Time window": "the hours when a store accepts deliveries",
    "2-opt": "a trick that untangles a route by flipping part of it",
    "CP-SAT": "a solver that is great at timetables with many rules",
    "M/M/c": "a classic formula for waiting lines with c servers (here: loading doors)",
    "Utilization": "the share of time the doors are busy; above 85% lines get long fast",
    "Market share": "your part of everything shoppers in the region buy",
    "Net worth": "what you own minus what you owe",
    "Balance sheet": "a list of what you own and what you owe on one day",
    "Income statement": "money earned minus money spent over a quarter",
    "Quarter": "13 weeks, or a fourth of a year",
    "Multi-echelon": "deciding stock for the warehouse and the stores together",
    "Stochastic plan": "a plan that is good on average over several possible futures",
    "Elasticity": "how strongly buyers react to a price change",
}


@dataclass(frozen=True, slots=True)
class Step:
    """One tutorial page. It moves on by itself once you have done ``done``."""

    screen: str
    title: str
    text: str
    done: str


STEPS: tuple[Step, ...] = (
    Step("map", "Welcome to Supply Line",
         "You buy goods, keep them in warehouses (■) and truck them to cities (●). Press an arrow "
         "key to move from city to city, or click one.", "moved"),
    Step("map", "Let time run",
         "Press d to play one day. Watch the event log at the bottom: it explains what happened "
         "and why. Space plays hour by hour, w a week, e the rest of the quarter.", "day"),
    Step("numbers", "Check your health",
         "Press 2. Fill rate is how much of what shoppers wanted you had. Aim for 95% or more.",
         "screen:numbers"),
    Step("sites", "Where to build",
         "Press 3, then o. The solver tries every mix of sites and shows how far your own choice "
         "is from the best one.", "solved:sites"),
    Step("stock", "How much to stock",
         "Press 4. The curve shows the daily cost of each order size. Your setting and the best "
         "one are marked. Press o to use the solver's rule for this product.", "solved:stock"),
    Step("forecast", "What will people buy?",
         "Press 5. Four methods guess the past, and the one with the smallest miss wins. Press a "
         "to use the best method for every product.", "solved:forecast"),
    Step("routes", "Which way should trucks go?",
         "Press 6, then o. Compare the quick rule, the 2-opt trick and the OR-Tools solver.",
         "solved:routes"),
    Step("staff", "Who works when?",
         "Press 7, then o. The solver writes a weekly plan that follows every labour rule.",
         "solved:staff"),
    Step("docks", "Are trucks waiting?",
         "Press 8. Compare the waiting-line formula with what really happened at your doors.",
         "screen:docks"),
    Step("money", "Follow the money",
         "Press 9. See what came in and went out. You can borrow or repay here.", "screen:money"),
    Step("rivals", "Meet your rivals",
         "Press 0. Rivals fight for the same shoppers. Later, press c for contracts and p for "
         "prices.", "screen:rivals"),
    Step("report", "Ask the consultant",
         "Press r whenever you are stuck. It lists your biggest wastes and how to fix them.",
         "screen:report"),
    Step("map", "You are ready",
         "That is every tool. Press 1 for the map and w to play a week. Press ? for help at any "
         "time. Have fun!", "day"),
)  # fmt: skip
