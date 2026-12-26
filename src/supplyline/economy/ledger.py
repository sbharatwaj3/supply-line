"""Double-entry bookkeeping in whole cents, so the books always balance exactly."""

from __future__ import annotations

from dataclasses import dataclass, field

from supplyline.types import DAYS_PER_QUARTER, Json

CASH, INVENTORY, BUILDINGS, TRUCKS, DEPRECIATION = (
    "cash", "inventory", "buildings", "trucks", "accumulated_depreciation",
)  # fmt: skip
LOANS, CAPITAL = "loans", "owner_capital"
SALES, CONTRACT_SALES, OTHER_INCOME = "sales", "contract_sales", "other_income"
COGS, TRANSPORT, FREIGHT_IN, LABOR, RENT, SPOILAGE, PENALTIES, MARKETING = (
    "cost_of_goods", "delivery_trucks", "inbound_freight", "warehouse_labor", "warehouse_running",
    "spoilage", "penalties", "marketing",
)  # fmt: skip
OVERHEAD, INTEREST, DEPRECIATION_COST, PRICE_VARIANCE = (
    "office_overhead", "loan_interest", "depreciation", "supplier_price_difference",
)  # fmt: skip

ASSETS = (CASH, INVENTORY, BUILDINGS, TRUCKS, DEPRECIATION)
CLAIMS = (LOANS, CAPITAL)
INCOME = (SALES, CONTRACT_SALES, OTHER_INCOME)
EXPENSES = (
    COGS, TRANSPORT, FREIGHT_IN, LABOR, RENT, SPOILAGE, PENALTIES, MARKETING, OVERHEAD, INTEREST,
    DEPRECIATION_COST, PRICE_VARIANCE,
)  # fmt: skip
ACCOUNTS = ASSETS + CLAIMS + INCOME + EXPENSES
OPERATING, INVESTING, FINANCING = "operating", "investing", "financing"

LABELS = {
    SALES: "Store sales", CONTRACT_SALES: "Contract sales", OTHER_INCOME: "Other income",
    COGS: "Cost of the goods you sold", TRANSPORT: "Delivery trucks", FREIGHT_IN: "Inbound freight",
    LABOR: "Warehouse workers", RENT: "Warehouse running costs", SPOILAGE: "Spoiled goods",
    PENALTIES: "Late-delivery penalties", MARKETING: "Marketing", OVERHEAD: "Office costs",
    INTEREST: "Loan interest", DEPRECIATION_COST: "Wear on buildings and trucks",
    PRICE_VARIANCE: "Supplier price difference", CASH: "Cash", INVENTORY: "Goods you own",
    BUILDINGS: "Warehouses", TRUCKS: "Trucks", DEPRECIATION: "Less: wear so far", LOANS: "Loans",
    CAPITAL: "Money the owners put in",
}  # fmt: skip


def cents(dollars: float) -> int:
    """Round dollars to whole cents."""
    return round(dollars * 100)


@dataclass(slots=True)
class Statement:
    """One quarter's income statement, cash flow and closing balance sheet, in cents."""

    quarter: int
    income: dict[str, int]
    cash_flow: dict[str, int]
    opening_cash: int
    balance: dict[str, int]
    kpis: dict[str, float] = field(default_factory=dict)

    @property
    def revenue(self) -> int:
        """All income."""
        return sum(self.income[k] for k in INCOME)

    @property
    def costs(self) -> int:
        """All expenses."""
        return sum(self.income[k] for k in EXPENSES)

    @property
    def profit(self) -> int:
        """Income minus expenses."""
        return self.revenue - self.costs

    @property
    def assets(self) -> int:
        """Everything the company owns."""
        return sum(self.balance[k] for k in ASSETS)

    @property
    def equity(self) -> int:
        """What would be left for the owners after paying the loans."""
        return self.balance[CAPITAL] + self.balance["retained"]

    def balances(self) -> bool:
        """Check both accounting identities to the cent."""
        cash_ok = self.opening_cash + sum(self.cash_flow.values()) == self.balance[CASH]
        return cash_ok and self.assets == self.balance[LOANS] + self.equity

    def to_json(self) -> Json:
        """Turn into plain data for saving."""
        return {
            "quarter": self.quarter, "income": self.income, "cash_flow": self.cash_flow,
            "opening_cash": self.opening_cash, "balance": self.balance, "kpis": self.kpis,
        }  # fmt: skip


class Ledger:
    """Account balances. Debits are positive and credits negative, so the total is always zero."""

    def __init__(self) -> None:
        self.balance: dict[str, int] = dict.fromkeys(ACCOUNTS, 0)
        self.flows: dict[str, int] = {OPERATING: 0, INVESTING: 0, FINANCING: 0}
        self.quarter_start: dict[str, int] = dict(self.balance)
        self.statements: list[Statement] = []

    def post(self, entry: dict[str, int], flow: str = OPERATING) -> None:
        """Record one balanced transaction. Any cash in it counts toward ``flow``."""
        if sum(entry.values()) != 0:
            raise ValueError(f"Unbalanced entry: {entry}")
        for account, amount in entry.items():
            self.balance[account] += amount
        self.flows[flow] += entry.get(CASH, 0)

    def spend(self, account: str, amount: int, flow: str = OPERATING) -> None:
        """Pay cash for an expense or an asset."""
        self.post({account: amount, CASH: -amount}, flow)

    def earn(self, account: str, amount: int) -> None:
        """Receive cash for a sale."""
        self.post({CASH: amount, account: -amount})

    @property
    def cash(self) -> int:
        """Cash in the bank, in cents. It can go below zero (an overdraft)."""
        return self.balance[CASH]

    @property
    def loans(self) -> int:
        """Money owed, in cents."""
        return -self.balance[LOANS]

    @property
    def retained(self) -> int:
        """All profit since the start."""
        return -sum(self.balance[k] for k in INCOME + EXPENSES)

    @property
    def equity(self) -> int:
        """Net worth: what you own minus what you owe."""
        return -self.balance[CAPITAL] + self.retained

    @property
    def assets(self) -> int:
        """Everything owned."""
        return sum(self.balance[k] for k in ASSETS)

    def quarter_income(self) -> dict[str, int]:
        """Income (positive) and expenses (positive) since the quarter began."""
        out = {k: self.quarter_start[k] - self.balance[k] for k in INCOME}
        out |= {k: self.balance[k] - self.quarter_start[k] for k in EXPENSES}
        return out

    def quarter_profit(self) -> int:
        """Profit so far this quarter."""
        inc = self.quarter_income()
        return sum(inc[k] for k in INCOME) - sum(inc[k] for k in EXPENSES)

    def snapshot(self, quarter: int) -> Statement:
        """Statement for the quarter so far, without closing it."""
        balance = {k: self.balance[k] for k in ASSETS}
        balance |= {LOANS: self.loans, CAPITAL: -self.balance[CAPITAL], "retained": self.retained}
        return Statement(
            quarter, self.quarter_income(), dict(self.flows), self.quarter_start[CASH], balance
        )

    def close_quarter(self, quarter: int) -> Statement:
        """File the quarter's statement and start a new quarter."""
        statement = self.snapshot(quarter)
        self.statements.append(statement)
        self.quarter_start = dict(self.balance)
        self.flows = {OPERATING: 0, INVESTING: 0, FINANCING: 0}
        return statement

    def to_json(self) -> Json:
        """Turn into plain data for saving."""
        return {
            "balance": self.balance, "flows": self.flows, "quarter_start": self.quarter_start,
            "statements": [s.to_json() for s in self.statements],
        }  # fmt: skip

    @classmethod
    def from_json(cls, data: Json) -> Ledger:
        """Rebuild from saved data."""
        out = cls()
        out.balance = {**out.balance, **data["balance"]}
        out.flows = dict(data["flows"])
        out.quarter_start = {**out.quarter_start, **data["quarter_start"]}
        out.statements = [Statement(**s) for s in data["statements"]]
        return out


def loan_rate(loans: int, equity: int) -> float:
    """Yearly interest rate. The more you owe compared with your net worth, the more you pay."""
    leverage = loans / max(equity, 100_000_00)
    return min(0.22, 0.06 + 0.035 * leverage)


def loan_limit(equity: int) -> int:
    """Most a bank will lend: twice your net worth, and never less than one million dollars."""
    return max(1_000_000_00, 2 * equity)


def daily_interest(ledger: Ledger) -> int:
    """Interest for one day, in cents. An overdraft costs 20% a year."""
    days = 4 * DAYS_PER_QUARTER
    owed = ledger.loans * loan_rate(ledger.loans, ledger.equity)
    overdraft = max(0, -ledger.cash) * 0.20
    return round((owed + overdraft) / days)
