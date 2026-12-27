class PrefillReserve:
    step_ms = (
        0, 10.1, 13.4, 15.25, 16.6, 17.9, 19.3, 20.6, 21.8,
        23, 24.5, 26.1, 27, 28.2, 29.1, 30, 30.9,
    )
    max_width = len(step_ms) - 1
    floor = 5
    target_ms = 29.125
    charge = 1.0
    deadline = 168

    def __init__(self):
        self.debt_ms = 0.0
        self.steps = 0

    def __repr__(self) -> str:
        return (
            f"floor={self.floor} target_ms={self.target_ms} "
            f"charge={self.charge} deadline={self.deadline}"
        )

    def extend(self, rows: int) -> None:
        self.steps = 0
        self.debt_ms = min(1000.0, self.debt_ms + self.charge * (108 + 33 * rows / 1000))

    def service(self, width: int) -> None:
        self.steps += 1
        self.debt_ms = max(0.0, self.debt_ms - (self.target_ms - self.step_ms[width]))

    def defer(self, width: int) -> bool:
        if width < self.floor:
            self.debt_ms = 0.0
            return False
        return self.steps < self.deadline and self.debt_ms > 0.0
